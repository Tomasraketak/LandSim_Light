"""
LandSim Light - 3-DOF-attitude / 2-axis-translation TVC landing simulation.

This is the *third* simulation in the project. The 1-D modes in `landsim.py` ask
"in what window of ignition altitudes is a soft landing possible at all?"; this one
asks whether a real controller, on a real vehicle, with a real igniter, actually
flies it.

What is modelled
----------------
* **Two translational axes** - vertical z and horizontal x - and the full attitude
  problem in three dimensions: the airframe **rolls** about its own long axis at a
  rate it inherited from separation, with no actuator able to stop it.
* **Two TVC channels.** The nozzle deflects about two perpendicular body axes. The
  servos are bolted to the airframe, so the gimbal axes roll with it; attitude is
  therefore carried as *two* body-fixed unit vectors (thrust axis `b` and a
  transverse reference `g`) and never as Euler angles.
* **The throttle clamp** of the 1-D model: 10-100 % of axial thrust, the diverted
  part wasted, burn duration fixed.
* **One optional Klima D9 booster** (default: none - Daidalos flies without it), non-throttleable and single-shot, lit by an
  on-board rule when the main motor alone cannot close the landing.
* **Dispersions**: ignition delay U(0, 300 ms), instantaneous thrust scatter of up
  to +/-15 % correlated over a 700 ms window, roll rate U(0, 90) deg/s either way,
  and a grid of entry states.
* **The world is not perfect**: wind with a power-law profile and turbulence, a
  flight computer that sees its state through attitude, gyro, velocity and
  accelerometer errors and a transport delay, a misaligned thrust line, air density
  that is not 1.225, and a body whose aerodynamics include the viscous crossflow.
  Each is an input and each can be switched off (`--perfect` does all of them).

Guidance (structure and gains follow Landing-Rocket-Sim)
-------------------------------------------------------
* ZEV-style commanded thrust *direction* with drag credit and an altitude-dependent
  tilt cone; no Euler angles anywhere in the loop.
* Cascade attitude control: outer attitude-P on the error rotation vector
  `e = asin|b x u| * unit(b x u)`, inner rate-P on the gyro rate, gyroscopic
  decoupling of the roll-induced cross-axis torque, and **dynamic inversion**
  `s = (b x tau)/(L*T)` so one gain set is valid across a 100:1 thrust range.
* A 4-segment throttle plan re-solved at 10 Hz by an Illinois root find on one
  scalar, plus a terminal descent-rate law for the last few metres.

Run `python3 tvc_sim.py --help` for the command line, or use the *3-D / TVC* panel
in `gui.py`.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import numpy as np

import landing_legs
import landsim
from landsim import Motor, Booster

try:                                    # optional - ~40x faster when present
    from numba import njit
    HAVE_NUMBA = True
except Exception:                       # noqa: BLE001
    HAVE_NUMBA = False

    def njit(*args, **kwargs):          # type: ignore[misc]
        def deco(f):
            return f
        return deco(args[0]) if args and callable(args[0]) else deco


# ======================================================================
# --- VEHICLE / ENVIRONMENT --------------------------------------------
# Airframe geometry follows the reference vehicle: the landing motor sits under the
# nose, which is the LEADING end during the descent, so the gimbal is below the CG
# and behaves like a tail-mounted motor. The fins trail above -> the CP is aft of
# the CG, the airframe is statically stable nose-down and weathercocks into the
# relative wind. That weathercock torque is what the TVC fights.
# ======================================================================
G = landsim.G
RHO = 1.225

L_BODY = 1.40             # airframe length [m]
L_GIMBAL = 0.70           # CG -> nozzle pivot [m]
L_CP = -0.60              # CG -> centre of the BODY's normal force [m], + aft.
                          # Body ALONE: slender-body theory puts its lift where
                          # the cross-section changes, i.e. at the leading end -
                          # here the motor end, 0.70 m below the CG - so it sits
                          # ahead of the CG and destabilises. The fins, modelled
                          # separately, are what make the vehicle stable. (This
                          # used to be +0.35 m "body-plus-fins average" WITH the
                          # fins added again on top: counted twice, 4.1 calibres
                          # of margin instead of ~1.2.)
DIAMETER = landsim.DIAMETER
AREA = math.pi * (DIAMETER / 2.0) ** 2
I_AXIAL_COEF = 0.5 * (DIAMETER / 2.0) ** 2       # I_roll = mass * this

CD_AXIAL = landsim.CD     # axial drag coefficient (same 0.35 as the 1-D modes)
C_N_ALPHA = 2.0           # slender-body normal-force slope

# Actuators
TVC_SERVO_MAX = 10.0      # servo command limit [deg]
TVC_RATIO = 2.0           # servo deg per nozzle deg -> +/-5 deg of nozzle
TVC_LINK = (95.0 / 51.0, 26.0 / 15.1)   # real servo deg per nozzle deg: X = motor on the ring,
#   Y = outer ring. Daidalos_Landing_Rocket_Code common/ariadna_linkage.h inverts the exact
#   four-bar geometry on board, so the nozzle goes where it is told and only the
#   servo's speed and acceleration arrive through these (TVC_RATIO stays the unit
#   of the servo command between the guidance and the servo code).
TVC_MAX_SPEED = 500.0     # deg/s at the servo shaft
TVC_MAX_ACCEL = 2000.0    # deg/s^2
SERVO_QUANT = 0.15        # servo command quantisation [deg]
THROTTLE_SPEED = 12.84    # clamp slew [1/s]
THROTTLE_ACCEL = 257.0    # clamp acceleration [1/s^2]
# The clamp is held fully open from ignition until the motor makes this fraction of
# its peak table thrust. Below it there is nothing worth diverting - the grain is
# still lighting - and a clamp already in the flow during the startup spike is both
# useless and needlessly loaded.
THRUST_GATE_FRAC = 0.30   # of peak table thrust
K_MIN, K_MAX = 0.10, 1.00

# ---------------------------------------------------------------------------
# FIN CONTROL - four cruciform fins, NACA 0012, all-moving
#
# Geometry is the airframe's own: 120 mm root, 63 mm tip, 70 mm span, 35 mm sweep
# (26.6 deg), four of them, no cant. They sit 0.50 m aft of the CG - further back
# than the 0.35 m aero CP arm, which is the body-plus-fins average.
#
# What they buy, in order of importance to THIS vehicle:
#   * they work with the motor OFF. During the free fall the gimbal has nothing to
#     push against, so before ignition the fins are the only actuator there is.
#   * splayed alternately (+,-,+,-) they cancel their own lift and roll torque and
#     leave pure drag: AIRBRAKES. On a vehicle whose entire problem is arriving with
#     more energy than the grain can absorb, that is worth more than the steering.
#   * they can produce a ROLL torque, which the gimbal provably cannot - the gimbal
#     moment (-L*b) x F is perpendicular to b by construction.
# The D9 booster is not mounted axially: it is canted 15 deg and aimed THROUGH the
# CG, so it makes no moment, but its thrust has a lateral component that pushes on
# the horizontal channel - and, being bolted to the airframe, that component rotates
# with the roll. The cant also costs 1 - cos(15 deg) = 3.4 % of its impulse upwards.
D9_CANT = 15.0            # deg from the body axis
D9_AZIMUTH = 0.0          # deg, body-fixed azimuth of the mounting, from the u1 axis

FIN_COUNT = 4
FIN_ROOT = 0.120          # m, root chord
FIN_TIP = 0.063           # m, tip chord
FIN_SPAN = 0.070          # m, exposed semi-span (the "height" on the drawing)
FIN_ARM = 0.50            # m, CG -> fin quarter-chord, aft
FIN_MAX_DEFLECT = 15.0    # deg
# Blue Bird BMS-117WV+ on each fin: 0.06 s/60 deg at 7.4 V (0.05 s at 8.4 V),
# no load. Driven through a 1.90:1 four-bar linkage (servo arm 12.1, link 31.8, fin
# arm 23.0 mm), the +/-15 deg of fin is 59 deg of servo, so end stop to end stop is
# 0.06 s unloaded; 0.10 s is that with the same generous derate as before for hinge
# moment, slop and the unloaded figure. (Until December 2026: 1:1 and 0.05 s.)
FIN_TRAVEL_TIME = 0.10    # s to go from one end stop to the other (2 x max)
FIN_CD0 = 0.012           # NACA 0012 profile drag at this Reynolds number
FIN_ALPHA_STALL = 22.0    # deg. NOT measured - the CFD stops at 10 deg. 14 deg is
                          # the 2-D stall of a NACA 0012; a fin of aspect ratio
                          # ~0.8 (1.5 mirrored in the body) stalls far later, in
                          # the 20-30 deg range on the low-aspect-ratio data.
FIN_CL_MAX = 0.95
FIN_ROLL_GAIN = 1.5       # rad/s, roll-rate damping bandwidth. Deliberately slow:
                          # the roll inertia is m*R^2/2 = 0.004 kg m^2, so a single
                          # degree of fin deflection is worth ~800 deg/s^2. A loop
                          # sized by "authority" rather than by inertia demands
                          # deflections the 333 deg/s actuator cannot track and the
                          # roll axis limit-cycles at hundreds of deg/s.
FIN_STALL_MARGIN = 1.5    # deg below the stall that the mixer keeps every fin
FIN_BRAKE_ALPHA_MAX = FIN_ALPHA_STALL - FIN_STALL_MARGIN   # deg, the brake keeps every fin's
                          # angle of attack below this, so the roll channel keeps
                          # a lift curve that slopes the RIGHT way (see the mixer)
FIN_ROLL_MAX = 2.0        # deg of the travel the roll channel may spend
FIN_MIN_AIRSPEED = 8.0    # m/s below which the fins are not used for control
DRIFT_TILT_GAIN = 1.5     # deg of commanded tilt per m/s of drift
DRIFT_TILT_MAX = 8.0      # deg, cap on the aerodynamic drift-nulling tilt. NOT a
                          # taste setting: an all-moving fin must spend the body's
                          # angle of attack on cancelling its own crossflow before it
                          # can steer at all, so past ~10 deg of trim the set
                          # saturates - asymmetrically, which puts the roll straight
                          # back. Measured, 18 deg re-introduced 290 deg/s of spin.
# ---------------------------------------------------------------------------
# FIN AERODYNAMICS FROM CFD - one fin, alone, at 20 / 40 m/s and 0 / 3 / 7 / 10 deg
#
# Forces in the rocket frame (+z to the nose, x normal to the fin), incompressible,
# every case converged. Converted to lift and drag in WIND axes and then to
# coefficients on the fin's own planform area at rho = 1.225, so the table survives
# a change of fin size (the shape and Reynolds number are what it is valid for).
#   L = Fx cos a + Fz sin a        D = Fx sin a - Fz cos a
# D computed this way reproduces the solver's own drag column to 1e-4 N.
#
# What it says, against the analytic model it replaces:
#   * lift slope 1.78-1.82 /rad, dead linear to 10 deg at both speeds. Helmbold on
#     the body-mirrored aspect ratio gave 2.13 - 17 % too much authority.
#   * zero-lift drag CD0 = 0.048, four times the 0.012 assumed for a NACA 0012 -
#     the thick blunt edges and the low Reynolds number (1e5) are not a textbook
#     aerofoil. Induced factor dCD/dCL^2 = 0.45, twice the mirrored-AR value.
#   * Reynolds dependence is small: 20 -> 40 m/s moves CD0 by 3 % and the slope by 2 %.
# The 50 m/s / 10 deg case (not fully converged) is not used for the table; its
# coefficients (CL 0.325, CD 0.095) agree with the other two speeds to 3 %.
#
# NOT in the data: anything past 10 deg. Beyond it the lift continues on the 7-10
# deg slope up to FIN_ALPHA_STALL, the drag on the fitted polar CD = CD10 + k(CL^2 -
# CL10^2), and past stall the lift decays as before while the drag keeps rising like
# a flat plate. The airbrake (15 deg) lives in this extrapolated region - a CFD point
# at 15 and 20 deg would pin it down.
FIN_CFD_V = np.array([20.0, 40.0])                  # m/s
FIN_CFD_AOA = np.array([0.0, 3.0, 7.0, 10.0])       # deg
FIN_CFD_FX = np.array([[0.0011, 0.1516, 0.3589, 0.5177],
                       [0.0061, 0.5958, 1.4187, 2.0533]])   # N, normal
FIN_CFD_FZ = np.array([[-0.0770, -0.0762, -0.0690, -0.0598],
                       [-0.2990, -0.2956, -0.2663, -0.2297]])  # N, axial (+ nose)
FIN_CFD_D = np.array([[0.0770, 0.0840, 0.1122, 0.1487],
                      [0.2990, 0.3264, 0.4372, 0.5828]])    # N, solver's own drag
FIN_CFD_AREA = 0.5 * (FIN_ROOT + FIN_TIP) * FIN_SPAN       # m2 the forces belong to
FIN_CFD_REF_V = 30.0      # m/s at which the 1-D planner reads the fin drag


def _fin_cfd_tables():
    a = np.radians(FIN_CFD_AOA)
    qs = 0.5 * RHO * FIN_CFD_V[:, None] ** 2 * FIN_CFD_AREA
    lift = FIN_CFD_FX * np.cos(a) + FIN_CFD_FZ * np.sin(a)
    drag = FIN_CFD_FX * np.sin(a) - FIN_CFD_FZ * np.cos(a)
    cl = lift / qs
    cd = drag / qs
    cl[:, 0] = 0.0            # symmetric section: the 1e-3 N at 0 deg is solver noise
    # extension past the last point: lift on the last segment's slope, drag on the
    # polar fitted through the last two points
    slope = (cl[:, -1] - cl[:, -2]) / (a[-1] - a[-2])
    k_ind = (cd[:, -1] - cd[:, -2]) / (cl[:, -1] ** 2 - cl[:, -2] ** 2)
    return cl, cd, slope, k_ind, drag


FIN_CFD_CL, FIN_CFD_CD, FIN_CFD_SLOPE, FIN_CFD_K, _FIN_CFD_D_CHECK = _fin_cfd_tables()
# what the CONTROLLER assumes the lift slope is: the secant to 7 deg, speed-averaged
FIN_CFD_CL_ALPHA = float(np.mean(FIN_CFD_CL[:, 2]) / math.radians(7.0))

FIN_CTRL_LEAD = 40.0      # m above the commanded ignition altitude at which the fin
                          # attitude loop wakes up - far enough for the transient to
                          # settle before the motor lights, late enough that the long
                          # free fall is flown at trim

# ---------------------------------------------------------------------------
# The vehicle and its actuators are passed to the compiled kernels as ONE float
# array rather than read from the constants above, so every number below is a
# simulation input the GUI and the command line can change - the constants are only
# the defaults. Indices into that array:
(V_AREA, V_IT, V_IA, V_LGIMB, V_LCP, V_CNA,
 V_SRV_MAX, V_SRV_RATIO, V_SRV_SPEED, V_SRV_ACCEL, V_SRV_QUANT,
 V_THR_SPEED, V_THR_ACCEL, V_KMIN, V_KMAX,
 V_GS_FULL, V_GS_EMPTY, V_GJ_FULL, V_GJ_EMPTY,
 V_TWD_COMP, V_TWD_WF, V_TWD_WMAX, V_TWD_KMODEL, V_TWD_LAG,
 V_TWD_SRV_WN) = range(25)
N_VEH = 25

# ---------------------------------------------------------------------------
# THE SWINGING MOTOR ("tail wags dog")
#
# The gimbal pivot is not at the centre of mass of what it swings. The 240 mm
# motor sits 100 mm above the pivot (towards the fins) and 140 mm below it
# (towards the nozzle / nose tip), so - with the mount - the swinging assembly's
# centre of mass is a couple of centimetres from the pivot on the NOZZLE side.
# Two consequences, both modelled in the plant:
#
#   1. Swinging it accelerates a mass and an inertia, and the servo has to push
#      against the airframe to do that. The reaction on the airframe is
#          tau_twd = -K (b x s'')       K = J_p + S * L
#      where s is the nozzle deflection vector, J_p the assembly's inertia about
#      the pivot, S = m*l its static moment about the pivot (+ = nozzle side) and
#      L the CG -> pivot arm. The thrust's own moment is -L*T (b x s), so
#          I theta'' = -(T*L) delta - K delta''
#      and the transfer function delta -> theta has a pair of zeros on the
#      imaginary axis at w_twd = sqrt(T*L/K). Above w_twd the reaction beats the
#      thrust and the nozzle turns the vehicle the WRONG way: a feedback loop
#      that still has gain up there oscillates.
#   2. Deflecting it moves the vehicle's centre of mass sideways by S*delta/M,
#      which lengthens the thrust moment arm to L + S/M (tiny, but free to model).
#
# The assembly loses its propellant during the burn, so S and J are given loaded
# and empty and interpolated on the propellant burned. These are the numbers to
# MEASURE on the ground - see twd_analysis.py --help and the README.
GIM_S_FULL = 0.010        # kg m, static moment of the swinging assembly, loaded
GIM_S_EMPTY = 0.0058      # kg m, ... after burnout
GIM_J_FULL = 0.0028       # kg m2, its MMOI about the pivot axis, loaded
GIM_J_EMPTY = 0.0014      # kg m2, ... after burnout
# The controller's answer (see the controller and the README):
#   * momentum-consistent feedback: the attitude loop is fed the rate (and the
#     angle) the airframe WOULD have without the swinging mass,
#         w_H = w + (K/I) (b x s'),   e_H = e - (K/I) (b x s)
#     which removes the imaginary zeros from the loop exactly when K is right.
#   * a second-order pre-filter on the nozzle command, its bandwidth scheduled at
#     TWD_WF_RATIO * w_twd(thrust) and capped, so the command has no energy where
#     the reaction wins - the safety net for when K is wrong.
TWD_COMP = 0.0            # 1 = momentum-consistent feedback on, 0 = off (see README:
                          # it buys no robustness and costs some if K is over-estimated)
TWD_WF_RATIO = 2.0        # pre-filter bandwidth / w_twd; 0 = no pre-filter
TWD_WF_MAX = 150.0        # rad/s, cap on the pre-filter bandwidth
TWD_ZETA_F = 0.7          # pre-filter damping
TWD_K_MODEL = 1.0         # the K the flight computer assumes, x the true one
TWD_LAG = 0.010           # s, sensor -> computer lag the compensation lines up with
# The compensation must be fed where the nozzle REALLY is, not where it was told to
# go: fed the raw command it becomes a loop of its own, command -> compensation ->
# command, whose gain rises with frequency exactly like the reaction it is meant to
# cancel (twd_analysis.py shows it unstable at every thrust). So the computer runs a
# second-order MODEL of the servo on its own command and uses that.
TWD_SERVO_WN = 60.0       # rad/s, servo model bandwidth (measure the servo)
TWD_ZETA_M = 0.7          # servo model damping

# Rates
DT_PHYS = 0.001           # plant step [s]
CTRL_DIV = 5              # -> 200 Hz control
PLAN_DIV = 100            # -> 10 Hz planner

# Guidance constants
H_TERM = 3.00             # terminal law engages below this altitude [m]
A_TERM = 8.00             # deceleration setting the terminal descent-rate profile
A_TERM_MAX = 70.0         # cap on commanded specific force [m/s^2]
V_TERM_MAX = 2.5          # m/s, cap on the terminal descent rate, main motor alone
V_TERM_BOOST = 1.4        # ... and with a D9 burning. The booster's extra impulse
                          # affords a slower final approach; without it 2.0 m/s
                          # already burns out high (94 % against 97 % at 2.5).
KP_VZ = 3.00              # descent-rate tracking gain
TILT_SLOPE = 1.5          # tilt cone opens with altitude [deg/m]
TILT_MIN = 1.5            # ... from this floor at the pad [deg]. It must sit WELL
                          # under the tilt gate: the cone is what the guidance is
                          # allowed to ask for, so a floor equal to the gate
                          # guarantees arriving exactly on the limit.
TILT_CAP = 20.0           # ... up to this cap [deg]. Tighter than the reference's 45
                          # deg cone: this vehicle's vertical margin is thin enough
                          # that a wide cone spends more dV on steering than the
                          # horizontal channel is worth.
KI_VX = 0.0               # horizontal trim integral gain (see the plant)
WN_DEFAULT = 9.0          # attitude loop bandwidth while the motor is lit [rad/s]
ZETA_DEFAULT = 1.0        # damping ratio
WN_FIN_DEFAULT = 7.0      # attitude loop bandwidth on the fins alone [rad/s]
ZETA_FIN_DEFAULT = 1.0

# Gain SCHEDULING references. Both actuators are already dynamically inverted - the
# nozzle command is divided by T*L and the fin command by q*S*CL_alpha*arm - so the
# loop gain is nominally independent of throttle and airspeed. What inversion cannot
# undo is the AUTHORITY LIMIT: at 12 N of clamped thrust the nozzle can make a tenth
# of the torque it makes at 120 N, and a loop asking for the same bandwidth simply
# saturates. The schedules below trim the demanded bandwidth by how much authority is
# actually there, with the exponent left for the tuner to find (0 = no schedule).
T_SCHED_REF = 100.0       # N of real, post-clamp thrust the TVC bandwidth refers to
Q_SCHED_REF = 700.0       # Pa of dynamic pressure the fin bandwidth refers to
SCHED_LO, SCHED_HI = 0.35, 2.0   # clamp on either schedule factor

# What counts as a landing. This is the LANDING LEG's problem, not the controller's.
# The default asks landing_legs.py: at this vertical speed, horizontal speed, tilt and
# rate TOGETHER, does nothing on the rocket break in at least LEG_SURVIVAL % of the
# simulated touchdowns? With LEG_SURVIVAL = 0 the four fixed limits below decide
# instead, each on its own; the tuner also uses them as the scale of its margins.
LEG_SURVIVAL = landing_legs.SURVIVAL_DEFAULT   # %
GATE_VZ = 4.00            # m/s, vertical
GATE_VH = 0.50            # m/s, horizontal - a scrape tips a lander over
GATE_TILT = 4.0           # deg, off vertical
GATE_OMEGA = 30.0         # deg/s, transverse rate (roll is not gated: no actuator
                          # authority is needed to survive a spin about the long axis)
GATE_H = 0.25             # m

# The planner aims for -0.5 m/s at the pad and calls an altitude usable while the
# projection lands inside the gate with margin (-2.3 m/s against a -3.0 m/s gate).
PLAN_TARGET_VZ = -0.5
FEASIBLE_VZ = -2.3

# Dispersions asked for in the test plan
IGN_DELAY_MAX = 0.300     # s, U(0, IGN_DELAY_MAX) from command to thrust onset
IGN_DELAY_PLAN = 0.400    # s, what the guidance pads for (worst case, see below)
THRUST_SCATTER = 0.15     # +/- of the tabulated thrust, at any instant
THRUST_TAU = 0.70         # s, correlation window of that scatter
ROLL_RATE_MAX = 90.0      # deg/s, U(0, max) with a random sign
SIG_ALIGN = 0.25          # deg, initial attitude alignment error (physical)

# --- ALTITUDE KNOWLEDGE -------------------------------------------------------
# Until the lidar has the ground in range, altitude comes from a barometer and the
# accelerometer, and it carries a BIAS: a pressure offset, a launch-site elevation
# that was never quite right, the drift of a double integration. The vehicle flies
# the whole descent on that number. When the lidar acquires - somewhere around 7 m
# on a small unit - the truth arrives all at once, as a STEP in what the flight
# computer believes its altitude to be, and the guidance has to swallow it with a
# second of flight left.
#
# The step is the interesting part. The bias itself is nearly free (1 m out of a
# 21 m ignition band); a step in the state a 10 Hz receding-horizon planner is
# solving from is not obviously free at all.
LIDAR_ACQ_H = 7.0         # m, true altitude at which the lidar gets ground return
ALT_BIAS_MAX = 1.0        # m, altitude bias before that, U(-max, +max)
LIDAR_BLEND = 0.0         # s, time constant for easing the correction in
                          # (0 = apply it as a step, which is what hardware does)
ALT_PAD = 1.0             # m the guidance assumes it may be LOWER than it reads,
                          # until the lidar settles the question. Sized on the bias
                          # it is protecting against, the same worst-case argument
                          # the igniter pad uses - and it turns out to be worth far
                          # more than that; see the README.

# --- ENVIRONMENT, SENSORS AND HARDWARE IMPERFECTIONS -------------------------
# Everything the first versions left perfect: still air, a flight computer that
# reads the true state, a nozzle that points exactly where the servo says, air at
# exactly 1.225 kg/m3, and a body whose aerodynamics stop at the linear term. Each
# is handed to the plant in one array (like the vehicle), each can be switched off
# (0), and each draws from its OWN random stream - so switching one on does not
# reshuffle the igniter, thrust and roll draws of every flight, and an A/B between
# two settings stays a paired comparison.
(E_WIND, E_GUST, E_GUST_TAU, E_SHEAR, E_RHO_SIG, E_MISALIGN,
 E_ATT_SIG, E_ATT_TAU, E_GYRO_BIAS, E_GYRO_NOISE, E_VEL_SIG, E_VEL_TAU,
 E_ACC_NOISE, E_LAG, E_PLUME_CT, E_XFLOW, E_BODY_LEN, E_XFLOW_ARM, E_FIN_K,
 E_ATT_KI, E_TILT_PLAN, E_WIND_KNOWN, E_GUID_N, E_FIN_FF, E_FIN_STALL,
 E_GUID_KMAX, E_PLAN_MARGIN, E_GUID_ZEV, E_WIND_OBS, E_PLAN_TAU) = range(30)
N_ENV = 30

WIND_MAX = 2.0            # m/s, mean wind at 10 m is U(0, this), random direction
GUST_SIG = 0.3            # m/s, turbulence per horizontal axis (half that vertical)
GUST_TAU = 1.5            # s, turbulence correlation time
WIND_SHEAR = 1.0 / 7.0    # power-law exponent of the wind profile
RHO_SIG = 0.03            # 1-sigma fractional air-density error (temperature, site)
MISALIGN_SIG = 0.25       # deg, 1-sigma thrust misalignment (nozzle + CG offset)
ATT_SIG = 0.3             # deg, 1-sigma attitude-estimate error, per axis
ATT_TAU = 3.0             # s, how slowly that error wanders
GYRO_BIAS_SIG = 0.1       # deg/s, 1-sigma gyro bias, per axis
GYRO_NOISE = 0.05         # deg/s, 1-sigma gyro white noise per 200 Hz sample
VEL_SIG = 0.10            # m/s, 1-sigma velocity-estimate error, per axis
VEL_TAU = 1.0             # s, its correlation time
ACC_NOISE = 0.05          # m/s2, 1-sigma accelerometer noise per sample
CTRL_LAG = 0.010          # s, sensor-to-actuator transport delay
PLUME_CT_REF = 0.0        # retro-propulsion: body drag x 1/(1 + C_T/this); 0 = off
XFLOW_CD = 0.8            # eta*Cd_c of the viscous crossflow term; 0 = off
XFLOW_ARM = 0.0           # m, planform centroid aft of the CG
ATT_KI = 2.0              # 1/s, attitude-loop integral gain (0 = none)
ATT_I_LIM = 0.05          # rad*s, clamp on that integral
GUID_N = 1.0              # horizontal navigation gain: a = -N v / t_go
GUID_KMAX = 0.0           # 1/s, cap on N / t_go (0 = none) - see guidance_dir
WIND_OBS_L = 20.0         # 1/s, rate-observer gain of the on-board wind observer
WIND_OBS_G = 5.0           # 1/s, how fast its wind estimate follows the residual
WIND_OBS_MAX = 8.0        # m/s, clamp on the estimate
PLAN_MARGIN = 0.03        # fraction of the estimated thrust the clamp planner
                          # does NOT count on (0 = plan on the estimate itself)


@njit(cache=True, inline='always')
def _rng_u01(st):
    """splitmix64 - a private stream, separate from np.random (see above)."""
    st[0] += np.uint64(0x9E3779B97F4A7C15)
    z = st[0]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return float(z >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(cache=True, inline='always')
def _rng_normal(st):
    u1 = _rng_u01(st)
    u2 = _rng_u01(st)
    return math.sqrt(-2.0 * math.log(1.0 - u1)) * math.cos(2.0 * math.pi * u2)


# The environment / sensor / imperfection inputs, in one list that both the command
# line and the GUI are generated from: (label, TvcConfig field, unit, note).
ENV_FIELDS = [
    ("Wind at 10 m, max",  "wind_max",    "m/s",   "mean drawn U(0, x), random direction"),
    ("Turbulence",         "gust",        "m/s",   "1-sigma per horizontal axis"),
    ("Turbulence time",    "gust_tau",    "s",     "correlation time"),
    ("Wind shear exp.",    "wind_shear",  "-",     "power-law profile, 1/7 open terrain"),
    ("Air density",        "rho_sig",     "1-sig frac", "temperature / site altitude"),
    ("Thrust misalign.",   "misalign",    "deg",   "1-sigma, nozzle + CG offset"),
    ("Attitude estimate",  "att_sig",     "deg",   "1-sigma error per axis"),
    ("Att. error time",    "att_tau",     "s",     "how slowly it wanders"),
    ("Gyro bias",          "gyro_bias",   "deg/s", "1-sigma per axis"),
    ("Gyro noise",         "gyro_noise",  "deg/s", "1-sigma per 200 Hz sample"),
    ("Velocity estimate",  "vel_sig",     "m/s",   "1-sigma error per axis"),
    ("Vel. error time",    "vel_tau",     "s",     "correlation time"),
    ("Accel. noise",       "acc_noise",   "m/s2",  "1-sigma per sample"),
    ("Control lag",        "ctrl_lag",    "s",     "sensor -> actuator"),
    ("Plume C_T ref",      "plume_ct",    "-",     "forebody drag x 1/(1+C_T/x); 0 = off"),
    ("Crossflow eta*Cdc",  "xflow_cd",    "-",     "viscous crossflow; 0 = off"),
    ("Crossflow arm",      "xflow_arm",   "m",     "planform centroid aft of CG"),
    ("Body length",        "body_length", "m",     "for the crossflow planform"),
    ("Fin interference",   "fin_interference", "-", "fin-on-body lift; 0 = Barrowman"),
    ("Fin stall",          "fin_stall",   "deg",   "no CFD past 10 deg - an assumption"),
    ("Attitude integral",  "att_ki",      "1/s",   "nozzle loop; 0 = none"),
    ("Planner margin",     "plan_margin", "frac",  "thrust the planner does not count on"),
    ("Thrust forecast",    "plan_thrust_tau", "s", "planner: scatter decays to the table; 0 = lasts"),
    ("Swing S loaded",     "gim_s_full",  "kg m",  "motor static moment about the pivot, + nozzle side"),
    ("Swing S empty",      "gim_s_empty", "kg m",  "same, burnt out"),
    ("Swing J loaded",     "gim_j_full",  "kg m2", "motor MMOI about the pivot axis"),
    ("Swing J empty",      "gim_j_empty", "kg m2", "same, burnt out"),
    ("Nozzle pre-filter",  "twd_wf_ratio", "x w_twd", "pre-filter bandwidth; 0 = off"),
    ("Pre-filter cap",     "twd_wf_max",  "rad/s", "pre-filter bandwidth ceiling"),
    ("K the code assumes", "twd_k_model", "x true", "robustness: try 0.5 and 2"),
    ("Swing comp. lag",    "twd_lag",     "s",     "only with --twd-comp"),
    ("Swing servo model",  "twd_servo_wn", "rad/s", "only with --twd-comp"),
]


def default_delay_pad(spread):
    """How much igniter delay the guidance should plan for, given its spread.

    The pad is the only thing that moves the ignition altitude: the command goes
    out `pad` seconds' worth of fall EARLY, so that even the slowest igniter still
    lights above the altitude the plan needs. Padding too little loses the long
    draws (they light too low and hit the ground fast); padding too much lights
    every flight high and wastes impulse holding the vehicle up.

    Measured on 8100 flights per point, the optimum sits about 100 ms above the
    spread and the curve is flat for another 100-200 ms past it, so this errs
    high. Below 200 ms of pad the loop has no room at all, hence the floor.
    """
    return min(max(spread + 0.10, 0.20), 0.70)

N_OUT = 21                # length of the per-flight result vector
N_TEL = 28                # telemetry columns:
#  0 t   1 h   2 vz   3 x   4 vx   5 tilt   6 thrust   7 clamp   8 servo1  9 servo2
# 10 |w| 11 D9 thrust  12 fin1  13 fin2  14 roll rate  15 y   16-18 thrust axis b
# 19 the altitude the flight computer believes it is at
# 20 vy   21 attitude tracking error, commanded vs believed [deg]
# 22 attitude-ESTIMATE error, believed vs true [deg]
# 23 commanded tilt [deg]   24-25 wind at the vehicle (x, y) [m/s]
# 26-27 the wind the flight computer believes in (x, y) [m/s]


# ======================================================================
# --- MOTOR TABLES -----------------------------------------------------
# Both motors are described to the compiled kernels by plain arrays, so the same
# code runs with or without numba.
# ======================================================================
class Fins:
    """Four all-moving cruciform fins.

    The lift slope is the low-aspect-ratio (Helmbold) value, not 2*pi: these fins
    have an effective aspect ratio near 1.5 once mirrored in the body, and using the
    thin-aerofoil slope would over-state their authority by a factor of four.
    """

    def __init__(self, count=FIN_COUNT, root=FIN_ROOT, tip=FIN_TIP, span=FIN_SPAN,
                 arm=FIN_ARM, max_deflect=FIN_MAX_DEFLECT,
                 travel_time=FIN_TRAVEL_TIME, body_diameter=DIAMETER,
                 body_area=AREA, enabled=True, aero="cfd", stall=FIN_ALPHA_STALL,
                 area=0.0, cl_alpha=0.0):
        """`area` [m2, one fin] and `cl_alpha` [1/rad] override what the root / tip /
        span geometry and the lift model would give; 0 = derive them."""
        self.count = int(count)
        self.stall = stall
        self.cfd = (aero == "cfd")
        self.enabled = bool(enabled) and self.count > 0
        self.area = area if area > 0.0 else 0.5 * (root + tip) * span   # m2, one fin
        self.span = span
        self.arm = arm
        self.max_deflect = max_deflect
        self.travel_time = travel_time
        # rate limit: the quoted time is END STOP TO END STOP, i.e. 2 x max_deflect
        self.rate = 2.0 * max_deflect / travel_time if travel_time > 0 else 1e6
        ar = 2.0 * span * span / self.area                 # mirrored in the body
        self.aspect = ar
        self.cl_alpha = 2.0 * math.pi * ar / (2.0 + math.sqrt(ar * ar + 4.0))
        if self.cfd:
            self.cl_alpha = FIN_CFD_CL_ALPHA
        if cl_alpha > 0.0:
            self.cl_alpha = float(cl_alpha)
        # spanwise centre of pressure -> the roll arm
        self.roll_arm = 0.5 * body_diameter + 0.4 * span
        self.body_area = body_area

    def cd_extra(self, deflect_deg=0.0):
        """Fin drag expressed as an addition to the BODY drag coefficient, so the
        1-D planner can use one number. Induced drag included. With the CFD table
        it is read at 30 m/s, the middle of the free fall - the Reynolds dependence
        is a few per cent either way."""
        if self.cfd:
            _, cd = fin_cfd_coeffs(math.radians(abs(deflect_deg)), FIN_CFD_REF_V,
                                   self.stall)
            return self.count * self.area * cd / self.body_area
        a = math.radians(min(abs(deflect_deg), self.stall))
        cl = min(self.cl_alpha * a, FIN_CL_MAX)  # same cap as fin_cl
        cd = FIN_CD0 + cl * cl / (math.pi * self.aspect * 0.85)
        return self.count * self.area * cd / self.body_area

    def describe(self):
        return (f"{self.count} fins ({'CFD table' if self.cfd else 'analytic'} aero), "
                f"{self.area * 1e4:.1f} cm2 each, AR {self.aspect:.2f}, "
                f"CL_alpha {self.cl_alpha:.2f} /rad, +/-{self.max_deflect:.0f} deg in "
                f"{self.travel_time * 1000:.0f} ms ({self.rate:.0f} deg/s), arm "
                f"{self.arm:.2f} m, roll arm {self.roll_arm * 1000:.0f} mm; "
                f"stall {self.stall:.0f} deg; airbrake adds dCd "
                f"{self.cd_extra(self.brake_max()):.3f}")

    def brake_max(self):
        """Largest splay the brake may use: the travel, or the stall less margin."""
        return min(self.max_deflect, self.stall - FIN_STALL_MARGIN)


@njit(cache=True, inline='always')
def fin_cl(alpha, cl_alpha, stall_deg=FIN_ALPHA_STALL):
    """NACA 0012 lift curve, linear then stalled - and it does stall: 15 deg of
    deflection on top of a few degrees of crossflow is right at the edge."""
    a_st = math.radians(stall_deg)
    cl_st = cl_alpha * a_st
    if cl_st > FIN_CL_MAX:
        cl_st = FIN_CL_MAX
    if alpha > a_st:
        return cl_st * math.exp(-(alpha - a_st) * 1.5)
    if alpha < -a_st:
        return -cl_st * math.exp(-(-alpha - a_st) * 1.5)
    cl = cl_alpha * alpha
    if cl > cl_st:
        cl = cl_st
    elif cl < -cl_st:
        cl = -cl_st
    return cl


@njit(cache=True, inline='always')
def fin_cfd_coeffs(alpha, v, stall_deg=FIN_ALPHA_STALL):
    """(CL, CD) of one fin from the CFD table, bilinear in |alpha| and airspeed,
    airspeed clamped to the 20-40 m/s the table covers. Odd in alpha for lift."""
    sgn = 1.0 if alpha >= 0.0 else -1.0
    a = abs(alpha)
    ad = math.degrees(a)
    w = (v - FIN_CFD_V[0]) / (FIN_CFD_V[1] - FIN_CFD_V[0])
    if w < 0.0:
        w = 0.0
    elif w > 1.0:
        w = 1.0
    a_last = FIN_CFD_AOA[FIN_CFD_AOA.shape[0] - 1]
    a_st = stall_deg
    cl = 0.0
    cd = 0.0
    for r in range(2):
        wr = (1.0 - w) if r == 0 else w
        cl_last = FIN_CFD_CL[r, FIN_CFD_AOA.shape[0] - 1]
        cd_last = FIN_CFD_CD[r, FIN_CFD_AOA.shape[0] - 1]
        if ad <= a_last:
            cl_r = np.interp(ad, FIN_CFD_AOA, FIN_CFD_CL[r])
            cd_r = np.interp(ad, FIN_CFD_AOA, FIN_CFD_CD[r])
        else:
            a_lin = ad if ad < a_st else a_st
            cl_lin = cl_last + FIN_CFD_SLOPE[r] * math.radians(a_lin - a_last)
            cd_r = cd_last + FIN_CFD_K[r] * (cl_lin * cl_lin - cl_last * cl_last)
            if ad > a_st:
                # stalled: lift decays, drag keeps growing like a flat plate
                cl_r = cl_lin * math.exp(-math.radians(ad - a_st) * 1.5)
                s1 = math.sin(a)
                s0 = math.sin(math.radians(a_st))
                cd_r += 2.0 * (s1 * s1 - s0 * s0)
            else:
                cl_r = cl_lin
        cl += wr * cl_r
        cd += wr * cd_r
    return sgn * cl, cd


@njit(cache=True)
def fin_forces(bx, by, bz, u1x, u1y, u1z, u2x, u2y, u2z,
               vx, vy, vz, wx, wy, wz, defl, n_fin, fin_area, fin_arm, roll_arm,
               cl_alpha, aspect, use_cfd, rho=RHO, k_int=1.0,
               stall_deg=FIN_ALPHA_STALL):
    """Total force and moment of the fin set, in world axes.

    `vx, vy, vz` is the velocity THROUGH THE AIR (wind already removed), `rho` the
    air density of this flight, and `k_int` the fin-body interference factor that
    multiplies the lift of a fin mounted on a body over the same fin alone.

    Each fin is a flat surface whose hinge is the spanwise direction r_i; positive
    deflection pushes along n_i = b x r_i. The fin sees the vehicle's airspeed plus
    the local velocity from the body rate (w x r), so the fins damp rotation on
    their own - that damping is a real, and here useful, part of the model.

    The force is applied at fin_arm along +b (the fins trail ABOVE the CG during a
    nose-down descent) and roll_arm out along r_i, which is what gives the set a
    roll moment the gimbal cannot produce.
    """
    fx = fy = fz = 0.0
    tx = ty = tz = 0.0
    for i in range(n_fin):
        ang = 2.0 * math.pi * i / n_fin
        ca, sa = math.cos(ang), math.sin(ang)
        rx = ca * u1x + sa * u2x
        ry = ca * u1y + sa * u2y
        rz = ca * u1z + sa * u2z
        nx = by * rz - bz * ry
        ny = bz * rx - bx * rz
        nz = bx * ry - by * rx
        # position of this fin's centre of pressure
        px = fin_arm * bx + roll_arm * rx
        py = fin_arm * by + roll_arm * ry
        pz = fin_arm * bz + roll_arm * rz
        # local airspeed at the fin
        lx = vx + (wy * pz - wz * py)
        ly = vy + (wz * px - wx * pz)
        lz = vz + (wx * py - wy * px)
        v2 = lx * lx + ly * ly + lz * lz
        if v2 < 1.0:
            continue
        v = math.sqrt(v2)
        va = -(lx * bx + ly * by + lz * bz)      # axial airspeed, nose-to-tail
        if va < 2.0:
            va = 2.0
        cross = lx * nx + ly * ny + lz * nz      # crossflow along +n
        alpha = math.radians(defl[i]) - cross / va
        q = 0.5 * rho * v2
        if use_cfd > 0.5:
            cl, cd = fin_cfd_coeffs(alpha, v, stall_deg)
        else:
            cl = fin_cl(alpha, cl_alpha, stall_deg)
            cd = FIN_CD0 + cl * cl / (math.pi * aspect * 0.85)
        lift = q * fin_area * cl * k_int
        drag = q * fin_area * cd
        # drag OPPOSING the fin's motion through the air, lift perpendicular to it
        # in the plane of n and the local flow (with no crossflow, that is n itself)
        ln = (lx * nx + ly * ny + lz * nz) / v2
        px_ = nx - ln * lx
        py_ = ny - ln * ly
        pz_ = nz - ln * lz
        pn = math.sqrt(px_ * px_ + py_ * py_ + pz_ * pz_)
        if pn < 1e-9:
            pn = 1e-9
        ffx = lift * px_ / pn - drag * lx / v
        ffy = lift * py_ / pn - drag * ly / v
        ffz = lift * pz_ / pn - drag * lz / v
        fx += ffx
        fy += ffy
        fz += ffz
        tx += py * ffz - pz * ffy
        ty += pz * ffx - px * ffz
        tz += px * ffy - py * ffx
    return fx, fy, fz, tx, ty, tz


def motor_arrays(motor: Motor):
    return motor.t.copy(), motor.f.copy(), motor.cum_impulse.copy()


def booster_arrays(booster: Booster):
    return booster.t.copy(), booster.f.copy(), booster.burned.copy()


@njit(cache=True, inline='always')
def _interp(x, xp, fp):
    if x <= xp[0]:
        return fp[0]
    if x >= xp[-1]:
        return fp[-1]
    return np.interp(x, xp, fp)


@njit(cache=True, inline='always')
def main_thrust(t, mt, mf):
    """Tabulated (un-throttled, un-dispersed) main-motor thrust [N]."""
    if t < 0.0 or t > mt[-1]:
        return 0.0
    return np.interp(t, mt, mf)


@njit(cache=True, inline='always')
def main_burned(t, mt, mc, prop_mass, i_total):
    """Propellant burned [kg]. The clamp wastes thrust, it does not slow the grain."""
    if t <= 0.0:
        return 0.0
    if t >= mt[-1]:
        return prop_mass
    return prop_mass * np.interp(t, mt, mc) / i_total


@njit(cache=True, inline='always')
def boost_thrust(tau, bt, bf):
    if tau < 0.0 or tau > bt[-1]:
        return 0.0
    return np.interp(tau, bt, bf)


@njit(cache=True, inline='always')
def boost_burned(tau, bt, bb, prop_mass):
    if tau <= 0.0:
        return 0.0
    if tau >= bt[-1]:
        return prop_mass
    return np.interp(tau, bt, bb)


# ======================================================================
# --- GUIDANCE ---------------------------------------------------------
@njit(cache=True, inline='always')
def clampf(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


@njit(cache=True, inline='always')
def guidance_dir(h, vx, vy, vz, mass, cd, ax_bias, ay_bias, area,
                 tilt_min=TILT_MIN, tilt_slope=TILT_SLOPE, tilt_cap=TILT_CAP,
                 nav_n=1.0, k_max=0.0, zx=0.0, zy=0.0):
    """Commanded thrust direction as a unit vector, plus t_go.

    A direction rather than a pair of angles: the two horizontal channels enter
    symmetrically, there is nothing to wrap and no gimbal lock. `a = -v/t_go` is
    the minimum-effort law for a terminal VELOCITY constraint with free final
    position; the drag term credits the deceleration the air is already providing,
    so the law stops over-tilting and over-throttling.
    """
    svz = abs(vz) if abs(vz) > 0.5 else 0.5
    hh = h if h > 0.1 else 0.1
    t_go = 2.0 * hh / svz
    if t_go < 0.25:
        t_go = 0.25

    # N = 1 brings the velocity down LINEARLY and reaches zero exactly at t_go,
    # so any disturbance on the way is still in the touchdown velocity. N > 1
    # front-loads the correction - the residual decays as (t/t_go)^N.
    #
    # And the gain N/t_go is the BANDWIDTH of this outer loop: it runs to
    # infinity as t_go -> 0, while the attitude loop it commands has a fixed
    # few rad/s. Once the outer loop is faster than the inner one the cascade
    # rings, and it does so in the last metre, right where the gates are read.
    # `k_max` caps it at a fraction of the attitude bandwidth.
    k_h = nav_n / t_go
    if k_max > 0.0 and k_h > k_max:
        k_h = k_max
    # (zx, zy): velocity the vehicle is still going to be GIVEN by inputs the
    # computer already knows about - see the booster handling in the caller. The
    # law steers the zero-effort velocity, not the current one.
    req_ax = -k_h * (vx + zx) + ax_bias
    req_ay = -k_h * (vy + zy) + ay_bias
    req_az = abs(vz) / t_go + G

    v = math.sqrt(vx * vx + vy * vy + vz * vz)
    if v > 0.01:
        df = 0.5 * RHO * area * cd * v * v
        req_ax += df * vx / v / mass
        req_ay += df * vy / v / mass
        req_az += df * vz / v / mass

    if req_az < 0.1:
        req_az = 0.1
    # tilt cone: wide up high, tight near the pad, identical in every azimuth
    max_tilt = math.radians(clampf(h * tilt_slope + tilt_min, 0.0, tilt_cap))
    tmax = math.tan(max_tilt)
    rh = math.sqrt(req_ax * req_ax + req_ay * req_ay)
    if rh > tmax * req_az and rh > 1e-12:
        s = tmax * req_az / rh
        req_ax *= s
        req_ay *= s
    n = math.sqrt(req_ax * req_ax + req_ay * req_ay + req_az * req_az)
    return req_ax / n, req_ay / n, req_az / n, t_go


@njit(cache=True, inline='always')
def gimbal_basis(bx, by, bz, gx, gy, gz):
    """Orthonormal basis (u1, u2) of the plane perpendicular to b.

    u1 is the body-fixed reference g made perpendicular to b, u2 = b x u1. Because
    g turns with the airframe, so do the two gimbal axes - which is what a
    bolted-on servo actually does.
    """
    d = gx * bx + gy * by + gz * bz
    ax, ay, az = gx - d * bx, gy - d * by, gz - d * bz
    n = math.sqrt(ax * ax + ay * ay + az * az)
    if n < 1e-6:
        ax, ay, az = 1.0 - bx * bx, -bx * by, -bx * bz
        n = math.sqrt(ax * ax + ay * ay + az * az)
    u1x, u1y, u1z = ax / n, ay / n, az / n
    return (u1x, u1y, u1z,
            by * u1z - bz * u1y, bz * u1x - bx * u1z, bx * u1y - by * u1x)


@njit(cache=True, inline='always')
def terminal_throttle(h, vz, mass, thrust_avail, k_min, k_max, thrust_other=0.0,
                      v_term=V_TERM_MAX):
    """Track vz_ref = -sqrt(2*a*h) for the last few metres.

    The caller only ever takes max(plan, terminal): a terminal law that REPLACES
    the plan cuts thrust while the vehicle is still fast and flies it into the
    ground with propellant left in the grain.
    """
    hh = h if h > 0.05 else 0.05
    vz_ref = -clampf(math.sqrt(2.0 * A_TERM * hh), 0.8, v_term)
    a_cmd = G + KP_VZ * (vz_ref - vz)
    if a_cmd > A_TERM_MAX:
        a_cmd = A_TERM_MAX
    if thrust_avail < 1.0:
        return k_min
    # `thrust_other` is axial thrust the clamp does not control - the booster. The
    # commanded specific force is for the whole vehicle, so the main motor only
    # owes what the booster is not already supplying.
    return clampf((mass * a_cmd - thrust_other) / thrust_avail, k_min, k_max)


@njit(cache=True, inline='always')
def terminal_active(h, vz, thrust_avail, mass):
    """Gate for the terminal law - and it is a NARROW gate on this vehicle.

    The reference lander can hold a slow 2 m/s approach for a second or two,
    because its grain still has thrust to spare. This one cannot: the burn is over
    2.6 s after ignition whatever the clamp does, and a vehicle that eases to
    -1 m/s at 3 m simply burns out up there and falls the rest of the way, arriving
    at 3+ m/s. So the profile is only allowed when the motor can actually still
    support it - thrust above weight - and the vehicle is already slow and low.
    Everywhere else the receding-horizon level flies it onto the pad with the
    motor still lit, which is what the fixed burn duration demands.
    """
    return h < H_TERM and vz > -3.0 and thrust_avail > 1.6 * mass * G


PLAN_HOLD = 0.30          # s the planned level is held before the projection
                          # assumes full clamp again - see k_from_plan


@njit(cache=True, inline='always')
def k_from_plan(k_level, t_since_plan, h, vz, mass, thrust_avail, k_min, k_max,
                thrust_other=0.0, v_term=V_TERM_MAX):
    """The commanded clamp level.

    THE PLAN IS ONE NUMBER. The reference vehicle carries a four-segment throttle
    ladder solved once per planner tick, which is the right family for a classic
    coast-then-slam suicide burn. It is the wrong family here: the clamp cannot
    save the grain, so the burn duration is fixed the moment the motor lights and
    the shape that matters is the TAIL, not the head. What this vehicle needs is a
    receding-horizon level - "the constant clamp that, applied from now on, puts me
    on the pad at half a metre per second" - re-solved ten times a second. The
    replan is what makes a constant level adaptive: it comes down through the burn
    exactly as much as the flight so far turned out to need.

    The level is held for PLAN_HOLD seconds and the projection then assumes FULL
    clamp for the rest of the burn. That detail is what makes one knob enough: the
    honest question at any instant is "how much do I waste right now, given that I
    can still use everything later", and a family that assumed the level was held
    to burnout answers a different question - it cannot express "coast now, slam
    later", so from a high ignition it burns too much too early and stops the
    vehicle in mid-air.

    The terminal law then takes over for the last few metres, and it REPLACES the
    level rather than adding to it: with 120 N against a 31 N weight the endgame
    problem is too much thrust, not too little.
    """
    if terminal_active(h, vz, thrust_avail, mass):
        return terminal_throttle(h, vz, mass, thrust_avail, k_min, k_max,
                                 thrust_other, v_term)
    if t_since_plan > PLAN_HOLD:
        return k_max
    return k_level


# ======================================================================
# --- PLANNER PROJECTION ----------------------------------------------
@njit(cache=True)
def project_vz(h0, vz0, t0, mass_extra, k_level,
               mt, mf, mc, prop_mass, i_total, cd, area, k_min, k_max,
               bt, bf, bb, b_prop, b_t_ign, dt, t_scale, ts_inf=-1.0, ts_tau=0.0):
    """Forward-integrate the vertical channel under a candidate plan.

    Returns the vertical speed at ground contact (negative = descending).

    It integrates all the way to the ground, INCLUDING the ballistic fall after
    burnout. Stopping the projection the moment the vehicle starts going back up
    would report a hoverslam that over-braked, coasted to a stop 8 m up and then
    fell back at 12 m/s as a success - which is exactly the failure mode that has
    to be planned against, because the grain cannot be saved for later.
    """
    h, vz, t = h0, vz0, t0
    dry = mass_extra
    kd = 0.5 * RHO * area * cd
    n = 0
    n_max = int(30.0 / dt)
    while h > 0.0 and n < n_max:
        # `t_scale` is what the accelerometer says this motor is really doing, as a
        # multiple of the table. It has to be IN here: this is the projection the
        # clamp planner solves ten times a second, so a motor running 10 % weak is
        # invisible to the plan without it. (It used to be: the argument was passed
        # in and never used, which quietly made the estimator a no-op for the one
        # consumer it was written for.)
        #
        # And it is the scale measured NOW. The scatter is a wander with a
        # correlation time (`ts_tau`), not a property of the motor, so the honest
        # forecast is that today's deviation decays back towards the table
        # (`ts_inf`) - not that it lasts to burnout. Holding it forever is what
        # made the planner throw away thrust on the strength of a strong first
        # half second and then arrive at 8 m/s, motor still burning, when the
        # scatter swung the other way.
        ts = t_scale
        if ts_tau > 0.0:
            ts = ts_inf + (t_scale - ts_inf) * math.exp(-(t - t0) / ts_tau)
        tn = main_thrust(t, mt, mf) * ts
        mass = dry + (prop_mass - main_burned(t, mt, mc, prop_mass, i_total))
        if b_t_ign < 1.0e5:
            mass -= boost_burned(t - b_t_ign, bt, bb, b_prop)
        t_b = 0.0
        if b_t_ign < 1.0e5:
            t_b = boost_thrust(t - b_t_ign, bt, bf) * ts
        k = k_from_plan(k_level, t - t0, h, vz, mass, tn, k_min, k_max,
                        t_b, V_TERM_BOOST if b_t_ign < 1.0e5 else V_TERM_MAX)
        thrust = tn * k + t_b
        a = (thrust - kd * vz * abs(vz)) / mass - G
        vz_new = vz + a * dt
        h += 0.5 * (vz + vz_new) * dt
        vz = vz_new
        t += dt
        n += 1
    return vz


@njit(cache=True)
def solve_plan(h, vz, t, mass_extra, mt, mf, mc, prop_mass, i_total, cd, area,
               k_min, k_max, bt, bf, bb, b_prop, b_t_ign, dt, target, t_scale,
               ts_inf=-1.0, ts_tau=0.0):
    """Pick the clamp level whose projected touchdown speed reaches `target`.

    The outcome is NOT monotone in the level: too little thrust crashes, enough
    lands, and too much stops the vehicle in mid-air with a spent grain and drops
    it from there. A plain bracketed root find on [0.1, 1.0] is therefore invalid -
    it converges happily onto the over-braking branch. The family is scanned
    coarsely instead, the FIRST crossing from below is bracketed, and only that
    bracket is bisected. The lowest level that meets the target is also the one
    that wastes the least and leaves the most room for the next replan.

    Returns (level, residual). When nothing reaches the target, the best level
    found comes back with its negative residual - which is what the booster rule
    reads to decide that the main motor alone cannot close this landing.
    """
    n_scan = 10
    best_k = k_min
    best_f = -1.0e9
    prev_k = K_MIN
    prev_f = 0.0
    lo = -1.0
    hi = -1.0
    for i in range(n_scan):
        k = k_min + (k_max - k_min) * i / (n_scan - 1)
        f = project_vz(h, vz, t, mass_extra, k,
                       mt, mf, mc, prop_mass, i_total, cd, area, k_min, k_max,
                       bt, bf, bb, b_prop, b_t_ign, dt, t_scale, ts_inf, ts_tau) - target
        if f > best_f:
            best_f = f
            best_k = k
        if f >= 0.0:
            if i == 0:
                return k_min, f
            lo, hi = prev_k, k
            break
        prev_k, prev_f = k, f
    if lo < 0.0:
        # No crossing on the scan grid. The feasible band in k can be narrower than
        # the grid step, so refine the PEAK by ternary search instead of giving up:
        # f(k) rises to a maximum and falls again, and the maximum is both the best
        # achievable landing and the honest input to the booster rule.
        a = best_k - (k_max - k_min) / (n_scan - 1)
        c = best_k + (k_max - k_min) / (n_scan - 1)
        if a < k_min:
            a = k_min
        if c > k_max:
            c = k_max
        for _ in range(12):
            m1 = a + (c - a) / 3.0
            m2 = c - (c - a) / 3.0
            f1 = project_vz(h, vz, t, mass_extra, m1,
                            mt, mf, mc, prop_mass, i_total, cd, area, k_min, k_max,
                            bt, bf, bb, b_prop, b_t_ign, dt, t_scale, ts_inf, ts_tau) - target
            f2 = project_vz(h, vz, t, mass_extra, m2,
                            mt, mf, mc, prop_mass, i_total, cd, area, k_min, k_max,
                            bt, bf, bb, b_prop, b_t_ign, dt, t_scale, ts_inf, ts_tau) - target
            if f1 > best_f:
                best_f, best_k = f1, m1
            if f2 > best_f:
                best_f, best_k = f2, m2
            if f1 < f2:
                a = m1
            else:
                c = m2
        return best_k, best_f
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        f = project_vz(h, vz, t, mass_extra, mid,
                       mt, mf, mc, prop_mass, i_total, cd, area, k_min, k_max,
                       bt, bf, bb, b_prop, b_t_ign, dt, t_scale, ts_inf, ts_tau) - target
        if f >= 0.0:
            hi = mid
        else:
            lo = mid
    return hi, 0.0


@njit(cache=True)
def project_rh(h0, vz0, t0, mass_extra, mt, mf, mc, prop_mass, i_total, cd, area,
               k_min, k_max, bt, bf, bb, b_prop, b_t_ign, target, t_scale=1.0):
    """Projection that RE-SOLVES the clamp level as it goes - the pre-flight model
    of what the flight computer will actually do.

    A single constant level, judged once at ignition, badly under-states what the
    vehicle can do from a high ignition: the receding-horizon controller starts
    near the clamp minimum, wastes the early part of the grain and comes up to full
    later, and no constant level can imitate that. Using the honest closed loop
    here is what makes the pre-flight ignition window match the flight.

    Only used pre-flight (once per entry state), never inside the 10 Hz loop, so
    it is integrated FINELY. That is not a detail. With the 30 ms inner step this
    used to carry, the projection came back 0.18 m/s pessimistic and - far worse -
    rough: neighbouring ignition altitudes 0.5 m apart differed by up to 0.17 m/s
    of pure integration noise. A feasibility test is a THRESHOLD on this number,
    so that noise decided whether an altitude was called usable, and the ignition
    plan became a coin flip in the entry state. Measured against a converged
    reference, 10 ms inside and 5 ms outside leave 0.009 m/s of bias and 0.015 m/s
    of roughness for 3.5x the cost - paid once per entry cell, never per flight.
    """
    dt = 0.005
    h, vz, t = h0, vz0, t0
    kd = 0.5 * RHO * area * cd
    k_level = k_max
    n = 0
    n_max = 4000
    since = 1.0e9
    while h > 0.0 and n < n_max:
        if since >= 0.1:
            k_level, _ = solve_plan(h, vz, t, mass_extra,
                                    mt, mf, mc, prop_mass, i_total, cd, area,
                                    k_min, k_max, bt, bf, bb, b_prop, b_t_ign,
                                    0.01, target, t_scale)
            since = 0.0
        tn = main_thrust(t, mt, mf) * t_scale
        mass = mass_extra + (prop_mass - main_burned(t, mt, mc, prop_mass, i_total))
        if b_t_ign < 1.0e5:
            mass -= boost_burned(t - b_t_ign, bt, bb, b_prop)
        t_b = 0.0
        if b_t_ign < 1.0e5:
            t_b = boost_thrust(t - b_t_ign, bt, bf) * t_scale
        k = k_from_plan(k_level, since, h, vz, mass, tn, k_min, k_max,
                        t_b, V_TERM_BOOST if b_t_ign < 1.0e5 else V_TERM_MAX)
        thrust = tn * k + t_b
        a = (thrust - kd * vz * abs(vz)) / mass - G
        vz_new = vz + a * dt
        h += 0.5 * (vz + vz_new) * dt
        vz = vz_new
        t += dt
        since += dt
        n += 1
    return vz


@njit(cache=True)
def freefall_to(h_start, h_target, vx0, vz0, cd, area, mass, dt):
    """Coupled 2-D drag free fall - the horizontal speed enters the drag magnitude,
    so a decoupled 1-D propagation over-predicts vx at ignition."""
    h, vx, vz, t = h_start, vx0, vz0, 0.0
    kd = 0.5 * RHO * area * cd / mass
    while h > h_target and t < 30.0:
        v = math.sqrt(vx * vx + vz * vz)
        ax = -kd * v * vx
        az = -kd * v * vz - G
        vxm, vzm = vx + 0.5 * ax * dt, vz + 0.5 * az * dt
        vm = math.sqrt(vxm * vxm + vzm * vzm)
        h += vzm * dt
        vx += -kd * vm * vxm * dt
        vz += (-kd * vm * vzm - G) * dt
        t += dt
    return vx, vz, t


@njit(cache=True)
def _find_ignition_impl(h_start, vx0, vz0, cd, cd_free, area, k_min, k_max, mass0,
                        delay_pad, boost_ready,
                        mt, mf, mc, prop_mass, i_total, bt, bf, bb, b_prop,
                        plan_target):
    """Body of `find_ignition` / `find_ignition_full`:
    returns (h_cmd, t_cmd, h_min, h_max, no_band).

    Three numbers decide it:

    * `h_min` - the lowest altitude from which SOME clamp level still lands softly.
      Below it nothing can be done, so it is the floor.
    * the igniter pad - the fall between the command and thrust onset, sized on the
      WORST-CASE delay and evaluated at the velocity actually reached down there. A
      hoverslam is asymmetric: igniting high is recoverable by throttling down,
      igniting low is not recoverable at all.
    * `h_max` - the highest altitude from which the landing still closes. The grain
      burns for its fixed 2.6 s whatever the clamp does, so igniting too high means
      burning out with altitude left and falling the rest of the way. The pad may
      never push the command above it.

    The altitude axis is SCANNED rather than bisected, because feasibility is an
    interval and not a half-line: bisection on an interval-valued predicate walks
    off one of its two edges.

    If a booster is carried and the on-board rule may use it, both edges are
    evaluated WITH it - the vehicle plans on the lower, safer ignition and the rule
    then decides in flight whether the D9 is actually needed.
    """
    b_ign = 0.0 if boost_ready > 0.5 else 1.0e6
    n = 24
    h_lo_ok = -1.0
    h_hi_ok = -1.0
    h_best = 0.5 * h_start
    vz_best = -1.0e9
    step = (h_start - 5.0) / (n - 1)
    for i in range(n):
        hh = 5.0 + i * step
        _, vzi, _ = freefall_to(h_start, hh, vx0, vz0, cd_free, area, mass0, 0.005)
        vz_td = project_rh(hh, vzi, 0.0, mass0 - prop_mass,
                           mt, mf, mc, prop_mass, i_total, cd, area, k_min, k_max,
                           bt, bf, bb, b_prop, b_ign, plan_target)
        if vz_td > vz_best:
            vz_best = vz_td
            h_best = hh
        if vz_td >= FEASIBLE_VZ:
            if h_lo_ok < 0.0:
                h_lo_ok = hh
            h_hi_ok = hh
        elif h_lo_ok > 0.0:
            break                      # the feasible band is one interval
    no_band = h_lo_ok < 0.0
    if no_band:
        # No altitude closes the landing at all. Take the least-bad one rather than
        # an arbitrary default: the flight is going to be scored on how hard it
        # arrives, and this is where it arrives softest. Refine it properly - the
        # scan grid is coarse and the peak is what the whole plan now rests on.
        a = h_best - step
        c = h_best + step
        if a < 5.0:
            a = 5.0
        if c > h_start - 1.0:
            c = h_start - 1.0
        for _ in range(12):
            m1 = a + (c - a) / 3.0
            m2 = c - (c - a) / 3.0
            _, v1, _ = freefall_to(h_start, m1, vx0, vz0, cd_free, area, mass0, 0.005)
            f1 = project_rh(m1, v1, 0.0, mass0 - prop_mass,
                            mt, mf, mc, prop_mass, i_total, cd, area, k_min, k_max,
                            bt, bf, bb, b_prop, b_ign, plan_target)
            _, v2, _ = freefall_to(h_start, m2, vx0, vz0, cd_free, area, mass0, 0.005)
            f2 = project_rh(m2, v2, 0.0, mass0 - prop_mass,
                            mt, mf, mc, prop_mass, i_total, cd, area, k_min, k_max,
                            bt, bf, bb, b_prop, b_ign, plan_target)
            if f1 > vz_best:
                vz_best, h_best = f1, m1
            if f2 > vz_best:
                vz_best, h_best = f2, m2
            if f1 < f2:
                a = m1
            else:
                c = m2
        h_lo_ok = h_hi_ok = h_best
    # refine both edges
    lo, hi = max(5.0, h_lo_ok - step), h_lo_ok
    for _ in range(8):
        mid = 0.5 * (lo + hi)
        _, vzi, _ = freefall_to(h_start, mid, vx0, vz0, cd_free, area, mass0, 0.005)
        vz_td = project_rh(mid, vzi, 0.0, mass0 - prop_mass,
                           mt, mf, mc, prop_mass, i_total, cd, area, k_min, k_max,
                           bt, bf, bb, b_prop, b_ign, plan_target)
        if vz_td >= FEASIBLE_VZ:
            hi = mid
        else:
            lo = mid
    h_min = hi
    lo, hi = h_hi_ok, min(h_start - 1.0, h_hi_ok + step)
    for _ in range(8):
        mid = 0.5 * (lo + hi)
        _, vzi, _ = freefall_to(h_start, mid, vx0, vz0, cd_free, area, mass0, 0.005)
        vz_td = project_rh(mid, vzi, 0.0, mass0 - prop_mass,
                           mt, mf, mc, prop_mass, i_total, cd, area, k_min, k_max,
                           bt, bf, bb, b_prop, b_ign, plan_target)
        if vz_td >= FEASIBLE_VZ:
            lo = mid
        else:
            hi = mid
    h_max = lo

    if no_band:
        # There is no band to sit inside, only a best point - so there is nothing
        # to cap the pad against either. Leaving h_max at the peak (which is what
        # the edge refinements above collapse to) would silently throw the PAD
        # away, and that is the worst of both worlds: the command goes out at the
        # one altitude that works, the igniter then takes its 0-300 ms, and every
        # flight lights BELOW the only point that had a chance. Measured on the
        # no-booster vehicle, that alone was the difference between 20 % and 70 %.
        h_max = h_start - 1.0
    _, vz_at, _ = freefall_to(h_start, h_min, vx0, vz0, cd_free, area, mass0, 0.005)
    pad = abs(vz_at) * delay_pad + 0.5 * G * delay_pad * delay_pad
    h_cmd = h_min + pad
    if h_cmd > h_max:
        # The igniter spread is wider than the whole feasible band, so no command
        # altitude can cover every delay. Sitting in the middle of the BAND is the
        # instinctive choice and it is wrong: the ignition point is spread over
        # ~14 m whatever we do, so what maximises the overlap is putting the
        # command at the band's TOP and letting the spread hang down through it.
        # Anything lower throws away the short-delay flights at the top as well as
        # the long-delay ones at the bottom.
        h_cmd = h_max
    if h_cmd > h_start - 1.0:
        h_cmd = h_start - 1.0
    _, _, t_cmd = freefall_to(h_start, h_cmd, vx0, vz0, cd_free, area, mass0, 0.005)
    return h_cmd, t_cmd, h_min, h_max, 1.0 if no_band else 0.0


@njit(cache=True)
def find_ignition_full(h_start, vx0, vz0, cd, cd_free, area, k_min, k_max, mass0,
                       delay_pad, boost_ready,
                       mt, mf, mc, prop_mass, i_total, bt, bf, bb, b_prop,
                       plan_target=PLAN_TARGET_VZ):
    """`find_ignition` with the whole feasible band exposed.

    Returns (h_cmd, t_cmd, h_min, h_max, no_band). `h_max` is the top edge of the
    band and `no_band` is 1.0 when no altitude closes the landing at all (then
    h_min is the least-bad altitude and h_max is only the cap the pad may use).
    Arguments and everything else are as documented on `find_ignition`.
    """
    return _find_ignition_impl(h_start, vx0, vz0, cd, cd_free, area, k_min, k_max,
                               mass0, delay_pad, boost_ready, mt, mf, mc, prop_mass,
                               i_total, bt, bf, bb, b_prop, plan_target)


@njit(cache=True)
def find_ignition(h_start, vx0, vz0, cd, cd_free, area, k_min, k_max, mass0,
                  delay_pad, boost_ready,
                  mt, mf, mc, prop_mass, i_total, bt, bf, bb, b_prop,
                  plan_target=PLAN_TARGET_VZ):
    """Commanded ignition altitude and the matching command time.

    PUBLIC AND STABLE: the name, the argument order and the (h_cmd, t_cmd, h_min)
    return value are part of the flight-software export interface
    (landsim_export.py); extend through `find_ignition_full`, never in place.
    See `_find_ignition_impl` for the method.
    """
    h_cmd, t_cmd, h_min, _, _ = _find_ignition_impl(
        h_start, vx0, vz0, cd, cd_free, area, k_min, k_max, mass0, delay_pad,
        boost_ready, mt, mf, mc, prop_mass, i_total, bt, bf, bb, b_prop, plan_target)
    return h_cmd, t_cmd, h_min


# ======================================================================
# --- THE PLANT --------------------------------------------------------
# One flight, from the entry altitude to touchdown. Everything the vehicle does -
# free fall, the igniter delay, the burn, the clamp, both gimbal channels, the
# uncontrolled roll - happens inside this loop at DT_PHYS.
# ======================================================================
@njit(cache=True)
def fly(seed, h_start, vx0, vz0, m_gross, cd, cd_burn, wn, zeta, wn_fin, zeta_fin,
        roll_gain, sched_tvc, sched_fin,
        n_boost, use_boost_rule, roll_max, ign_delay_max, delay_pad,
        thr_scatter, thr_tau, lidar_acq, alt_bias_max, lidar_blend, alt_pad,
        gyro_ff, use_t_est, plan_target,
        tilt_min, tilt_slope, tilt_cap,
        n_fin, fin_area, fin_arm, fin_roll_arm, fin_cl_alpha, fin_aspect,
        fin_max, fin_rate, fin_brake_mode, fin_drift, fin_cfd, cd_free, b_cant, b_azim,
        veh, env, mt, mf, mc, prop_mass, i_total, bt, bf, bb, b_prop, b_total,
        tel, n_tel, h_cmd_in):
    np.random.seed(seed)
    out = np.zeros(N_OUT, dtype=np.float64)

    # ---- vehicle and actuators ----
    # Read from the array rather than from module constants, so every one of them is
    # a simulation input the GUI and the command line can change.
    area = veh[V_AREA]
    it_coef = veh[V_IT]          # transverse MMOI per kg of CURRENT mass
    ia_coef = veh[V_IA]          # roll MMOI per kg
    l_gimb = veh[V_LGIMB]
    l_cp = veh[V_LCP]
    cna = veh[V_CNA]
    srv_max = veh[V_SRV_MAX]
    srv_ratio = veh[V_SRV_RATIO]
    srv_speed = veh[V_SRV_SPEED]
    srv_accel = veh[V_SRV_ACCEL]
    srv_quant = veh[V_SRV_QUANT]
    thr_speed = veh[V_THR_SPEED]
    thr_accel = veh[V_THR_ACCEL]
    k_min = veh[V_KMIN]
    k_max = veh[V_KMAX]
    gs_full = veh[V_GS_FULL]
    gs_empty = veh[V_GS_EMPTY]
    gj_full = veh[V_GJ_FULL]
    gj_empty = veh[V_GJ_EMPTY]
    twd_comp = veh[V_TWD_COMP]
    twd_wf = veh[V_TWD_WF]
    twd_wmax = veh[V_TWD_WMAX]
    twd_kmodel = veh[V_TWD_KMODEL]
    twd_wm = veh[V_TWD_SRV_WN]

    # ---- per-flight draws ------------------------------------------------
    ign_delay = np.random.uniform(0.0, ign_delay_max)
    roll_rate = math.radians(np.random.uniform(0.0, roll_max))
    if np.random.random() < 0.5:
        roll_rate = -roll_rate
    align = math.radians(np.random.normal() * SIG_ALIGN)
    align_az = np.random.uniform(0.0, 2.0 * math.pi)
    # Which way up the airframe is at release. Nothing in the vehicle cares about
    # roll ATTITUDE - but the D9 does: it is bolted on at a body-fixed azimuth and
    # canted, so its side force points somewhere definite relative to the entry
    # velocity. With this angle left at zero the booster always pushed the same way
    # across the drift, and the grid came out asymmetric in +/-vx for a vehicle
    # that is otherwise mirror-symmetric - measured, 69.7 % at +7 m/s against
    # 62.7 % at -7 m/s. That asymmetry was the missing draw, not the physics.
    roll_phase = np.random.uniform(0.0, 2.0 * math.pi)
    # How wrong the altitude is before the lidar has the ground. Drawn every flight
    # whether or not it is used, so that turning the dispersion off does not shift
    # every other draw in the stream and make two campaigns incomparable.
    alt_bias = np.random.uniform(-1.0, 1.0) * alt_bias_max
    bias_now = alt_bias          # what the error is RIGHT NOW (see the loop)
    acquired = False

    # ---- environment, sensor and hardware draws: their own stream -------------
    rst = np.zeros(1, dtype=np.uint64)
    rst[0] = np.uint64(seed) * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
    w_mean = env[E_WIND] * _rng_u01(rst)                 # at 10 m
    w_dir = 2.0 * math.pi * _rng_u01(rst)
    w_cx, w_cy = math.cos(w_dir), math.sin(w_dir)
    gust_sig = env[E_GUST]
    gust_x = gust_sig * _rng_normal(rst)                 # start stationary
    gust_y = gust_sig * _rng_normal(rst)
    gust_z = 0.5 * gust_sig * _rng_normal(rst)
    rho_f = RHO * clampf(1.0 + env[E_RHO_SIG] * _rng_normal(rst), 0.8, 1.2)
    mis = math.radians(abs(env[E_MISALIGN] * _rng_normal(rst)))
    mis_az = 2.0 * math.pi * _rng_u01(rst)
    att_sig = math.radians(env[E_ATT_SIG])
    att_e1 = att_sig * _rng_normal(rst)                  # body-fixed, rad
    att_e2 = att_sig * _rng_normal(rst)
    gb_sig = math.radians(env[E_GYRO_BIAS])
    gb1 = gb_sig * _rng_normal(rst)                      # body-fixed, rad/s
    gb2 = gb_sig * _rng_normal(rst)
    gb3 = gb_sig * _rng_normal(rst)
    g_noise = math.radians(env[E_GYRO_NOISE])
    vel_sig = env[E_VEL_SIG]
    ev_x = vel_sig * _rng_normal(rst)
    ev_y = vel_sig * _rng_normal(rst)
    ev_z = vel_sig * _rng_normal(rst)
    acc_noise = env[E_ACC_NOISE]
    plume_ct = env[E_PLUME_CT]
    xflow_cd = env[E_XFLOW]
    planform = env[E_BODY_LEN] * 2.0 * math.sqrt(veh[V_AREA] / math.pi)
    xflow_arm = env[E_XFLOW_ARM]
    fin_k = env[E_FIN_K] if env[E_FIN_K] > 0.0 else 1.0
    att_ki = env[E_ATT_KI]
    tilt_plan = env[E_TILT_PLAN] > 0.5
    guid_n = env[E_GUID_N] if env[E_GUID_N] > 0.0 else 1.0
    guid_kmax = env[E_GUID_KMAX]
    guid_zev = env[E_GUID_ZEV] > 0.5
    wind_obs = env[E_WIND_OBS] > 0.5
    plan_ts_tau = env[E_PLAN_TAU]
    wex = wey = 0.0              # on-board wind estimate [m/s], world horizontal
    wpx = wpy = wpz = 0.0        # the observer's predicted transverse rate
    obs_run = False
    h_obs = -1.0                 # altitude at which the estimate was last updated
    wbx = wby = 0.0              # the wind the computer is using right now
    b_imp = 0.0                  # booster total impulse [N s], from its table
    for _i in range(bt.shape[0] - 1):
        b_imp += 0.5 * (bf[_i] + bf[_i + 1]) * (bt[_i + 1] - bt[_i])
    fin_ff = env[E_FIN_FF]       # free-fall fin mode: 0 asleep, 1 passive, 2 trim
    fin_stall = env[E_FIN_STALL] if env[E_FIN_STALL] > 0.0 else FIN_ALPHA_STALL
    fin_amax = fin_stall - FIN_STALL_MARGIN
    att_err_deg = 0.0
    cmd_uz = 1.0
    wind_known = env[E_WIND_KNOWN] > 0.5
    s_thr = 0.0                                  # instantaneous thrust deviation
    # What the FLIGHT COMPUTER believes the motor is doing, as a multiple of the
    # tabulated curve. It starts at 1.0 (it has only the table) and is corrected from
    # the accelerometer once the motor lights. This is the single most valuable
    # measurement on the vehicle: the +/-15 % thrust scatter is the dominant
    # dispersion, and an accelerometer turns it from an unknown into a known.
    t_scale = 1.0
    a_axial_meas = 0.0        # what a body-axial accelerometer reads [m/s2]
    f_ax_aero = 0.0           # the aerodynamic part of it, which the computer models

    mass0 = m_gross + n_boost * b_total          # carried boosters are dead weight
    dry = mass0 - prop_mass

    # ---- pre-flight plan -------------------------------------------------
    # The pre-flight plan depends only on the ENTRY STATE, never on the dispersion
    # draws (the vehicle cannot know its igniter delay in advance), so a campaign
    # solves it once per grid cell and passes it in - it costs more than the flight
    # itself.
    # The planner's 1-D projection only cares about the vertical, so it is handed
    # the booster's AXIAL component - a 15 deg cant costs 3.4 % of its impulse
    # upwards, and the rest goes sideways where the horizontal channel gets it.
    bf_ax = bf * math.cos(b_cant)
    boost_ready = 1.0 if (n_boost > 0.5 and use_boost_rule > 0.5) else 0.0
    if h_cmd_in > 0.0:
        h_cmd = h_cmd_in
    else:
        h_cmd, _, _ = find_ignition(h_start, vx0, vz0, cd_burn, cd_free, area,
                                    k_min, k_max, mass0, delay_pad, boost_ready,
                                    mt, mf, mc, prop_mass, i_total,
                                    bt, bf_ax, bb, b_prop, plan_target)

    # ---- state -----------------------------------------------------------
    x, y, h = 0.0, 0.0, h_start
    vx, vy, vz = vx0, 0.0, vz0
    # The vehicle is released nose-down and upright, so the thrust axis starts along
    # +z. It is NOT initialised along -v: the airframe weathercocks into the relative
    # wind by itself during the free fall, and letting the plant do that is what makes
    # the entry attitude consistent with the entry state instead of assumed.
    bx, by, bz = 0.0, 0.0, 1.0
    # small physical alignment error
    px, py, pz = 1.0, 0.0, 0.0
    pn = math.sqrt(px * px + py * py + pz * pz)
    if pn < 1e-6:
        px, py, pz, pn = 1.0, 0.0, 0.0, 1.0
    px, py, pz = px / pn, py / pn, pz / pn
    qx = by * pz - bz * py
    qy = bz * px - bx * pz
    qz = bx * py - by * px
    ex = math.cos(align_az) * px + math.sin(align_az) * qx
    ey = math.cos(align_az) * py + math.sin(align_az) * qy
    ez = math.cos(align_az) * pz + math.sin(align_az) * qz
    bx += align * ex
    by += align * ey
    bz += align * ez
    bn = math.sqrt(bx * bx + by * by + bz * bz)
    bx, by, bz = bx / bn, by / bn, bz / bn
    # body-fixed transverse reference axis (marks the roll orientation)
    gx, gy, gz = px, py, pz
    d = gx * bx + gy * by + gz * bz
    gx, gy, gz = gx - d * bx, gy - d * by, gz - d * bz
    gn = math.sqrt(gx * gx + gy * gy + gz * gz)
    gx, gy, gz = gx / gn, gy / gn, gz / gn
    # ... turned to this flight's roll phase (Rodrigues about b, which g is already
    # perpendicular to, so the rotation is just the 2-D one in that plane)
    cr, sr = math.cos(roll_phase), math.sin(roll_phase)
    kgx = by * gz - bz * gy
    kgy = bz * gx - bx * gz
    kgz = bx * gy - by * gx
    gx, gy, gz = (cr * gx + sr * kgx, cr * gy + sr * kgy, cr * gz + sr * kgz)
    # angular rate: the inherited spin about the body axis
    wx, wy, wz = roll_rate * bx, roll_rate * by, roll_rate * bz

    # What the FLIGHT COMPUTER thinks the state is (sample-and-hold at 200 Hz).
    evx, evy, evz = vx0, 0.0, vz0
    ebx, eby, ebz = bx, by, bz
    ewx = ewy = ewz = 0.0
    a_meas = 0.0
    iex = iey = iez = 0.0          # attitude-error integral
    n_lag = int(env[E_LAG] / (DT_PHYS * CTRL_DIV) + 0.5)
    if n_lag > 15:
        n_lag = 15
    lag_buf = np.zeros((16, 6))
    lag_pos = 0
    act1 = act2 = 0.0
    act_f = np.zeros(4)
    wind_x = wind_y = wind_z = 0.0
    defl = np.zeros(4)           # fin deflections [deg]
    defl_cmd = np.zeros(4)
    ctrl_arr = np.zeros(4)
    xflow = np.zeros(4)
    fin_brake_now = 0.0
    srv1 = srv2 = 0.0            # servo angles [deg]
    sr1 = sr2 = 0.0              # servo rates [deg/s]
    cmd1 = cmd2 = 0.0
    # the swinging motor: pre-filter state (NOZZLE rad, rad/s) and a short history
    # of it, which the momentum-consistent feedback reads `twd_lag` old
    pf1 = pf2 = 0.0
    pfd1 = pfd2 = 0.0
    sm1 = sm2 = 0.0              # servo MODEL: nozzle rad, rad/s
    smd1 = smd2 = 0.0
    n_twd = int(veh[V_TWD_LAG] / (DT_PHYS * CTRL_DIV) + 0.5)
    if n_twd > 15:
        n_twd = 15
    twd_buf = np.zeros((16, 4))
    twd_pos = 0
    k_hat = 0.0                  # the computer's K = J_p + S*L [kg m2]
    q_hinge_max = 0.0            # peak torque the nozzle hinge needed [N m]
    tq_twd_max = 0.0             # peak reaction torque on the airframe [N m]
    # The clamp starts WIDE OPEN and stays open through the ignition transient. A
    # clamp that is already blocking when the grain lights is sitting in the path of
    # the chuff: it eats the startup spike, and the actuator then has to travel the
    # whole range while the thrust is still climbing. Physically it is also the safe
    # position - nothing diverted, nothing to choke. The gate below re-hands control
    # to the planner once the motor is actually running (30 % of peak table thrust).
    k_act, k_rate_act = k_max, 0.0
    k_cmd = k_max
    k_level = k_max
    f_gate = THRUST_GATE_FRAC * mf.max()   # thrust above which the clamp may close
    gate_open = True                       # latch: opens once, never re-opens

    t = 0.0
    t_ign_cmd = -1.0
    t_burn0 = -1.0               # absolute time of thrust onset
    engine_on = False
    b_t_ign = 1.0e6              # booster ignition, in BURN time
    boost_used = 0.0
    ax_bias = ay_bias = 0.0
    max_tilt = 0.0
    dv_clamp = 0.0
    dv_tilt = 0.0
    s_thr_sum = 0.0
    s_thr_n = 0.0
    k_sum = 0.0
    k_n = 0.0
    h_ign_real = 0.0
    step = 0
    tel_i = 0

    while t < 40.0:
        # ---------------- what the computer believes its altitude is ----------
        # `h` is the truth and only the physics may read it. Everything the flight
        # computer decides - when to light the motor, what the clamp planner is
        # solving from, where the guidance points, when the terminal law takes
        # over - reads `h_est` instead, which carries the bias until the lidar
        # acquires the ground and then does not.
        if (not acquired) and lidar_acq > 0.0 and h <= lidar_acq:
            acquired = True
        if acquired:
            if lidar_blend > 0.0:
                # ease the correction in over a time constant instead of stepping
                f = DT_PHYS / lidar_blend
                if f > 1.0:
                    f = 1.0
                bias_now -= bias_now * f
            else:
                bias_now = 0.0       # what a real filter does: it snaps
        # The margin is the worst-case version of the same number: "I may be this
        # much LOWER than my altimeter says". Padding the ignition trigger alone
        # was measured and bought nothing (86.1 % against 86.3 %) - because the
        # bias is not a one-off error at ignition, it is in every plan the vehicle
        # solves for the whole burn. Biasing the altitude the guidance works from
        # makes it brake as if it were that much lower, all the way down, which is
        # a different and much bigger lever.
        h_est = h + bias_now - (0.0 if acquired else alt_pad)

        # ---------------- ignition logic ----------------
        if t_ign_cmd < 0.0 and h_est <= h_cmd:
            t_ign_cmd = t
        if t_burn0 < 0.0 and t_ign_cmd >= 0.0 and t - t_ign_cmd >= ign_delay:
            t_burn0 = t
            h_ign_real = h
        tb = t - t_burn0 if t_burn0 >= 0.0 else -1.0
        engine_on = tb >= 0.0 and tb <= mt[-1]

        # ---------------- thrust ----------------
        # instantaneous scatter: an OU process bounded at +/-15 %, correlated over
        # a 0.7 s window, so the deviation is a slow wander rather than white noise
        s_thr += (-s_thr / thr_tau) * DT_PHYS + thr_scatter * 0.5 * math.sqrt(
            2.0 * DT_PHYS / thr_tau) * np.random.normal()
        s_thr = clampf(s_thr, -thr_scatter, thr_scatter)

        t_table = main_thrust(tb, mt, mf) if tb >= 0.0 else 0.0
        t_nom = t_table * (1.0 + s_thr) if tb >= 0.0 else 0.0
        # The gate latches shut the first time the motor makes real thrust. It is
        # driven by the TABLE value, not the dispersed one, so a scatter draw cannot
        # rattle it open and shut; and it never re-opens, so tail-off - where the
        # thrust falls back below 30 % on the way down - is left to the planner.
        if gate_open and t_table >= f_gate:
            gate_open = False
        mass = dry + prop_mass
        if tb > 0.0:
            mass = dry + (prop_mass - main_burned(tb, mt, mc, prop_mass, i_total))
        thr_boost = 0.0
        if b_t_ign < 1.0e5 and tb >= 0.0:
            thr_boost = boost_thrust(tb - b_t_ign, bt, bf) * (1.0 + s_thr)
            mass -= boost_burned(tb - b_t_ign, bt, bb, b_prop)

        # ---------------- planner, 10 Hz ----------------
        if step % PLAN_DIV == 0 and t_ign_cmd >= 0.0 and h_est > 0.05:
            tb_p = tb if tb >= 0.0 else 0.0
            # With tilt-aware planning the projection is told how much of the
            # thrust actually points up right now; the 1-D model otherwise assumes
            # all of it does, and is optimistic by 1 - cos(tilt) for the whole burn.
            ts_p = t_scale * (1.0 - env[E_PLAN_MARGIN])
            if tilt_plan:
                ts_p *= clampf(ebz, 0.5, 1.0)
            ts_i = ts_p / t_scale        # the table, with the same discounts
            k_level, resid = solve_plan(h_est, evz, tb_p, dry,
                                        mt, mf, mc, prop_mass, i_total, cd_burn, area,
                                        k_min, k_max, bt, bf_ax, bb, b_prop,
                                        b_t_ign, 0.02, plan_target, ts_p,
                                        ts_i, plan_ts_tau)
            # ---- the booster rule ----
            # A D9 is a one-way door: it cannot be throttled, stopped or relit. So it
            # is lit only once the plan says the main motor CANNOT close the landing
            # even at full clamp - and only while there is still burn left for it to
            # matter. If that never happens, it is never used.
            if (use_boost_rule > 0.5 and n_boost > 0.5 and b_t_ign > 1.0e5
                    and resid < -1.0):
                b_t_ign = tb_p
                boost_used = 1.0
        if engine_on or (t_burn0 < 0.0 and t_ign_cmd >= 0.0):
            # The plant flies the SAME clamp law the projection assumed, terminal
            # phase included. Anything else and the planner is solving for a vehicle
            # that does not exist.
            # ... and on what the COMPUTER knows: the table times its own thrust
            # estimate. This used to be handed `t_nom`, the true dispersed thrust -
            # the one number on the vehicle nothing on board can read - so the
            # terminal law was dividing by a perfect measurement of the +/-15 %
            # scatter and the campaign flattered it.
            t_b_e = 0.0
            if b_t_ign < 1.0e5 and tb >= 0.0:
                t_b_e = boost_thrust(tb - b_t_ign, bt, bf_ax) * t_scale
            k_cmd = k_from_plan(k_level, 0.0, h_est, evz, mass, t_table * t_scale,
                                k_min, k_max, t_b_e,
                                V_TERM_BOOST if b_t_ign < 1.0e5 else V_TERM_MAX)
            if gate_open:
                # Ignition transient: full open, whatever the planner wants. The
                # planner's projection assumes its own clamp level from t = 0, so
                # this is a small modelling mismatch - it lasts the few tens of ms
                # the grain needs to come up to 30 %, over which the impulse the
                # clamp could have diverted is negligible.
                k_cmd = k_max

        # ---------------- controller, 200 Hz ----------------
        if step % CTRL_DIV == 0:
            dt_c = DT_PHYS * CTRL_DIV
            # ---- sensors: what the flight computer gets this tick ----
            # Every error process is an Ornstein-Uhlenbeck wander (exact
            # discretisation), so it has the stated 1-sigma at any instant and
            # changes on its own time scale - an attitude estimate drifts, it does
            # not jitter. Gyro noise is white on top of a fixed bias.
            t1x, t1y, t1z, t2x, t2y, t2z = gimbal_basis(bx, by, bz, gx, gy, gz)
            if att_sig > 0.0:
                fa_ = math.exp(-dt_c / env[E_ATT_TAU])
                fb_ = att_sig * math.sqrt(1.0 - fa_ * fa_)
                att_e1 = att_e1 * fa_ + fb_ * _rng_normal(rst)
                att_e2 = att_e2 * fa_ + fb_ * _rng_normal(rst)
            ebx = bx + att_e1 * t1x + att_e2 * t2x
            eby = by + att_e1 * t1y + att_e2 * t2y
            ebz = bz + att_e1 * t1z + att_e2 * t2z
            ebn = math.sqrt(ebx * ebx + eby * eby + ebz * ebz)
            ebx, eby, ebz = ebx / ebn, eby / ebn, ebz / ebn
            if vel_sig > 0.0:
                fa_ = math.exp(-dt_c / env[E_VEL_TAU])
                fb_ = vel_sig * math.sqrt(1.0 - fa_ * fa_)
                ev_x = ev_x * fa_ + fb_ * _rng_normal(rst)
                ev_y = ev_y * fa_ + fb_ * _rng_normal(rst)
                ev_z = ev_z * fa_ + fb_ * _rng_normal(rst)
            evx, evy, evz = vx + ev_x, vy + ev_y, vz + ev_z
            ewx = wx + gb1 * t1x + gb2 * t2x + gb3 * bx
            ewy = wy + gb1 * t1y + gb2 * t2y + gb3 * by
            ewz = wz + gb1 * t1z + gb2 * t2z + gb3 * bz
            if g_noise > 0.0:
                ewx += g_noise * _rng_normal(rst)
                ewy += g_noise * _rng_normal(rst)
                ewz += g_noise * _rng_normal(rst)
            a_meas = a_axial_meas
            if acc_noise > 0.0:
                a_meas += acc_noise * _rng_normal(rst)
            # turbulence, advanced at the same rate
            if gust_sig > 0.0:
                fa_ = math.exp(-dt_c / env[E_GUST_TAU])
                fb_ = gust_sig * math.sqrt(1.0 - fa_ * fa_)
                gust_x = gust_x * fa_ + fb_ * _rng_normal(rst)
                gust_y = gust_y * fa_ + fb_ * _rng_normal(rst)
                gust_z = gust_z * fa_ + 0.5 * fb_ * _rng_normal(rst)
            # body-fixed gimbal / fin axes, needed by everything below
            c1x, c1y, c1z, c2x, c2y, c2z = gimbal_basis(ebx, eby, ebz, gx, gy, gz)
            # Feed the canted booster's side force forward. The flight computer
            # knows it lit the D9 and knows which way the airframe is pointing, so
            # the 15 deg cant is a KNOWN horizontal input, not a disturbance to be
            # discovered through the velocity error. Subtracting it here lets the
            # main motor cancel it while the vehicle stays vertical, instead of the
            # guidance chasing the drift it causes.
            bxf = byf = 0.0
            zvx = zvy = 0.0
            if thr_boost > 0.0 and guid_zev:
                tau_b = tb - b_t_ign
                rem = (1.0 - boost_burned(tau_b, bt, bb, b_prop) / b_prop)
                dv_b = rem * b_imp * t_scale * math.sin(b_cant) / mass
                # the side force is bolted to the airframe: if the roll damper has
                # not stopped the spin, the remaining impulse is smeared round an
                # arc of w_roll * T_left and its resultant is the chord
                phi = (ewx * ebx + ewy * eby + ewz * ebz) * (bt[-1] - tau_b)
                az_b = b_azim + 0.5 * phi
                if abs(phi) > 1e-3:
                    dv_b *= abs(math.sin(0.5 * phi) / (0.5 * phi))
                zvx = -dv_b * (math.cos(az_b) * c1x + math.sin(az_b) * c2x)
                zvy = -dv_b * (math.cos(az_b) * c1y + math.sin(az_b) * c2y)
            elif thr_boost > 0.0:
                mfx = math.cos(b_azim) * c1x + math.sin(b_azim) * c2x
                mfy = math.cos(b_azim) * c1y + math.sin(b_azim) * c2y
                sb = math.sin(b_cant)
                # (table x the computer's own thrust-scale estimate - this read
                # `thr_boost`, the true dispersed thrust, which nothing on board
                # can know)
                tb_e = boost_thrust(tb - b_t_ign, bt, bf) * t_scale
                bxf = tb_e * sb * mfx / mass
                byf = tb_e * sb * mfy / mass
            ux, uy, uz, t_go = guidance_dir(h_est, evx, evy, evz, mass, cd_burn,
                                            ax_bias + bxf, ay_bias + byf, area,
                                            tilt_min, tilt_slope, tilt_cap, guid_n,
                                            guid_kmax, zvx, zvy)
            # ---- aerodynamic drift nulling, before the motor is lit ----
            # The body's own normal force is a free horizontal actuator while the
            # vehicle is still falling: tilting the thrust axis TOWARDS the drift
            # increases the component of the airflow perpendicular to the body, and
            # that normal force pushes back against the drift. Killing the sideways
            # velocity here costs no propellant at all, and it is worth more than
            # that - the burn can then be flown nearly vertical instead of spending
            # its thrust on steering, which is the one thing this vehicle cannot
            # afford. It is handed over to the ordinary guidance law once the
            # attitude loop wakes up for the ignition.
            if (fin_drift > 0.5 and t_ign_cmd < 0.0
                    and h_est > h_cmd + FIN_CTRL_LEAD and n_fin > 0.5):
                vh_m = math.sqrt(evx * evx + evy * evy)
                if vh_m > 0.2:
                    tl = math.tan(math.radians(clampf(vh_m * DRIFT_TILT_GAIN, 0.0,
                                                      DRIFT_TILT_MAX)))
                    ux = tl * evx / vh_m
                    uy = tl * evy / vh_m
                    uz = 1.0
                    nrm = math.sqrt(ux * ux + uy * uy + 1.0)
                    ux, uy, uz = ux / nrm, uy / nrm, uz / nrm
                else:
                    ux, uy, uz = 0.0, 0.0, 1.0
            # ---- free-fall fin mode ----
            # "trim": the fin loop flies the whole free fall, holding the body
            # axis on the flight path (where a stable airframe would sit by
            # itself) instead of leaving the attitude to the airframe's own
            # static margin - which the vehicle may not have much of.
            asleep = t_ign_cmd < 0.0 and h_est > h_cmd + FIN_CTRL_LEAD
            # Right after release the velocity is still mostly sideways, and
            # "align with it" would mean lying the vehicle down - so until the
            # descent is established (8 m/s) the target is plain vertical.
            # "vertical" holds vertical all the way.
            if fin_ff > 1.5 and asleep and fin_drift < 0.5:
                evn_ = math.sqrt(evx * evx + evy * evy + evz * evz)
                if fin_ff < 2.5 and evz < -8.0 and evn_ > 1.0:
                    ux, uy, uz = -evx / evn_, -evy / evn_, -evz / evn_
                else:
                    ux, uy, uz = 0.0, 0.0, 1.0
            cmd_uz = uz
            att_err_deg = math.degrees(math.acos(clampf(
                ux * ebx + uy * eby + uz * ebz, -1.0, 1.0)))
            # attitude error as a rotation vector: e = asin|b x u| * unit(b x u).
            # No atan2, no wrap, no gimbal lock - and perpendicular to b by
            # construction, so the loop can never ask for a roll it cannot make.
            cx = eby * uz - ebz * uy
            cy = ebz * ux - ebx * uz
            cz = ebx * uy - eby * ux
            cn = math.sqrt(cx * cx + cy * cy + cz * cz)
            if cn > 1e-9:
                ang = math.asin(clampf(cn, -1.0, 1.0))
                if ebx * ux + eby * uy + ebz * uz < 0.0:
                    ang = math.pi - ang
                sc = ang / cn
                eax, eay, eaz = cx * sc, cy * sc, cz * sc
            else:
                eax = eay = eaz = 0.0
            tilt = math.degrees(math.acos(clampf(ebz, -1.0, 1.0)))
            if tilt > max_tilt and engine_on:
                max_tilt = tilt

            # split the rate into roll and transverse: the gimbal makes no torque
            # about b, so feeding the roll rate into the rate loop asks for the
            # impossible and the inversion answers with a deflection that does
            # something else instead
            w_roll = ewx * ebx + ewy * eby + ewz * ebz
            gtx, gty, gtz = ewx - w_roll * ebx, ewy - w_roll * eby, ewz - w_roll * ebz

            I_t = mass * it_coef
            I_a = mass * ia_coef

            # ---- the swinging motor, as the flight computer models it ----
            # K = J_p + S*L from the measured loaded / empty values, interpolated
            # on the propellant the TABLE says has burned.
            fb_c = 0.0
            if tb > 0.0:
                fb_c = clampf(main_burned(tb, mt, mc, prop_mass, i_total) / prop_mass,
                              0.0, 1.0)
            k_hat = twd_kmodel * ((gj_full + (gj_empty - gj_full) * fb_c)
                                  + (gs_full + (gs_empty - gs_full) * fb_c) * l_gimb)
            # Momentum-consistent feedback. With the motor swinging, the airframe's
            # rate is w = w_H - (K/I)(b x s'), where w_H is driven by the THRUST alone
            # (dH/dt = -L T (b x s)). Feeding w_H back instead of w removes the
            # reaction - and the imaginary zeros it puts in the loop - from what the
            # controller sees. s and s' come from the computer's servo MODEL (see
            # TWD_SERVO_WN), read twd_lag old to line up with the late measurement.
            if twd_comp > 0.5 and engine_on and k_hat > 0.0:
                rd_t = (twd_pos - n_twd) % 16
                hs1 = math.sin(twd_buf[rd_t, 0])
                hs2 = math.sin(twd_buf[rd_t, 1])
                hd1 = twd_buf[rd_t, 2]
                hd2 = twd_buf[rd_t, 3]
                kk = k_hat / I_t
                sx_ = hs1 * c1x + hs2 * c2x
                sy_ = hs1 * c1y + hs2 * c2y
                sz_ = hs1 * c1z + hs2 * c2z
                dx_ = hd1 * c1x + hd2 * c2x
                dy_ = hd1 * c1y + hd2 * c2y
                dz_ = hd1 * c1z + hd2 * c2z
                gtx += kk * (eby * dz_ - ebz * dy_)
                gty += kk * (ebz * dx_ - ebx * dz_)
                gtz += kk * (ebx * dy_ - eby * dx_)
                eax -= kk * (eby * sz_ - ebz * sy_)
                eay -= kk * (ebz * sx_ - ebx * sz_)
                eaz -= kk * (ebx * sy_ - eby * sx_)

            # aero feedforward: tau = L_CP * (b x F_normal). It needs the velocity
            # through the AIR; with no wind knowledge the computer can only use its
            # ground velocity, with a pre-flight wind estimate it subtracts the
            # mean wind at its believed altitude.
            ev2 = evx * evx + evy * evy + evz * evz
            rvx, rvy, rvz = evx, evy, evz
            wbx = wby = 0.0
            if wind_known and w_mean > 0.0:
                wk = w_mean * (max(h_est, 0.3) / 10.0) ** env[E_SHEAR]
                wbx = wk * w_cx
                wby = wk * w_cy
            elif wind_obs and h_obs > 0.0:
                # the observer's estimate, carried below the altitude it was last
                # updated at on the textbook 1/7 power law
                wk = (max(h_est, 0.3) / h_obs) ** WIND_SHEAR
                if wk > 1.0:
                    wk = 1.0
                wbx = wk * wex
                wby = wk * wey
            rvx -= wbx
            rvy -= wby
            v2 = rvx * rvx + rvy * rvy + rvz * rvz
            q = 0.5 * RHO * v2
            tafx = tafy = tafz = 0.0
            if v2 > 0.0025:
                vr = math.sqrt(v2)
                ahx, ahy, ahz = -rvx / vr, -rvy / vr, -rvz / vr
                ca = ahx * ebx + ahy * eby + ahz * ebz
                ffk = q * area * cna * l_cp
                tafx = ffk * (eby * ahz - ebz * ahy)
                tafy = ffk * (ebz * ahx - ebx * ahz)
                tafz = ffk * (ebx * ahy - eby * ahx)

            # ---- thrust-scale estimator ----
            # A strapdown accelerometer along the body axis measures the specific
            # force the vehicle is actually getting. Subtract the aerodynamic part
            # (which the computer models anyway) and what is left is the real thrust;
            # divide by the tabulated thrust and the answer is how strong THIS motor
            # turned out to be. One filtered scalar, a handful of flops, and it feeds
            # the planner a truth it otherwise has to guess.
            if use_t_est > 0.5 and engine_on and tb > 0.05:
                t_tab_e = main_thrust(tb, mt, mf)
                if b_t_ign < 1.0e5:
                    # only the booster's AXIAL share reaches a body-axis accelerometer
                    t_tab_e += (boost_thrust(tb - b_t_ign, bt, bf) * math.cos(b_cant)
                                / max(k_act, 1e-3))
                # The aerodynamic share is the computer's MODEL of it (its own Cd,
                # 1.225 kg/m3, its own velocity estimate, no wind) - not the true
                # force, which nothing on board can measure separately.
                f_aero_m = 0.5 * RHO * area * cd_burn * ev2 * clampf(
                    -(evx * ebx + evy * eby + evz * ebz) / math.sqrt(ev2 + 1e-9),
                    -1.0, 1.0)
                t_meas = a_meas * mass - f_aero_m
                denom = t_tab_e * k_act
                if denom > 15.0 and t_meas > 0.0:
                    raw = clampf(t_meas / denom, 0.6, 1.4)
                    # first-order filter, ~0.25 s: the scatter itself wanders over
                    # 0.7 s, so tracking it is worth doing but chasing noise is not
                    t_scale += (raw - t_scale) * clampf(dt_c / 0.25, 0.0, 1.0)
                    t_scale = clampf(t_scale, 0.7, 1.3)

            # real, post-clamp thrust - the nozzle's actual authority. The computer
            # gets it from the table times its own estimate, never from the truth.
            t_est = main_thrust(tb, mt, mf) * t_scale * k_act if tb >= 0.0 else 0.0
            if t_est < 8.0:
                t_est = 8.0

            # ---- which loop is flying, and how hard ----
            # One attitude loop, but its gains belong to whichever actuator is
            # authoritative: the nozzle once the motor is lit, the fins before that.
            # Each is then scheduled on the authority it actually has - real
            # post-clamp thrust for the nozzle, dynamic pressure for the fins.
            if engine_on:
                wn_a, zeta_a = wn, zeta
                fac = (t_est / T_SCHED_REF) ** sched_tvc if sched_tvc != 0.0 else 1.0
            else:
                wn_a, zeta_a = wn_fin, zeta_fin
                fac = (q / Q_SCHED_REF) ** sched_fin if sched_fin != 0.0 else 1.0
            wn_a = wn_a * clampf(fac, SCHED_LO, SCHED_HI)
            k_rate = 2.0 * zeta_a * wn_a
            k_th = wn_a / (2.0 * zeta_a)
            ocx, ocy, ocz = k_th * eax, k_th * eay, k_th * eaz
            # Integral action, nozzle only. A misaligned nozzle or a CG a millimetre
            # off the axis is a CONSTANT torque, and a proportional loop answers a
            # constant torque with a constant attitude error, tau/(I*wn^2) - about a
            # degree per 0.3 N m here. The integral is kept perpendicular to the
            # body axis (there is no roll channel on the nozzle to integrate into)
            # and clamped, and it starts from zero at every ignition.
            if att_ki > 0.0 and engine_on:
                iex += eax * dt_c
                iey += eay * dt_c
                iez += eaz * dt_c
                dpi = iex * ebx + iey * eby + iez * ebz
                iex -= dpi * ebx
                iey -= dpi * eby
                iez -= dpi * ebz
                inn = math.sqrt(iex * iex + iey * iey + iez * iez)
                if inn > ATT_I_LIM:
                    iex *= ATT_I_LIM / inn
                    iey *= ATT_I_LIM / inn
                    iez *= ATT_I_LIM / inn
                ocx += k_th * att_ki * iex
                ocy += k_th * att_ki * iey
                ocz += k_th * att_ki * iez
            arx = k_rate * (ocx - gtx)
            ary = k_rate * (ocy - gty)
            arz = k_rate * (ocz - gtz)
            trx = I_t * arx - tafx
            try_ = I_t * ary - tafy
            trz = I_t * arz - tafz
            # gyroscopic decoupling: for an axisymmetric body
            #   I_t dw_t/dt = tau_t - (I_t - I_a) w_roll (b x w_t)
            gyk = gyro_ff * (I_t - I_a) * w_roll
            trx += gyk * (eby * gtz - ebz * gty)
            try_ += gyk * (ebz * gtx - ebx * gtz)
            trz += gyk * (ebx * gty - eby * gtx)

            # dynamic inversion. tau = -L*T*(b x s) inverts EXACTLY to
            # s = (b x tau)/(L*T) because s is perpendicular to b. Without it the
            # loop gain would sweep by 100x as the thrust runs down the curve.
            inv = 1.0 / (t_est * l_gimb)
            sqx = (eby * trz - ebz * try_) * inv
            sqy = (ebz * trx - ebx * trz) * inv
            sqz = (ebx * try_ - eby * trx) * inv
            sd1 = clampf(sqx * c1x + sqy * c1y + sqz * c1z, -0.999, 0.999)
            sd2 = clampf(sqx * c2x + sqy * c2y + sqz * c2z, -0.999, 0.999)
            cmd1 = math.degrees(math.asin(sd1)) * srv_ratio
            cmd2 = math.degrees(math.asin(sd2)) * srv_ratio
            cmd1 = clampf(cmd1, -srv_max, srv_max)
            cmd2 = clampf(cmd2, -srv_max, srv_max)
            # ---- pre-filter against the swinging motor ----
            # Second order, bandwidth twd_wf * w_twd(thrust), capped: the command
            # keeps nothing at the frequencies where the reaction of the swinging
            # mass beats the thrust's own torque. Two half steps of semi-implicit
            # Euler: 150 rad/s x 2.5 ms = 0.375, well inside its w dt < 2.
            n_c1 = math.radians(cmd1 / srv_ratio)
            n_c2 = math.radians(cmd2 / srv_ratio)
            if not engine_on:
                pf1 = pf2 = pfd1 = pfd2 = 0.0
            elif twd_wf > 0.0 and k_hat > 0.0:
                w_tw = math.sqrt(t_est * l_gimb / k_hat)
                wf_ = twd_wf * w_tw
                if wf_ > twd_wmax:
                    wf_ = twd_wmax
                hdt = 0.5 * dt_c
                for _k in range(2):
                    pfd1 += hdt * (wf_ * wf_ * (n_c1 - pf1) - 2.0 * TWD_ZETA_F * wf_ * pfd1)
                    pfd2 += hdt * (wf_ * wf_ * (n_c2 - pf2) - 2.0 * TWD_ZETA_F * wf_ * pfd2)
                    pf1 += hdt * pfd1
                    pf2 += hdt * pfd2
                cmd1 = clampf(math.degrees(pf1) * srv_ratio, -srv_max, srv_max)
                cmd2 = clampf(math.degrees(pf2) * srv_ratio, -srv_max, srv_max)
            else:
                pfd1 = (n_c1 - pf1) / dt_c
                pfd2 = (n_c2 - pf2) / dt_c
                pf1, pf2 = n_c1, n_c2
            if srv_quant > 0.0:
                cmd1 = math.floor(cmd1 / srv_quant + 0.5) * srv_quant
                cmd2 = math.floor(cmd2 / srv_quant + 0.5) * srv_quant
            if not engine_on:
                # A gimbal with no thrust behind it makes no torque, so there is
                # nothing to steer with during the free fall - the airframe simply
                # weathercocks. Parking the nozzle keeps the servo from chattering
                # against a demand it cannot meet and starts the burn centred.
                cmd1 = 0.0
                cmd2 = 0.0
            # servo model on what actually goes out (filtered, quantised), two
            # half steps of semi-implicit Euler
            if engine_on and twd_wm > 0.0:
                q1 = math.radians(cmd1 / srv_ratio)
                q2 = math.radians(cmd2 / srv_ratio)
                hdt = 0.5 * dt_c
                for _k in range(2):
                    smd1 += hdt * (twd_wm * twd_wm * (q1 - sm1)
                                   - 2.0 * TWD_ZETA_M * twd_wm * smd1)
                    smd2 += hdt * (twd_wm * twd_wm * (q2 - sm2)
                                   - 2.0 * TWD_ZETA_M * twd_wm * smd2)
                    sm1 += hdt * smd1
                    sm2 += hdt * smd2
            else:
                sm1 = sm2 = smd1 = smd2 = 0.0
            twd_buf[twd_pos, 0] = sm1
            twd_buf[twd_pos, 1] = sm2
            twd_buf[twd_pos, 2] = smd1
            twd_buf[twd_pos, 3] = smd2
            twd_pos = (twd_pos + 1) % 16

            # ---------------- fin allocation ----------------
            # The fins pick up what the gimbal cannot: the whole demand while the
            # motor is unlit, whatever is left when the nozzle is at its stop, and
            # the roll axis, which the gimbal cannot touch at all.
            if n_fin > 0.5:
                # torque the gimbal will actually deliver with the command above
                s1c = math.sin(math.radians(cmd1 / srv_ratio))
                s2c = math.sin(math.radians(cmd2 / srv_ratio))
                gsx = s1c * c1x + s2c * c2x
                gsy = s1c * c1y + s2c * c2y
                gsz = s1c * c1z + s2c * c2z
                tgx = -l_gimb * t_est * (eby * gsz - ebz * gsy)
                tgy = -l_gimb * t_est * (ebz * gsx - ebx * gsz)
                tgz = -l_gimb * t_est * (ebx * gsy - eby * gsx)
                if not engine_on:
                    tgx = tgy = tgz = 0.0
                rfx = trx - tgx
                rfy = try_ - tgy
                rfz = trz - tgz
                # roll: pure rate damping towards zero. There is no roll ATTITUDE
                # to hold - nothing in the mission cares which way round the vehicle
                # is - but arriving spinning is a gate, and a spin costs the two
                # transverse channels their gyroscopic coupling.
                tau_roll = I_a * roll_gain * (0.0 - w_roll)

                v_f = math.sqrt(v2)
                qf = 0.5 * RHO * v2
                k_t = 2.0 * fin_arm * qf * fin_area * fin_cl_alpha * fin_k
                k_r = n_fin * fin_roll_arm * qf * fin_area * fin_cl_alpha * fin_k
                # Fins do nothing at low airspeed, and the inversion knows it: 1/q
                # runs away as the vehicle leaves the release point at walking pace,
                # so every channel saturates on a demand it cannot meet, the four
                # deflections saturate ASYMMETRICALLY, and the set spins the airframe
                # up to hundreds of deg/s before it has any authority to stop it.
                # Below this speed the fins simply hold their airbrake position.
                if v_f < FIN_MIN_AIRSPEED:
                    k_t = 0.0
                    k_r = 0.0
                # During the free fall the fins do NOT fight the weathercock. The
                # airframe is statically stable and trims itself within a few degrees
                # of the airflow, which is where it wants to be at ignition anyway;
                # holding it dead vertical instead costs large deflections, and four
                # fins deflected hard and asymmetrically are a roll torque - measured,
                # it spun the airframe to 340 deg/s before the motor was even lit.
                # Attitude control starts with the ignition command; the airbrake and
                # the roll damper run the whole way down.
                if asleep and fin_drift < 0.5 and fin_ff < 1.5:
                    k_t = 0.0
                if k_t < 1e-6:
                    a_cmd_f = b_cmd_f = 0.0
                else:
                    # the fin set's transverse torque runs OPPOSITE to the gimbal's
                    # for the same force, because the fins are aft of the CG
                    a_cmd_f = -(rfx * c1x + rfy * c1y + rfz * c1z) / k_t
                    b_cmd_f = -(rfx * c2x + rfy * c2y + rfz * c2z) / k_t
                d_roll = 0.0 if k_r < 1e-6 else tau_roll / k_r
                d_roll = clampf(d_roll, -math.radians(FIN_ROLL_MAX),
                                math.radians(FIN_ROLL_MAX))
                a_cmd_f = clampf(math.degrees(a_cmd_f), -fin_max, fin_max)
                b_cmd_f = clampf(math.degrees(b_cmd_f), -fin_max, fin_max)
                d_roll = math.degrees(d_roll)

                # airbrake: alternating +,-,+,- cancels both the lift and the roll
                # torque of the set and leaves pure drag. Deployed while the motor
                # is unlit, which is where the energy has to come out - and stowed
                # at ignition so the travel belongs to the controller.
                if fin_brake_mode > 1.5:
                    fin_brake_now = fin_max
                elif fin_brake_mode > 0.5 and not engine_on:
                    fin_brake_now = fin_max
                else:
                    fin_brake_now = 0.0

                # Control first, brake with what is left - and the brake magnitude
                # is the SAME on all four fins, taken from the tightest one.
                #
                # This is why the splayed brake was rolling the vehicle. The set is
                # roll-neutral only while every fin sits at the same |angle of
                # attack|; with sideslip that needs different DEFLECTIONS on the two
                # fins of a pair (the crossflow adds to one and subtracts from the
                # other), and the correction is in the command. But if the fins are
                # squeezed into whatever travel each one has left, the four end up at
                # different angles - measured, 0.02 N m at 2 deg of sideslip and
                # 0.65 N m at 30 deg. Against a roll inertia of 0.004 kg m^2 that is
                # already hundreds of deg/s. Equalised, the residual is 0.005 N m.
                # axial airspeed, for the crossflow correction
                # (the SAME air-relative velocity the body feedforward uses. This
                # read the raw ground velocity, so a computer that was handed the
                # wind corrected the body's moment and not the fins' - and the two
                # errors, which largely cancel when both are wrong, stopped
                # cancelling: "wind known" flew 4 points WORSE than "wind unknown".)
                va_f = -(rvx * ebx + rvy * eby + rvz * ebz)
                if va_f < 3.0:
                    va_f = 3.0
                room = fin_max
                for _i in range(int(n_fin)):
                    ang_i = 2.0 * math.pi * _i / n_fin
                    rix = math.cos(ang_i) * c1x + math.sin(ang_i) * c2x
                    riy = math.cos(ang_i) * c1y + math.sin(ang_i) * c2y
                    riz = math.cos(ang_i) * c1z + math.sin(ang_i) * c2z
                    nix = eby * riz - ebz * riy
                    niy = ebz * rix - ebx * riz
                    niz = ebx * riy - eby * rix
                    xflow[_i] = math.degrees((rvx * nix + rvy * niy + rvz * niz) / va_f)
                    # "passive": while the attitude loop sleeps the fins are left to
                    # see the crossflow, i.e. to do what fins are for - restore
                    # the airframe to the flight path. Cancelling it there turns
                    # them into weathervanes and leaves only the body's margin.
                    xf_c = xflow[_i]
                    if fin_ff > 0.5 and fin_ff < 1.5 and k_t < 1e-6:
                        xf_c = 0.0
                    ctrl_i = (d_roll + a_cmd_f * math.cos(ang_i)
                              + b_cmd_f * math.sin(ang_i) + xf_c)
                    # Angle-of-attack limiter: no control command may take a fin
                    # past the stall. The travel limit alone does not do it - with
                    # a crossflow, 15 deg of deflection can be 25 deg of angle of
                    # attack, where more command means LESS force and the loop
                    # that asked for it runs away. Clipped here, a saturated fin
                    # at least delivers the most force it has, the right way round.
                    a_i = ctrl_i - xflow[_i]
                    if a_i > fin_amax:
                        ctrl_i = xflow[_i] + fin_amax
                    elif a_i < -fin_amax:
                        ctrl_i = xflow[_i] - fin_amax
                    ctrl_i = clampf(ctrl_i, -fin_max, fin_max)
                    ctrl_arr[_i] = ctrl_i
                    r_i = fin_max - abs(ctrl_i)
                    if r_i < room:
                        room = r_i
                    # ... and the brake may not push any fin's ANGLE OF ATTACK
                    # (deflection minus crossflow) past the stall. Past it the lift
                    # curve slopes backwards, so every roll-damper command turns into
                    # its opposite and the damper spins the airframe up instead of
                    # stopping it: a +/-15 deg brake on a 14 deg stall held the
                    # vehicle at 110-170 deg/s of roll through the ignition.
                    r_i = fin_amax - abs(ctrl_i - xflow[_i])
                    if r_i < room:
                        room = r_i
                if room < 0.0:
                    room = 0.0
                brake = fin_brake_now
                if brake > room:
                    brake = room
                for _i in range(int(n_fin)):
                    alt = 1.0 if _i % 2 == 0 else -1.0
                    defl_cmd[_i] = clampf(ctrl_arr[_i] + brake * alt,
                                          -fin_max, fin_max)

            # ---- on-board wind observer (free fall, fins flying) ----
            # The computer has no air data, so every aerodynamic term above is
            # computed from the GROUND velocity - and at 12 m/s of fall a 3 m/s
            # wind is 15 deg of angle of attack it does not know about. The fins
            # are feathered into the wrong crossflow, the body feedforward cancels
            # the wrong moment, and the leftover is a torque the attitude loop
            # cannot out-vote once the fin command clips: one flight in ninety
            # diverged to 40-50 deg before the motor was even lit.
            #
            # But the vehicle is its own wind vane. That leftover torque is
            #   d_tau = (q/V) * (l_cp*A*CN_a + n/2 * arm*S*CL_a*K) * (b x d_wind)
            # and the gyros see it at once. A Luenberger observer predicts the
            # transverse rate from the torques the computer believes in, and what
            # the prediction cannot explain is turned back into wind.
            if wind_obs and n_fin > 0.5 and not engine_on and not wind_known:
                if v_f >= FIN_MIN_AIRSPEED:
                    if not obs_run:
                        wpx, wpy, wpz = gtx, gty, gtz
                        obs_run = True
                    k_fl = qf * fin_area * fin_cl_alpha * fin_k
                    mtx, mty, mtz = tafx, tafy, tafz
                    for _i in range(int(n_fin)):
                        ang_i = 2.0 * math.pi * _i / n_fin
                        al = act_f[_i] - xflow[_i]
                        al = clampf(al, -fin_stall, fin_stall)
                        lf = fin_arm * k_fl * math.radians(al)
                        mtx -= lf * (math.cos(ang_i) * c1x + math.sin(ang_i) * c2x)
                        mty -= lf * (math.cos(ang_i) * c1y + math.sin(ang_i) * c2y)
                        mtz -= lf * (math.cos(ang_i) * c1z + math.sin(ang_i) * c2z)
                    c_dmp = 0.5 * RHO * v_f * (area * cna * l_cp * l_cp + 0.5 * n_fin
                                               * fin_area * fin_cl_alpha * fin_k
                                               * fin_arm * fin_arm)
                    gk_o = (I_t - I_a) * w_roll
                    mtx -= c_dmp * gtx + gk_o * (eby * gtz - ebz * gty)
                    mty -= c_dmp * gty + gk_o * (ebz * gtx - ebx * gtz)
                    mtz -= c_dmp * gtz + gk_o * (ebx * gty - eby * gtx)
                    zox, zoy, zoz = gtx - wpx, gty - wpy, gtz - wpz
                    wpx += (mtx / I_t + WIND_OBS_L * zox) * dt_c
                    wpy += (mty / I_t + WIND_OBS_L * zoy) * dt_c
                    wpz += (mtz / I_t + WIND_OBS_L * zoz) * dt_c
                    dpo = wpx * ebx + wpy * eby + wpz * ebz
                    wpx -= dpo * ebx
                    wpy -= dpo * eby
                    wpz -= dpo * ebz
                    k_wo = (qf / v_f) * (l_cp * area * cna + 0.5 * n_fin * fin_arm
                                        * fin_area * fin_cl_alpha * fin_k)
                    if k_wo > 1e-3:
                        # (unexplained torque) x b = (q/V) * K * d_wind
                        g_o = WIND_OBS_G * dt_c * I_t * WIND_OBS_L / k_wo
                        wex += g_o * (zoy * ebz - zoz * eby)
                        wey += g_o * (zoz * ebx - zox * ebz)
                        wen = math.sqrt(wex * wex + wey * wey)
                        if wen > WIND_OBS_MAX:
                            wex *= WIND_OBS_MAX / wen
                            wey *= WIND_OBS_MAX / wen
                        h_obs = max(h_est, 0.3)
                else:
                    obs_run = False

            # ---- transport delay: sensor sample -> actuator ----
            # The commands computed from THIS tick's measurements reach the servos
            # n_lag ticks later (estimation, computation, the servo's PWM frame).
            lag_buf[lag_pos, 0] = cmd1
            lag_buf[lag_pos, 1] = cmd2
            for _i in range(4):
                lag_buf[lag_pos, 2 + _i] = defl_cmd[_i]
            rd = (lag_pos - n_lag) % 16
            act1 = lag_buf[rd, 0]
            act2 = lag_buf[rd, 1]
            for _i in range(4):
                act_f[_i] = lag_buf[rd, 2 + _i]
            lag_pos = (lag_pos + 1) % 16

        # ---------------- servo actuators (one per gimbal axis) ----------------
        # Rate-limited with a DECELERATION-AWARE target rate: the servo may only run
        # as fast as it can still stop in the travel that is left,
        # v = sqrt(2*a*|e|). A plain "slew at max speed until you arrive" model
        # overshoots by tens of degrees at 500 deg/s and turns the actuator itself
        # into the dominant instability.
        sr1_old, sr2_old = sr1, sr2
        e_s = act1 - srv1
        d_s = 1.0 if e_s > 0.0 else (-1.0 if e_s < 0.0 else 0.0)
        lk = srv_ratio / TVC_LINK[0]             # this axis' linkage
        v_t = d_s * min(srv_speed * lk, math.sqrt(2.0 * srv_accel * lk * abs(e_s)))
        dv_max = srv_accel * lk * DT_PHYS
        sr1 += clampf(v_t - sr1, -dv_max, dv_max)
        srv1 += sr1 * DT_PHYS
        e_s = act2 - srv2
        d_s = 1.0 if e_s > 0.0 else (-1.0 if e_s < 0.0 else 0.0)
        lk = srv_ratio / TVC_LINK[1]
        v_t = d_s * min(srv_speed * lk, math.sqrt(2.0 * srv_accel * lk * abs(e_s)))
        dv_max = srv_accel * lk * DT_PHYS
        sr2 += clampf(v_t - sr2, -dv_max, dv_max)
        srv2 += sr2 * DT_PHYS
        srv1 = clampf(srv1, -srv_max, srv_max)
        srv2 = clampf(srv2, -srv_max, srv_max)

        # ---------------- fin actuators ----------------
        # A plain rate limit (no acceleration state): the quoted travel time is end
        # stop to end stop, so the rate is 2*max/travel_time.
        if n_fin > 0.5:
            for _i in range(int(n_fin)):
                e_f = act_f[_i] - defl[_i]
                if e_f > fin_rate * DT_PHYS:
                    defl[_i] += fin_rate * DT_PHYS
                elif e_f < -fin_rate * DT_PHYS:
                    defl[_i] -= fin_rate * DT_PHYS
                else:
                    defl[_i] = act_f[_i]

        # ---------------- throttle actuator ----------------
        # Deceleration-aware, exactly like the gimbal servos: the clamp may only run
        # as fast as it can still stop in the travel that is left. The plain "slew
        # until you arrive" law this replaces had no braking at all - at 12.8 /s
        # against 257 /s^2 the clamp needs 0.32 of its travel to stop, so EVERY step
        # the planner commanded overshot by 80-100 % of its own size and rang for
        # ~200 ms, and the thrust rang with it.
        e_k = k_cmd - k_act
        d_k = 1.0 if e_k > 0.0 else (-1.0 if e_k < 0.0 else 0.0)
        kd_des = d_k * min(thr_speed, math.sqrt(2.0 * thr_accel * abs(e_k)),
                           abs(e_k) / DT_PHYS)
        dk = clampf(kd_des - k_rate_act, -thr_accel * DT_PHYS, thr_accel * DT_PHYS)
        k_rate_act += dk
        k_act += k_rate_act * DT_PHYS
        # an end stop takes the momentum out of the mechanism - without this the
        # rate "wound up" against the stop and delayed the next reversal
        if k_act >= k_max:
            k_act = k_max
            if k_rate_act > 0.0:
                k_rate_act = 0.0
        elif k_act <= k_min:
            k_act = k_min
            if k_rate_act < 0.0:
                k_rate_act = 0.0

        # ---------------- forces ----------------
        n1 = math.radians(srv1 / srv_ratio)
        n2 = math.radians(srv2 / srv_ratio)
        c1x, c1y, c1z, c2x, c2y, c2z = gimbal_basis(bx, by, bz, gx, gy, gz)
        s1, s2 = math.sin(n1), math.sin(n2)
        s_perp = math.sqrt(s1 * s1 + s2 * s2)
        if s_perp > 0.999:
            s1 *= 0.999 / s_perp
            s2 *= 0.999 / s_perp
            s_perp = 0.999
        sx = s1 * c1x + s2 * c2x
        sy = s1 * c1y + s2 * c2y
        sz = s1 * c1z + s2 * c2z
        if mis > 0.0:
            # thrust misalignment: a fixed, body-fixed offset of the thrust line
            # from the nozzle's commanded direction (nozzle tolerance plus a CG
            # off the axis) - it adds to the deflection, force and torque alike
            sm = math.sin(mis)
            sx += sm * (math.cos(mis_az) * c1x + math.sin(mis_az) * c2x)
            sy += sm * (math.cos(mis_az) * c1y + math.sin(mis_az) * c2y)
            sz += sm * (math.cos(mis_az) * c1z + math.sin(mis_az) * c2z)
            s_perp = math.sqrt(sx * sx + sy * sy + sz * sz)
            if s_perp > 0.999:
                sx *= 0.999 / s_perp
                sy *= 0.999 / s_perp
                sz *= 0.999 / s_perp
                s_perp = 0.999
        ca_n = math.sqrt(1.0 - s_perp * s_perp)
        # thrust direction: the body axis tilted by the nozzle deflection
        tdx = ca_n * bx + sx
        tdy = ca_n * by + sy
        tdz = ca_n * bz + sz
        tn_ = math.sqrt(tdx * tdx + tdy * tdy + tdz * tdz)
        tdx, tdy, tdz = tdx / tn_, tdy / tn_, tdz / tn_

        thrust_main = t_nom * k_act
        thrust = thrust_main + thr_boost
        if engine_on:
            dv_clamp += (t_nom - t_nom * k_act) / mass * DT_PHYS
            # the vertical component the tilt gives away - "thrust spent on steering"
            dv_tilt += thrust * (1.0 - tdz) / mass * DT_PHYS
            k_sum += k_act
            k_n += 1.0
            s_thr_sum += s_thr
            s_thr_n += 1.0

        # ---- wind: the air moves, and every aerodynamic force sees the vehicle's
        # velocity THROUGH it. Power-law profile (calm at the ground) plus
        # turbulence. The landing gates stay on the GROUND velocity.
        if w_mean > 0.0 or gust_sig > 0.0:
            w_h = w_mean * (max(h, 0.3) / 10.0) ** env[E_SHEAR]
            wind_x = w_h * w_cx + gust_x
            wind_y = w_h * w_cy + gust_y
            wind_z = gust_z
        rvx, rvy, rvz = vx - wind_x, vy - wind_y, vz - wind_z
        v2 = rvx * rvx + rvy * rvy + rvz * rvz
        v_rel = math.sqrt(v2)
        q = 0.5 * rho_f * v2
        f_ax = f_ay = f_az = 0.0
        tax = tay = taz = 0.0
        if v_rel > 0.05:
            ahx, ahy, ahz = -rvx / v_rel, -rvy / v_rel, -rvz / v_rel
            ca = ahx * bx + ahy * by + ahz * bz
            cd_eff = cd
            if plume_ct > 0.0 and thrust_main > 0.0:
                # Retro-propulsion: the jet leaves the LEADING end straight into the
                # oncoming air and pushes the stagnation region off the body, so the
                # forebody drag collapses once the thrust dwarfs the dynamic
                # pressure (C_T = T/(q A) is 5-15 through this burn).
                cd_eff = cd / (1.0 + thrust_main / (q * area + 1e-9) / plume_ct)
            f_axial = q * area * cd_eff * ca
            fnk = q * area * cna
            pot = 1.0
            if xflow_cd > 0.0:
                # with the crossflow model on, the potential term is the proper
                # sin(a)cos(a) of slender-body theory instead of plain sin(a)
                pot = abs(ca)
            f_ax = f_axial * bx + fnk * pot * (ahx - ca * bx)
            f_ay = f_axial * by + fnk * pot * (ahy - ca * by)
            f_az = f_axial * bz + fnk * pot * (ahz - ca * bz)
            # aero damping acts on the TRANSVERSE rate only: an uncanted airframe
            # has almost no roll damping, and applying this coefficient to the spin
            # would quietly brake it and flatter the controller
            c_damp = 0.5 * rho_f * v_rel * area * cna * l_cp * l_cp
            wr_t = wx * bx + wy * by + wz * bz
            tax = l_cp * fnk * pot * (by * ahz - bz * ahy) - c_damp * (wx - wr_t * bx)
            tay = l_cp * fnk * pot * (bz * ahx - bx * ahz) - c_damp * (wy - wr_t * by)
            taz = l_cp * fnk * pot * (bx * ahy - by * ahx) - c_damp * (wz - wr_t * bz)
            if xflow_cd > 0.0:
                # Viscous crossflow (Jorgensen): the body is a cylinder in the
                # crosswind as well, eta*Cdc*(planform)*sin^2(a). Zero at small
                # angles, dominant broadside - which is exactly how the vehicle
                # is released with a sideways speed and no vertical one.
                sa = math.sqrt(max(0.0, 1.0 - ca * ca))
                fvk = q * xflow_cd * planform * sa      # x (ah - ca b), |.| = sa
                fvx = fvk * (ahx - ca * bx)
                fvy = fvk * (ahy - ca * by)
                fvz = fvk * (ahz - ca * bz)
                f_ax += fvx
                f_ay += fvy
                f_az += fvz
                tax += xflow_arm * (by * fvz - bz * fvy)
                tay += xflow_arm * (bz * fvx - bx * fvz)
                taz += xflow_arm * (bx * fvy - by * fvx)

        if n_fin > 0.5:
            ffx, ffy, ffz, ftx, fty, ftz = fin_forces(
                bx, by, bz, c1x, c1y, c1z, c2x, c2y, c2z,
                rvx, rvy, rvz, wx, wy, wz, defl, int(n_fin), fin_area, fin_arm,
                fin_roll_arm, fin_cl_alpha, fin_aspect, fin_cfd, rho_f, fin_k,
                fin_stall)
            f_ax += ffx
            f_ay += ffy
            f_az += ffz
            tax += ftx
            tay += fty
            taz += ftz

        # The booster's own thrust direction: canted b_cant from the body axis
        # towards a body-fixed azimuth, and aimed through the CG so it makes no
        # moment. Its lateral component is a real horizontal input - and it rolls
        # with the airframe, so a spinning vehicle averages it away and a
        # roll-stabilised one does not.
        f_tx = thrust_main * tdx
        f_ty = thrust_main * tdy
        f_tz = thrust_main * tdz
        if thr_boost > 0.0:
            cc_b, ss_b = math.cos(b_cant), math.sin(b_cant)
            mx = math.cos(b_azim) * c1x + math.sin(b_azim) * c2x
            my = math.cos(b_azim) * c1y + math.sin(b_azim) * c2y
            mz = math.cos(b_azim) * c1z + math.sin(b_azim) * c2z
            f_tx += thr_boost * (cc_b * bx - ss_b * mx)
            f_ty += thr_boost * (cc_b * by - ss_b * my)
            f_tz += thr_boost * (cc_b * bz - ss_b * mz)
        # gimbal moment = (-L*b) x F: perpendicular to b, so no roll torque exists
        # the booster is aimed through the CG, so only the main motor's nozzle
        # produces a moment. The arm is L + S/M: deflecting the motor moves the
        # vehicle's centre of mass sideways by S*delta/M.
        fb_p = 0.0
        if tb > 0.0:
            fb_p = clampf(main_burned(tb, mt, mc, prop_mass, i_total) / prop_mass,
                          0.0, 1.0)
        g_s = gs_full + (gs_empty - gs_full) * fb_p
        g_j = gj_full + (gj_empty - gj_full) * fb_p
        l_arm = l_gimb + g_s / mass
        ttx = -l_arm * thrust_main * (by * sz - bz * sy)
        tty = -l_arm * thrust_main * (bz * sx - bx * sz)
        ttz = -l_arm * thrust_main * (bx * sy - by * sx)
        # ---- the swinging motor's reaction: tau = -K (b x s''), K = J_p + S*L ----
        # s'' from the servo's actual motion (deg/s2 at the shaft -> nozzle rad/s2),
        # d2/dt2 sin(n) = cos(n) n'' - sin(n) n'^2.
        k_tw = g_j + g_s * l_gimb
        if k_tw != 0.0:
            nd1 = math.radians(sr1 / srv_ratio)
            nd2 = math.radians(sr2 / srv_ratio)
            ndd1 = math.radians((sr1 - sr1_old) / DT_PHYS / srv_ratio)
            ndd2 = math.radians((sr2 - sr2_old) / DT_PHYS / srv_ratio)
            a1_ = math.cos(n1) * ndd1 - math.sin(n1) * nd1 * nd1
            a2_ = math.cos(n2) * ndd2 - math.sin(n2) * nd2 * nd2
            sax = a1_ * c1x + a2_ * c2x
            say = a1_ * c1y + a2_ * c2y
            saz = a1_ * c1z + a2_ * c2z
            rtx = -k_tw * (by * saz - bz * say)
            rty = -k_tw * (bz * sax - bx * saz)
            rtz = -k_tw * (bx * say - by * sax)
            ttx += rtx
            tty += rty
            ttz += rtz
            if engine_on:
                rtm = math.sqrt(rtx * rtx + rty * rty + rtz * rtz)
                if rtm > tq_twd_max:
                    tq_twd_max = rtm
                # what the nozzle hinge has to hold, per axis: the assembly's own
                # inertia plus its static moment under the axial acceleration
                a_ax_h = a_axial_meas if a_axial_meas > 0.0 else 0.0
                qh1 = abs(g_j * ndd1 + g_s * a_ax_h * math.sin(n1))
                qh2 = abs(g_j * ndd2 + g_s * a_ax_h * math.sin(n2))
                if qh1 > q_hinge_max:
                    q_hinge_max = qh1
                if qh2 > q_hinge_max:
                    q_hinge_max = qh2

        # What a strapdown accelerometer bolted to the body axis would read this
        # step, and the aerodynamic share of it. The estimator above uses these two
        # numbers and nothing else - no knowledge of the dispersion.
        a_axial_meas = ((f_tx + f_ax) * bx + (f_ty + f_ay) * by
                        + (f_tz + f_az) * bz) / mass

        f_ax_aero = f_ax * bx + f_ay * by + f_az * bz

        I_t = mass * it_coef
        I_a = mass * ia_coef
        ax = (f_tx + f_ax) / mass
        ay = (f_ty + f_ay) / mass
        az = (f_tz + f_az) / mass - G

        w_r = wx * bx + wy * by + wz * bz
        wtx, wty, wtz = wx - w_r * bx, wy - w_r * by, wz - w_r * bz
        gyk = (I_t - I_a) * w_r
        tot_x = ttx + tax - gyk * (by * wtz - bz * wty)
        tot_y = tty + tay - gyk * (bz * wtx - bx * wtz)
        tot_z = ttz + taz - gyk * (bx * wty - by * wtx)
        tr_r = tot_x * bx + tot_y * by + tot_z * bz
        alx = (tot_x - tr_r * bx) / I_t + tr_r * bx / I_a
        aly = (tot_y - tr_r * by) / I_t + tr_r * by / I_a
        alz = (tot_z - tr_r * bz) / I_t + tr_r * bz / I_a

        # ---------------- telemetry ----------------
        if n_tel > 0 and step % 20 == 0 and tel_i < n_tel:
            tel[tel_i, 0] = t
            tel[tel_i, 1] = h
            tel[tel_i, 2] = vz
            tel[tel_i, 3] = x
            tel[tel_i, 4] = vx
            tel[tel_i, 5] = math.degrees(math.acos(clampf(bz, -1.0, 1.0)))
            tel[tel_i, 6] = thrust
            tel[tel_i, 7] = k_act
            tel[tel_i, 8] = srv1
            tel[tel_i, 9] = srv2
            tel[tel_i, 10] = math.degrees(math.sqrt(wx * wx + wy * wy + wz * wz))
            tel[tel_i, 11] = thr_boost
            tel[tel_i, 12] = defl[0]
            tel[tel_i, 13] = defl[1]
            tel[tel_i, 14] = math.degrees(wx * bx + wy * by + wz * bz)
            tel[tel_i, 15] = y
            tel[tel_i, 16] = bx      # the thrust axis, for the 3-D viewer
            tel[tel_i, 17] = by
            tel[tel_i, 18] = bz
            tel[tel_i, 19] = h_est
            tel[tel_i, 20] = vy
            tel[tel_i, 21] = att_err_deg
            tel[tel_i, 22] = math.degrees(math.acos(clampf(
                bx * ebx + by * eby + bz * ebz, -1.0, 1.0)))
            tel[tel_i, 23] = math.degrees(math.acos(clampf(cmd_uz, -1.0, 1.0)))
            tel[tel_i, 24] = wind_x
            tel[tel_i, 25] = wind_y
            tel[tel_i, 26] = wbx
            tel[tel_i, 27] = wby
            tel_i += 1

        # ---------------- integrate ----------------
        nh = h + vz * DT_PHYS
        dt_s = DT_PHYS
        touchdown = nh <= 0.0
        if touchdown and vz < -1e-9:
            # sub-step exactly onto the ground plane. `frac` is a TIME, so it is not
            # multiplied by dt again - and it can be arbitrarily small, which is why
            # the loop below exits on the touchdown flag rather than on h <= 0: a
            # zero-length final step advances neither h nor t and hangs forever.
            dt_s = h / (-vz)
            if dt_s > DT_PHYS:
                dt_s = DT_PHYS
        vx += ax * dt_s
        vy += ay * dt_s
        vz += az * dt_s
        x += vx * dt_s
        y += vy * dt_s
        h += vz * dt_s
        wx += alx * dt_s
        wy += aly * dt_s
        wz += alz * dt_s
        # attitude: rotate both body-fixed vectors, then re-orthonormalise
        bx1 = bx + (wy * bz - wz * by) * dt_s
        by1 = by + (wz * bx - wx * bz) * dt_s
        bz1 = bz + (wx * by - wy * bx) * dt_s
        gx1 = gx + (wy * gz - wz * gy) * dt_s
        gy1 = gy + (wz * gx - wx * gz) * dt_s
        gz1 = gz + (wx * gy - wy * gx) * dt_s
        bn = math.sqrt(bx1 * bx1 + by1 * by1 + bz1 * bz1)
        bx, by, bz = bx1 / bn, by1 / bn, bz1 / bn
        d = gx1 * bx + gy1 * by + gz1 * bz
        gx1, gy1, gz1 = gx1 - d * bx, gy1 - d * by, gz1 - d * bz
        gn = math.sqrt(gx1 * gx1 + gy1 * gy1 + gz1 * gz1)
        gx, gy, gz = gx1 / gn, gy1 / gn, gz1 / gn

        t += dt_s
        step += 1
        if touchdown or h <= 0.0:
            if h > 0.0:
                h = 0.0
            break

    # ---------------- touchdown gates ----------------
    vh = math.sqrt(vx * vx + vy * vy)
    tilt = math.degrees(math.acos(clampf(bz, -1.0, 1.0)))
    # The rate gate is read on the TRANSVERSE rate only. Roll about the vehicle's own
    # axis is uncontrollable by design - there is no roll actuator - and it does not
    # tip the vehicle over on landing; gating on the total |w| would just fail a third
    # of the flights for a spin the airframe was handed at separation.
    w_r = wx * bx + wy * by + wz * bz
    wtx, wty, wtz = wx - w_r * bx, wy - w_r * by, wz - w_r * bz
    om = math.degrees(math.sqrt(wtx * wtx + wty * wty + wtz * wtz))
    ok = (abs(vz) < GATE_VZ and vh < GATE_VH and tilt < GATE_TILT
          and om < GATE_OMEGA and h < GATE_H)
    out[0] = 1.0 if ok else 0.0
    out[1] = abs(vz)
    out[2] = vh
    out[3] = tilt
    out[4] = om
    out[5] = h_cmd
    out[6] = h_ign_real
    out[7] = ign_delay
    out[8] = boost_used
    out[9] = b_t_ign if b_t_ign < 1.0e5 else -1.0
    out[10] = 1.0 if (t_burn0 >= 0.0 and t - t_burn0 > mt[-1]) else 0.0
    out[11] = dv_clamp
    out[12] = k_sum / k_n if k_n > 0.0 else 0.0
    out[13] = max_tilt
    out[14] = t
    out[15] = math.degrees(abs(w_r))
    out[16] = dv_tilt
    out[17] = s_thr_sum / s_thr_n if s_thr_n > 0.0 else 0.0   # mean thrust deviation
    out[18] = alt_bias                                       # altitude error drawn
    out[19] = q_hinge_max                                    # N m at the nozzle hinge
    out[20] = tq_twd_max                                     # N m on the airframe
    return out, tel_i


# ======================================================================
# --- CONFIGURATION / MONTE CARLO --------------------------------------
@dataclass
class TvcConfig:
    """Everything the 3-D campaign needs. Defaults are the test plan asked for.

    Every geometric, inertial and actuator number is here rather than in a module
    constant, so the GUI and the command line can change the vehicle rather than
    only the scenario.
    """
    motor: str = landsim.DEFAULT_MOTOR
    motor_curve: tuple = None        # explicit ((t [s], F [N]), ...) thrust curve; when
                                     # set it replaces the tabulated `motor`
    gross_mass: float = landsim.GROSS_MASS
    propellant: float = landsim.PROPELLANT_MASS
    diameter: float = DIAMETER
    cd: float = CD_AXIAL
    thrust_mult: float = 1.0
    # --- airframe ---
    # MMOI is given directly, at the GROSS mass; it is scaled with the current mass
    # during the burn. The defaults are the slender-rod and solid-cylinder values for
    # a 1.40 m x 105 mm airframe: 3.2*1.4^2/12 and 3.2*0.5*0.0525^2.
    mmoi_transverse: float = landsim.GROSS_MASS * L_BODY * L_BODY / 12.0
    mmoi_roll: float = landsim.GROSS_MASS * I_AXIAL_COEF
    l_gimbal: float = L_GIMBAL       # CG -> nozzle pivot [m]
    l_cp: float = L_CP               # CG -> centre of pressure, aft [m]
    cn_alpha: float = C_N_ALPHA      # body normal-force slope [1/rad]
    # --- actuators ---
    servo_max: float = TVC_SERVO_MAX      # deg of servo travel
    servo_ratio: float = TVC_RATIO        # servo deg per nozzle deg
    servo_speed: float = TVC_MAX_SPEED    # deg/s
    servo_accel: float = TVC_MAX_ACCEL    # deg/s^2
    servo_quant: float = SERVO_QUANT      # deg
    # the swinging motor (see GIM_* above). All four 0 = the old, massless nozzle.
    gim_s_full: float = GIM_S_FULL        # kg m, static moment about the pivot, + nozzle side
    gim_s_empty: float = GIM_S_EMPTY
    gim_j_full: float = GIM_J_FULL        # kg m2 about the pivot axis
    gim_j_empty: float = GIM_J_EMPTY
    twd_comp: bool = False                # momentum-consistent feedback
    twd_wf_ratio: float = TWD_WF_RATIO    # pre-filter bandwidth / w_twd (0 = off)
    twd_wf_max: float = TWD_WF_MAX        # rad/s
    twd_k_model: float = TWD_K_MODEL      # the K the computer assumes / the true K
    twd_lag: float = TWD_LAG              # s
    twd_servo_wn: float = TWD_SERVO_WN    # rad/s, the servo model the compensation runs
    throttle_speed: float = THROTTLE_SPEED   # clamp travel per second
    throttle_accel: float = THROTTLE_ACCEL
    k_min: float = K_MIN                  # clamp range
    k_max: float = K_MAX
    n_boosters: int = 0                   # Daidalos flies without a D9
    use_booster_rule: bool = True
    booster_cant: float = D9_CANT
    booster_azimuth: float = D9_AZIMUTH
    # entry grid
    h_lo: float = 140.0
    h_hi: float = 180.0
    h_step: float = 5.0
    vx_max: float = 7.0
    vx_step: float = 1.0
    vz0: float = 0.0
    runs: int = 40
    # dispersions
    ign_delay_max: float = IGN_DELAY_MAX
    delay_pad: float = IGN_DELAY_PLAN
    # altitude knowledge (see LIDAR_ACQ_H above)
    lidar_acq: float = LIDAR_ACQ_H       # m; 0 = the lidar never acquires
    alt_bias_max: float = ALT_BIAS_MAX   # m; 0 = the computer knows the truth
    lidar_blend: float = LIDAR_BLEND     # s; 0 = correct as a step
    alt_pad: float = ALT_PAD             # m the guidance assumes it may be LOWER
                                         # than the altimeter says, until the lidar
                                         # settles it; 0 = trust the altimeter
    # touchdown criterion - see the constants above
    leg_survival: float = LEG_SURVIVAL    # %; 0 = the fixed gates below decide
    gate_vz: float = GATE_VZ
    gate_vh: float = GATE_VH
    gate_tilt: float = GATE_TILT
    gate_omega: float = GATE_OMEGA
    plan_target: float = PLAN_TARGET_VZ   # touchdown speed the planner aims for
    tilt_min: float = TILT_MIN            # guidance tilt cone at the pad [deg]
    tilt_slope: float = TILT_SLOPE        # ... opening with altitude [deg/m]
    tilt_cap: float = TILT_CAP            # ... and its ceiling [deg]
    thrust_estimator: bool = True    # estimate the real thrust from the accelerometer
    thrust_scatter: float = THRUST_SCATTER
    thrust_tau: float = THRUST_TAU
    roll_max: float = ROLL_RATE_MAX
    # fins
    fins: bool = True
    fin_drift_null: bool = False     # aerodynamic drift nulling before ignition.
                                     # Off by default - measured, it buys nothing on
                                     # this airframe; see the README.
    fin_count: int = FIN_COUNT
    fin_root: float = FIN_ROOT
    fin_tip: float = FIN_TIP
    fin_span: float = FIN_SPAN
    fin_arm: float = FIN_ARM
    fin_area: float = 0.0            # m2 of ONE fin; 0 = from root, tip and span
    fin_cl_alpha: float = 0.0        # 1/rad the controller inverts the fins with;
                                     # 0 = from the aero model
    fin_max_deflect: float = FIN_MAX_DEFLECT
    fin_travel_time: float = FIN_TRAVEL_TIME
    fin_brake: str = "auto"          # "auto" (unlit only) | "always" | "off"
    fin_aero: str = "cfd"            # "cfd" (the measured table) | "analytic"
    # controller
    wn: float = WN_DEFAULT                 # bandwidth with the motor lit (TVC)
    zeta: float = ZETA_DEFAULT
    wn_fin: float = WN_FIN_DEFAULT         # bandwidth on the fins alone
    zeta_fin: float = ZETA_FIN_DEFAULT
    roll_gain: float = FIN_ROLL_GAIN
    sched_tvc: float = 0.0                 # bandwidth ~ (thrust / 100 N) ** this
    sched_fin: float = 0.0                 # bandwidth ~ (q / 700 Pa) ** this
    gyro_ff: bool = True
    seed0: int = 20260830
    # environment, sensors and hardware imperfections (see E_* above); 0 = off
    wind_max: float = WIND_MAX            # m/s at 10 m, mean drawn U(0, this)
    gust: float = GUST_SIG                # m/s turbulence, per horizontal axis
    gust_tau: float = GUST_TAU
    wind_shear: float = WIND_SHEAR
    wind_known: bool = False              # computer gets the mean wind pre-flight
    rho_sig: float = RHO_SIG
    misalign: float = MISALIGN_SIG        # deg, 1-sigma
    att_sig: float = ATT_SIG              # deg, 1-sigma attitude-estimate error
    att_tau: float = ATT_TAU
    gyro_bias: float = GYRO_BIAS_SIG      # deg/s, 1-sigma
    gyro_noise: float = GYRO_NOISE        # deg/s per sample
    vel_sig: float = VEL_SIG              # m/s, 1-sigma velocity-estimate error
    vel_tau: float = VEL_TAU
    acc_noise: float = ACC_NOISE          # m/s2 per sample
    ctrl_lag: float = CTRL_LAG            # s
    plume_ct: float = PLUME_CT_REF        # 0 = forebody drag unaffected by the jet
    xflow_cd: float = XFLOW_CD            # 0 = no viscous crossflow term
    xflow_arm: float = XFLOW_ARM
    body_length: float = L_BODY
    fin_interference: float = 0.0         # fin-on-body lift factor; 0 = Barrowman's
                                          # K_T(B) = 1 + R/(s + R) from the geometry
    att_ki: float = ATT_KI
    tilt_plan: bool = False               # planner discounts the thrust for tilt
    guid_n: float = GUID_N                # horizontal navigation gain
    guid_kmax: float = GUID_KMAX          # 1/s cap on that gain (0 = none)
    guid_zev: bool = True                 # steer the zero-effort velocity (booster)
    wind_observer: bool = True            # estimate the wind on board, in free fall
    plan_thrust_tau: float = THRUST_TAU   # s, how long the planner expects today's
                                          # thrust deviation to last (0 = forever)
    plan_margin: float = PLAN_MARGIN      # thrust fraction the planner holds back
    fin_freefall: str = "vertical"        # "asleep" | "passive" | "trim" | "vertical"
    fin_stall: float = FIN_ALPHA_STALL    # deg, fin stall angle (no CFD past 10 deg)

    def perfect(self) -> "TvcConfig":
        """The same vehicle and controller in a perfect world: still air, exact
        density, a flight computer that reads the true state, a nozzle that
        points where it is told. (The aerodynamic MODEL is not an imperfection
        and stays as it is.)"""
        from dataclasses import replace
        return replace(self, wind_max=0.0, gust=0.0, rho_sig=0.0, misalign=0.0,
                       att_sig=0.0, gyro_bias=0.0, gyro_noise=0.0, vel_sig=0.0,
                       acc_noise=0.0, ctrl_lag=0.0)

    def fin_k(self) -> float:
        """Fin-body interference factor actually used (Barrowman when 0)."""
        if self.fin_interference > 0.0:
            return self.fin_interference
        r = 0.5 * self.diameter
        return 1.0 + r / (self.fin_span + r)

    def environment(self) -> np.ndarray:
        """The environment/sensor/imperfection array the compiled plant reads."""
        e = np.zeros(N_ENV)
        e[E_WIND] = self.wind_max
        e[E_GUST] = self.gust
        e[E_GUST_TAU] = max(self.gust_tau, 1e-3)
        e[E_SHEAR] = self.wind_shear
        e[E_RHO_SIG] = self.rho_sig
        e[E_MISALIGN] = self.misalign
        e[E_ATT_SIG] = self.att_sig
        e[E_ATT_TAU] = max(self.att_tau, 1e-3)
        e[E_GYRO_BIAS] = self.gyro_bias
        e[E_GYRO_NOISE] = self.gyro_noise
        e[E_VEL_SIG] = self.vel_sig
        e[E_VEL_TAU] = max(self.vel_tau, 1e-3)
        e[E_ACC_NOISE] = self.acc_noise
        e[E_LAG] = self.ctrl_lag
        e[E_PLUME_CT] = self.plume_ct
        e[E_XFLOW] = self.xflow_cd
        e[E_BODY_LEN] = self.body_length
        e[E_XFLOW_ARM] = self.xflow_arm
        e[E_FIN_K] = self.fin_k()
        e[E_ATT_KI] = self.att_ki
        e[E_TILT_PLAN] = 1.0 if self.tilt_plan else 0.0
        e[E_WIND_KNOWN] = 1.0 if self.wind_known else 0.0
        e[E_GUID_N] = self.guid_n
        e[E_GUID_KMAX] = self.guid_kmax
        e[E_GUID_ZEV] = 1.0 if self.guid_zev else 0.0
        e[E_WIND_OBS] = 1.0 if self.wind_observer else 0.0
        e[E_PLAN_TAU] = self.plan_thrust_tau
        e[E_PLAN_MARGIN] = self.plan_margin
        e[E_FIN_FF] = {"asleep": 0.0, "passive": 1.0, "trim": 2.0,
                       "vertical": 3.0}[self.fin_freefall]
        e[E_FIN_STALL] = self.fin_stall
        return e

    def entry_grid(self):
        h = np.arange(self.h_lo, self.h_hi + 1e-9, self.h_step)
        n = int(round(self.vx_max / self.vx_step))
        vx = np.concatenate((-np.arange(n, 0, -1) * self.vx_step,
                             [0.0], np.arange(1, n + 1) * self.vx_step))
        return h, vx

    def tables(self):
        if self.motor_curve is not None:
            m = Motor.from_curve(self.motor_curve, propellant_mass=self.propellant,
                                 thrust_multiplier=self.thrust_mult,
                                 name=self.motor or "curve")
        else:
            m = Motor(self.motor, propellant_mass=self.propellant,
                      thrust_multiplier=self.thrust_mult)
        b = Booster()
        return m, b

    @property
    def area(self) -> float:
        return math.pi * (self.diameter / 2.0) ** 2

    def vehicle(self) -> np.ndarray:
        """The vehicle/actuator array the compiled kernels read."""
        v = np.zeros(N_VEH)
        v[V_AREA] = self.area
        v[V_IT] = self.mmoi_transverse / self.gross_mass
        v[V_IA] = self.mmoi_roll / self.gross_mass
        v[V_LGIMB] = self.l_gimbal
        v[V_LCP] = self.l_cp
        v[V_CNA] = self.cn_alpha
        v[V_SRV_MAX] = self.servo_max
        v[V_SRV_RATIO] = self.servo_ratio
        v[V_SRV_SPEED] = self.servo_speed
        v[V_SRV_ACCEL] = self.servo_accel
        v[V_SRV_QUANT] = self.servo_quant
        v[V_THR_SPEED] = self.throttle_speed
        v[V_THR_ACCEL] = self.throttle_accel
        v[V_KMIN] = self.k_min
        v[V_KMAX] = self.k_max
        v[V_GS_FULL] = self.gim_s_full
        v[V_GS_EMPTY] = self.gim_s_empty
        v[V_GJ_FULL] = self.gim_j_full
        v[V_GJ_EMPTY] = self.gim_j_empty
        v[V_TWD_COMP] = 1.0 if self.twd_comp else 0.0
        v[V_TWD_WF] = self.twd_wf_ratio
        v[V_TWD_WMAX] = self.twd_wf_max
        v[V_TWD_KMODEL] = self.twd_k_model
        v[V_TWD_LAG] = self.twd_lag
        v[V_TWD_SRV_WN] = self.twd_servo_wn
        return v

    def twd_k(self, burned: float = 0.0) -> float:
        """K = J_p + S*L of the swinging motor [kg m2], `burned` = 0 loaded, 1 empty."""
        s_ = self.gim_s_full + (self.gim_s_empty - self.gim_s_full) * burned
        j_ = self.gim_j_full + (self.gim_j_empty - self.gim_j_full) * burned
        return j_ + s_ * self.l_gimbal

    def gains(self):
        """The seven numbers the tuner searches, in one place."""
        return (self.wn, self.zeta, self.wn_fin, self.zeta_fin, self.roll_gain,
                self.sched_tvc, self.sched_fin)

    def with_gains(self, g) -> "TvcConfig":
        from dataclasses import replace
        return replace(self, wn=g[0], zeta=g[1], wn_fin=g[2], zeta_fin=g[3],
                       roll_gain=g[4], sched_tvc=g[5], sched_fin=g[6])

    def fin_set(self) -> Fins:
        return Fins(count=self.fin_count if self.fins else 0,
                    root=self.fin_root, tip=self.fin_tip, span=self.fin_span,
                    arm=self.fin_arm, max_deflect=self.fin_max_deflect,
                    travel_time=self.fin_travel_time,
                    body_diameter=self.diameter, body_area=self.area,
                    enabled=self.fins, aero=self.fin_aero, stall=self.fin_stall,
                    area=self.fin_area, cl_alpha=self.fin_cl_alpha)

    def fin_args(self):
        """(n, area, arm, roll arm, CL_alpha, AR, max, rate, brake mode, drift, cfd)
        for the compiled plant, plus the free-fall drag coefficient the planner should use."""
        f = self.fin_set()
        n = float(f.count) if f.enabled else 0.0
        mode = {"off": 0.0, "auto": 1.0, "always": 2.0}.get(self.fin_brake, 1.0)
        if not f.enabled:
            mode = 0.0
        cd_free = self.cd + (f.cd_extra(f.brake_max())
                             if (f.enabled and mode > 0.5) else
                             (f.cd_extra(0.0) if f.enabled else 0.0))
        drift = 1.0 if (f.enabled and self.fin_drift_null) else 0.0
        return ((n, f.area, f.arm, f.roll_arm, f.cl_alpha, f.aspect,
                 f.max_deflect, f.rate, mode, drift, 1.0 if f.cfd else 0.0), cd_free)

    @property
    def cd_burn(self) -> float:
        """Drag coefficient the PLANNER should use during the burn.

        The fins are still out there at zero deflection while the motor runs, and
        their parasitic drag (from the CFD table) is ~40 % of the body's. Leaving it
        out of the projection makes the planner pessimistic - measured against the
        plant, which is the direction one wants to be wrong in, but it is free to be
        right instead."""
        f = self.fin_set()
        return self.cd + (f.cd_extra(0.0) if f.enabled else 0.0)


class PlannerInputs(NamedTuple):
    """What the pre-flight ignition planner reads from a configuration.

    ONE place builds these, so `plan_ignition`, the flights and the flight-software
    export (landsim_export.py) cannot drift apart: the band that is exported is
    the band the simulated vehicle plans on."""
    mass0: float            # kg at ignition, boosters included
    mass_extra: float       # kg that is not main-motor propellant
    cd_burn: float          # Cd the projection flies with (fins neutral)
    cd_free: float          # Cd of the free fall before ignition (airbrake if on)
    area: float
    k_min: float
    k_max: float
    ready: float            # 1.0 when a booster is carried and the rule may use it
    b_ign: float            # booster ignition time inside project_rh (1e6 = never)
    delay_pad: float
    plan_target: float
    mt: np.ndarray
    mf: np.ndarray
    mc: np.ndarray
    prop_mass: float
    i_total: float
    bt: np.ndarray
    bf: np.ndarray          # already resolved along the body axis (cant applied)
    bb: np.ndarray
    b_prop: float


def planner_inputs(cfg: TvcConfig) -> PlannerInputs:
    m, b = cfg.tables()
    mt, mf, mc = motor_arrays(m)
    bt, bf, bb = booster_arrays(b)
    mass0 = cfg.gross_mass + cfg.n_boosters * b.total_mass
    ready = 1.0 if (cfg.n_boosters > 0 and cfg.use_booster_rule) else 0.0
    _, cd_free = cfg.fin_args()
    return PlannerInputs(
        mass0=mass0, mass_extra=mass0 - m.propellant_mass, cd_burn=cfg.cd_burn,
        cd_free=cd_free, area=cfg.area, k_min=cfg.k_min, k_max=cfg.k_max,
        ready=ready, b_ign=0.0 if ready > 0.5 else 1.0e6, delay_pad=cfg.delay_pad,
        plan_target=cfg.plan_target, mt=mt, mf=mf, mc=mc,
        prop_mass=m.propellant_mass, i_total=m.total_impulse, bt=bt,
        bf=bf * math.cos(math.radians(cfg.booster_cant)), bb=bb,
        b_prop=b.propellant_mass)


def plan_ignition(cfg: TvcConfig, h0: float, vx0: float) -> float:
    """The commanded ignition altitude for one entry state (seed independent)."""
    p = planner_inputs(cfg)
    h_cmd, _, _ = find_ignition(float(h0), float(vx0), float(cfg.vz0), p.cd_burn,
                                p.cd_free, p.area, p.k_min, p.k_max, p.mass0,
                                p.delay_pad, p.ready, p.mt, p.mf, p.mc,
                                p.prop_mass, p.i_total, p.bt, p.bf, p.bb, p.b_prop,
                                p.plan_target)
    return float(h_cmd)


def touchdown_criterion(args):
    """The TvcConfig fields behind --leg-survival and --gate-*. Typing a fixed gate
    means wanting it, so it switches the leg model off unless that was asked for too."""
    typed = {k: v for k, v in (("gate_vz", args.gate_vz), ("gate_vh", args.gate_vh),
                               ("gate_tilt", args.gate_tilt),
                               ("gate_omega", args.gate_rate)) if v is not None}
    legs = args.leg_survival
    if legs is None:
        legs = 0.0 if typed else LEG_SURVIVAL
    return {"leg_survival": legs, **typed}


def score_flight(cfg: TvcConfig, out):
    """Set the pass/fail flag from THIS configuration's touchdown criterion.

    The compiled kernel reports what the vehicle did; whether that counts as a
    landing is a property of the landing gear, so it is decided out here where it can
    be changed without recompiling anything.
    """
    if cfg.leg_survival > 0.0:
        p = landing_legs.survival(out[1], out[2], out[3], out[4])
        out[0] = 1.0 if p >= cfg.leg_survival / 100.0 else 0.0
        return out
    out[0] = 1.0 if (out[1] < cfg.gate_vz and out[2] < cfg.gate_vh
                     and out[3] < cfg.gate_tilt and out[4] < cfg.gate_omega) else 0.0
    return out


def fly_one(cfg: TvcConfig, seed: int, h0: float, vx0: float, n_tel: int = 0,
            h_cmd: float = -1.0):
    """One flight. Returns (result vector, telemetry array)."""
    m, b = cfg.tables()
    mt, mf, mc = motor_arrays(m)
    bt, bf, bb = booster_arrays(b)
    tel = np.zeros((max(n_tel, 1), N_TEL))
    fa, cd_free = cfg.fin_args()
    out, n = fly(seed, float(h0), float(vx0), float(cfg.vz0),
                 cfg.gross_mass, cfg.cd, cfg.cd_burn, cfg.wn, cfg.zeta,
                 cfg.wn_fin, cfg.zeta_fin, cfg.roll_gain,
                 cfg.sched_tvc, cfg.sched_fin,
                 float(cfg.n_boosters), 1.0 if cfg.use_booster_rule else 0.0,
                 cfg.roll_max, cfg.ign_delay_max, cfg.delay_pad,
                 cfg.thrust_scatter, cfg.thrust_tau,
                 cfg.lidar_acq, cfg.alt_bias_max, cfg.lidar_blend, cfg.alt_pad,
                 1.0 if cfg.gyro_ff else 0.0,
                 1.0 if cfg.thrust_estimator else 0.0, cfg.plan_target,
                 cfg.tilt_min, cfg.tilt_slope, cfg.tilt_cap,
                 fa[0], fa[1], fa[2], fa[3], fa[4], fa[5], fa[6], fa[7], fa[8],
                 fa[9], fa[10], cd_free, math.radians(cfg.booster_cant),
                 math.radians(cfg.booster_azimuth), cfg.vehicle(), cfg.environment(),
                 mt, mf, mc, m.propellant_mass, m.total_impulse,
                 bt, bf, bb, b.propellant_mass, b.total_mass, tel, n_tel,
                 float(h_cmd))
    return score_flight(cfg, out), tel[:n]


def ignition_grid(cfg: TvcConfig):
    """The commanded ignition altitude for every cell. It depends on the vehicle and
    the entry state but NOT on the controller gains, which is what makes the tuner
    affordable: solved once, reused by every candidate."""
    h_grid, vx_grid = cfg.entry_grid()
    return np.array([[plan_ignition(cfg, float(h0), float(vx0)) for vx0 in vx_grid]
                     for h0 in h_grid])


def _campaign_cell(job):
    """One entry state: its ignition altitude and every flight from it.

    A whole cell per task is the right granularity - the ignition search costs more
    than the flights do, so it must not be repeated, and 135 tasks keep every core
    busy without the queue becoming the bottleneck.
    """
    cfg, i, j, h0, vx0, seeds, cell_offset, h_cmd = job
    m, b = cfg.tables()
    mt, mf, mc = motor_arrays(m)
    bt, bf, bb = booster_arrays(b)
    fa, cd_free = cfg.fin_args()
    veh = cfg.vehicle()
    env = cfg.environment()
    tel = np.zeros((1, N_TEL))
    if h_cmd is None:
        h_cmd = plan_ignition(cfg, h0, vx0)
    res = np.zeros((len(seeds), N_OUT))
    for r, sd in enumerate(seeds):
        out, _ = fly(int(sd) + cell_offset, float(h0), float(vx0), float(cfg.vz0),
                     cfg.gross_mass, cfg.cd, cfg.cd_burn, cfg.wn, cfg.zeta,
                     cfg.wn_fin, cfg.zeta_fin, cfg.roll_gain,
                     cfg.sched_tvc, cfg.sched_fin,
                     float(cfg.n_boosters),
                     1.0 if cfg.use_booster_rule else 0.0,
                     cfg.roll_max, cfg.ign_delay_max, cfg.delay_pad,
                     cfg.thrust_scatter, cfg.thrust_tau,
                     cfg.lidar_acq, cfg.alt_bias_max, cfg.lidar_blend, cfg.alt_pad,
                     1.0 if cfg.gyro_ff else 0.0,
                     1.0 if cfg.thrust_estimator else 0.0, cfg.plan_target,
                     cfg.tilt_min, cfg.tilt_slope, cfg.tilt_cap,
                     fa[0], fa[1], fa[2], fa[3], fa[4], fa[5], fa[6], fa[7], fa[8],
                     fa[9], fa[10], cd_free, math.radians(cfg.booster_cant),
                     math.radians(cfg.booster_azimuth), veh, env,
                     mt, mf, mc, m.propellant_mass, m.total_impulse,
                     bt, bf, bb, b.propellant_mass, b.total_mass, tel, 0, h_cmd)
        res[r] = score_flight(cfg, out)
    return i, j, res


def run_campaign(cfg: TvcConfig, on_progress=None, should_stop=None,
                 h_cmd_grid=None, workers=None):
    """Monte Carlo over the entry grid under COMMON RANDOM NUMBERS.

    Every cell flies the same list of seeds (offset per cell, so the cells are
    independent of each other but a given cell and run index gets the same seed in
    every configuration), which is what makes a difference between two
    configurations a real difference rather than sampling noise.

    Cells are independent, so they are spread over worker processes - `workers=None`
    uses one per core, `workers=1` keeps everything in this process.
    """
    import concurrent.futures as cf

    h_grid, vx_grid = cfg.entry_grid()
    seeds = cfg.seed0 + np.arange(cfg.runs)
    res = np.zeros((len(h_grid), len(vx_grid), cfg.runs, N_OUT))
    total = len(h_grid) * len(vx_grid)
    if workers is None:
        workers = max(1, min(os.cpu_count() or 1, 16))

    # Each cell is offset into its own stretch of the seed line. The stride has to
    # be at least `runs`, or the tail of one cell's seeds is the head of another
    # cell's and the two are the SAME flights - silently, and worse the more
    # flights you ask for (at 12000 runs a third of the grid would be duplicates).
    stride = max(7919, cfg.runs)
    jobs = []
    for i, h0 in enumerate(h_grid):
        for j, vx0 in enumerate(vx_grid):
            jobs.append((cfg, i, j, float(h0), float(vx0), seeds,
                         stride * (i * len(vx_grid) + j),
                         None if h_cmd_grid is None else float(h_cmd_grid[i, j])))

    done = 0

    def deliver(result):
        nonlocal done
        i, j, cell = result
        res[i, j] = cell
        done += 1
        if on_progress is not None and (done % 5 == 0 or done == total):
            on_progress(f"  {done:4d}/{total}  h={h_grid[i]:5.1f} m  "
                        f"vx={vx_grid[j]:+.0f} m/s   success {cell[:, 0].mean() * 100:5.1f} %")

    if workers <= 1:
        for job in jobs:
            deliver(_campaign_cell(job))
            if should_stop is not None and should_stop():
                raise landsim.Cancelled()
    else:
        with cf.ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_campaign_cell, job) for job in jobs]
            try:
                for fut in cf.as_completed(futures):
                    deliver(fut.result())
                    if should_stop is not None and should_stop():
                        for f in futures:
                            f.cancel()
                        raise landsim.Cancelled()
            except landsim.Cancelled:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
    return {"h_grid": h_grid, "vx_grid": vx_grid, "seeds": seeds, "out": res,
            "cfg": cfg}


def wilson(k, n, z=1.96):
    """95 % confidence interval on a success rate, in percent.

    A rate measured on a few dozen flights is worth about +/-7 points, which is
    exactly the size of the "trend" a reader will otherwise try to explain.
    """
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, (c - h)) * 100.0, min(1.0, (c + h)) * 100.0


def cfg_gates(camp):
    """(vz, vh, tilt, omega) limits for this campaign, each on its own.

    With the leg model these are the largest values that can pass at all; a flight is
    scored on all four together, so staying inside each of them is not enough.
    Falls back to the defaults for a campaign saved before the gates were configurable."""
    cfg = camp.get("cfg")
    if getattr(cfg, "leg_survival", 0.0) > 0.0:
        return landing_legs.axis_limits(cfg.leg_survival / 100.0)
    return fixed_gates(cfg)


def fixed_gates(cfg):
    return (getattr(cfg, "gate_vz", GATE_VZ), getattr(cfg, "gate_vh", GATE_VH),
            getattr(cfg, "gate_tilt", GATE_TILT),
            getattr(cfg, "gate_omega", GATE_OMEGA))


def summarise(camp):
    """Success rates and the p95 metrics, in the shape the report and the plots want."""
    out = camp["out"]
    flat = out.reshape(-1, N_OUT)
    succ = flat[:, 0]
    g_vz, g_vh, g_tilt, g_om = cfg_gates(camp)
    surv = flat[:, 1] < g_vz             # survived the vertical gate
    n_s = int(surv.sum())
    grid = out[:, :, :, 0].mean(axis=2) * 100.0
    return {
        "success": succ.mean() * 100.0,
        "grid": grid,
        "by_h": out[:, :, :, 0].mean(axis=(1, 2)) * 100.0,
        "by_vx": out[:, :, :, 0].mean(axis=(0, 2)) * 100.0,
        # the chance that nothing breaks, averaged over every flight
        "leg_ok": float(np.mean(landing_legs.survival(
            flat[:, 1], flat[:, 2], flat[:, 3], flat[:, 4])) * 100.0),
        "gate_vz": (flat[:, 1] < g_vz).mean() * 100.0,
        "gate_vh": (flat[:, 2] < g_vh).mean() * 100.0,
        "gate_tilt": (flat[:, 3] < g_tilt).mean() * 100.0,
        "gate_om": (flat[:, 4] < g_om).mean() * 100.0,
        "p95_vz": float(np.percentile(flat[:, 1], 95)),
        "p95_vh": float(np.percentile(flat[:, 2], 95)),
        "p95_tilt": float(np.percentile(flat[:, 3], 95)),
        "p95_om": float(np.percentile(flat[:, 4], 95)),
        # Conditioned on the vehicle having survived the VERTICAL gate. The
        # attitude and horizontal channels converge over the last second or so of
        # the burn - a = -v/t_go is asymptotic - so a flight that arrives at the
        # ground early, at 10 m/s, is scored on a correction that was still in
        # progress. Reading |vh|, tilt and rate over those flights measures the
        # propulsive failure a second time, not the controller.
        "gate_vh_c": float((flat[surv, 2] < g_vh).mean() * 100.0) if n_s else 0.0,
        "gate_tilt_c": float((flat[surv, 3] < g_tilt).mean() * 100.0) if n_s else 0.0,
        "gate_om_c": float((flat[surv, 4] < g_om).mean() * 100.0) if n_s else 0.0,
        "p95_vh_c": float(np.percentile(flat[surv, 2], 95)) if n_s else 0.0,
        "n_surv": int(n_s),
        "boost_rate": flat[:, 8].mean() * 100.0,
        "boost_grid": out[:, :, :, 8].mean(axis=2) * 100.0,
        "mean_h_cmd": float(flat[:, 5].mean()),
        "mean_k": float(flat[:, 12].mean()),
        "dv_tilt": float(flat[:, 16].mean()),
        "dv_clamp": float(flat[:, 11].mean()),
        "burnout_rate": flat[:, 10].mean() * 100.0,
        # the swinging motor (older saved campaigns do not have these columns)
        "p95_hinge": float(np.percentile(flat[:, 19], 95)) if flat.shape[1] > 20 else 0.0,
        "max_hinge": float(flat[:, 19].max()) if flat.shape[1] > 20 else 0.0,
        "p95_twd": float(np.percentile(flat[:, 20], 95)) if flat.shape[1] > 20 else 0.0,
        "flat": flat,
    }


# ======================================================================
# --- GAIN TUNING ------------------------------------------------------
# The controller has seven numbers in it that no physics fixes: two bandwidths, two
# damping ratios, the roll-damper gain and the two schedule exponents. Guessing them
# is how a landing simulation ends up measuring the guess instead of the vehicle, so
# they are FITTED here, on the ground, against a small campaign - and the fit is what
# the main run then flies.
#
# Three things make it honest and affordable:
#   * COMMON RANDOM NUMBERS. Every candidate flies the identical seed list over the
#     identical entry states, so a difference between two gain sets is a difference
#     between the gain sets.
#   * The ignition altitudes are solved ONCE. They depend on the vehicle and the
#     entry state, never on the gains, and they cost more than the flights do.
#   * The score is not raw success. Success on this vehicle is dominated by the
#     propulsive |vz| gate, which the gains barely touch, so a success-only score is
#     nearly flat and the search wanders. The margin penalty below keeps the gradient
#     where the gains actually act - attitude, rate and horizontal speed.
# ======================================================================
GAIN_NAMES = ("wn", "zeta", "wn_fin", "zeta_fin", "roll_gain",
              "sched_tvc", "sched_fin")
GAIN_BOUNDS = np.array([
    (4.0, 16.0),      # wn        - TVC bandwidth [rad/s]
    (0.6, 1.6),       # zeta      - TVC damping
    (2.0, 12.0),      # wn_fin    - fin bandwidth [rad/s]
    (0.6, 1.6),       # zeta_fin  - fin damping
    (0.3, 6.0),       # roll_gain [rad/s]
    (-0.6, 0.6),      # sched_tvc - bandwidth ~ (T/100 N) ** this
    (-0.6, 0.6),      # sched_fin - bandwidth ~ (q/700 Pa) ** this
])


def gain_cost(camp):
    """Lower is better. Miss fraction plus a bounded margin penalty."""
    flat = summarise(camp)["flat"]
    miss = 1.0 - flat[:, 0].mean()
    g_vz, g_vh, g_tilt, g_om = fixed_gates(camp.get("cfg"))
    pen = (np.minimum(flat[:, 1] / g_vz, 3.0) ** 2 * 0.5
           + np.minimum(flat[:, 2] / g_vh, 3.0) ** 2
           + np.minimum(flat[:, 3] / g_tilt, 3.0) ** 2
           + np.minimum(flat[:, 4] / g_om, 3.0) ** 2)
    return float(miss + 0.06 * pen.mean()), float(1.0 - miss)


def _tune_eval(job):
    """One candidate. `camp_workers` MUST be 1 when this runs inside a worker.

    Nesting process pools is what used to make tuning look like it had hung: the
    tuner spread candidates over N processes, and each of those then asked
    run_campaign for another pool of its own. That is N x N processes fighting over
    the cores, and - worse on Windows and macOS, where a new process re-imports
    everything instead of forking - a fresh numba import per candidate. The whole
    run turned into process startup.
    """
    cfg, gains, h_cmd_grid, camp_workers = job
    camp = run_campaign(cfg.with_gains(tuple(gains)), h_cmd_grid=h_cmd_grid,
                        workers=camp_workers)
    return gain_cost(camp)


def tuning_campaign_config(cfg: TvcConfig, runs=12, cells=3) -> TvcConfig:
    """The reduced `cells x cells` campaign the gain tuner flies."""
    from dataclasses import replace
    step_h = max(1.0, (cfg.h_hi - cfg.h_lo) / max(cells - 1, 1))
    return replace(cfg, h_step=step_h,
                   vx_step=max(cfg.vx_max / ((cells - 1) / 2.0 if cells > 1 else 1),
                               0.5),
                   runs=runs)


def tune_gains(cfg: TvcConfig, budget=60, runs=12, cells=3, seed=1,
               on_progress=None, should_stop=None, workers=None):
    """Fit the seven controller gains on a reduced campaign.

    Returns (best gains tuple, report dict). `budget` is the number of candidate gain
    sets flown; each one is a `cells x cells` campaign.

    Two things keep it quick. Candidates are evaluated a GENERATION AT A TIME across
    worker processes - the flights are independent, and the compiled kernel is on
    disk, so a worker starts in about a second and then runs at full speed. And the
    search itself flies a cheap `runs` per candidate, after which the best few are
    RE-FLOWN on three times as many seeds; a gain set that only looked good because
    of eight lucky flights does not survive that, and paying for the extra flights
    only at the end is far cheaper than paying for them all the way through.
    """
    from dataclasses import replace
    import concurrent.futures as cf

    rng = np.random.default_rng(seed)
    small = tuning_campaign_config(cfg, runs, cells)
    h_cmd_grid = ignition_grid(small)
    n_cells = h_cmd_grid.size
    if workers is None:
        workers = max(1, min(os.cpu_count() or 1, 8))

    def report(msg):
        if on_progress is not None:
            on_progress(msg)

    def check_stop():
        if should_stop is not None and should_stop():
            raise landsim.Cancelled()

    lo, hi = GAIN_BOUNDS[:, 0], GAIN_BOUNDS[:, 1]
    pop_size = min(12, max(6, budget // 5))
    # More workers than candidates in a generation just adds startup cost.
    workers = max(1, min(workers, pop_size))
    t_start = time.perf_counter()
    pop = rng.uniform(lo, hi, size=(pop_size, len(lo)))
    pop[0] = np.array(cfg.gains())          # the shipped default is candidate zero

    report(f"tuning {len(GAIN_NAMES)} gains on {n_cells} entry states x {runs} runs "
           f"= {n_cells * runs} flights per candidate, {budget} candidates, "
           f"{workers} worker process(es)")

    pool = None
    if workers > 1:
        try:
            pool = cf.ProcessPoolExecutor(max_workers=workers)
        except (OSError, ValueError, ImportError, RuntimeError) as exc:  # noqa: BLE001
            # Some frozen / restricted environments cannot start processes at all.
            # Tuning single-process is slow, not broken - say so and carry on.
            report(f"  cannot start worker processes ({exc}); tuning in this one")
            workers = 1
    try:
        def evaluate_many(cands, conf=None, label="candidates"):
            """Fly a generation, reporting each candidate as it lands.

            Progress used to appear only once a whole generation was done, so a
            tuner that was merely slow was indistinguishable from one that had
            hung - and Stop could not be honoured until the generation ended
            either. Both are per-candidate now.
            """
            check_stop()
            conf = conf or small
            # One pool, one level: the campaign inside a worker runs single-process.
            jobs = [(conf, c, h_cmd_grid, 1 if pool is not None else workers)
                    for c in cands]
            n = len(jobs)
            out = [None] * n
            if pool is None:
                for k, job in enumerate(jobs):
                    check_stop()
                    out[k] = _tune_eval(job)
                    tick(k + 1, n, label)
                return out
            futures = {pool.submit(_tune_eval, job): k for k, job in enumerate(jobs)}
            done = 0
            for fut in cf.as_completed(futures):
                out[futures[fut]] = fut.result()
                done += 1
                tick(done, n, label)
                check_stop()
            return out

        def tick(done, n, label):
            el = time.perf_counter() - t_start
            report(f"      {label} {done}/{n}   {el:5.1f} s elapsed")

        res = evaluate_many(pop, label="seed")
        cost = np.array([r[0] for r in res])
        succ = np.array([r[1] for r in res])
        used = pop_size
        gen_s = time.perf_counter() - t_start
        report(f"  {used:3d}/{budget}  seeded: best cost {cost.min():.4f}  "
               f"success {succ[int(np.argmin(cost))] * 100:5.1f} %"
               f"   ({gen_s:.0f} s for {pop_size} candidates, so roughly "
               f"{gen_s / max(pop_size, 1) * (budget - used + pop_size * 3):.0f} s "
               f"left including the run-off)")

        while used < budget:
            trials = []
            for i in range(pop_size):
                a, b, c = pop[rng.choice(pop_size, 3, replace=False)]
                f = rng.uniform(0.4, 0.9)
                t = np.clip(a + f * (b - c), lo, hi)
                mask = rng.random(len(lo)) < 0.8
                mask[rng.integers(len(lo))] = True
                trials.append(np.where(mask, t, pop[i]))
            trials = trials[:max(1, budget - used)]
            res = evaluate_many(trials, label=f"gen {used + len(trials)}/{budget}")
            used += len(trials)
            for i, (t_cost, t_succ) in enumerate(res):
                if t_cost < cost[i]:
                    pop[i], cost[i], succ[i] = trials[i], t_cost, t_succ
            b = int(np.argmin(cost))
            report(f"  {used:3d}/{budget}  best cost {cost[b]:.4f}  "
                   f"success {succ[b] * 100:5.1f} %  "
                   + "  ".join(f"{n}={v:.2f}" for n, v in zip(GAIN_NAMES, pop[b])))

        # ---- run-off: re-fly the best few on three times the seeds ----
        n_final = min(5, pop_size)
        finalists = pop[np.argsort(cost)[:n_final]]
        big = replace(small, runs=runs * 3)
        report(f"  run-off: {n_final} finalists re-flown on {runs * 3} runs per state")
        res = evaluate_many(finalists, conf=big, label="run-off")
        f_cost = np.array([r[0] for r in res])
        f_succ = np.array([r[1] for r in res])
        best = int(np.argmin(f_cost))
    finally:
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)

    g = tuple(float(x) for x in finalists[best])
    report("  best: " + "  ".join(f"{n}={v:.3f}" for n, v in zip(GAIN_NAMES, g)))
    report(f"  tuning took {time.perf_counter() - t_start:.0f} s")
    return g, {"cost": float(f_cost[best]), "success": float(f_succ[best]),
               "budget": budget, "runs": runs, "runoff_runs": runs * 3,
               "cells": n_cells, "workers": workers,
               "seconds": round(time.perf_counter() - t_start, 1)}


def save_gains(gains, report, path="tvc_gains.json"):
    import json
    with open(path, "w") as fh:
        json.dump({"gains": dict(zip(GAIN_NAMES, gains)), "report": report}, fh,
                  indent=2)
    return path


def load_gains(path="tvc_gains.json"):
    import json
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        d = json.load(fh)
    return tuple(float(d["gains"][n]) for n in GAIN_NAMES)


# ======================================================================
# --- FIGURES ----------------------------------------------------------
# One visual system across all five: one sequential blue ramp for magnitude,
# two status colours for pass/fail, recessive grid, direct labels, and never two
# y-scales on one pair of axes.
# ======================================================================
INK = "#0b0b0b"
INK2 = "#52514e"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
GOOD, BAD = "#1baf7a", "#e34948"


def _style(ax, title=None, xlabel=None, ylabel=None):
    ax.set_facecolor("#fcfcfb")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#d5d4cf")
    ax.tick_params(colors=INK2, labelsize=8, length=3)
    ax.grid(True, color="#e7e6e1", linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=INK, fontsize=10, loc="left", pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)


FIGURES = ("envelope", "dispersion", "single flight", "ignition", "gates")


def draw_figure(name, fig, camp, single=None):
    """Draw one of the campaign's figures into an existing matplotlib Figure.

    Split out so the GUI can draw the same pictures into an embedded canvas rather
    than looking at PNGs on disk - one implementation, two destinations.
    """
    from matplotlib.colors import LinearSegmentedColormap
    s = summarise(camp)
    cfg = camp["cfg"]
    h_grid, vx_grid = camp["h_grid"], camp["vx_grid"]
    flat = s["flat"]
    g_vz, g_vh, g_tilt, g_om = cfg_gates(camp)
    fig.patch.set_facecolor("#fcfcfb")
    blues = LinearSegmentedColormap.from_list(
        "blues", ["#f2f6fb", "#cddff4", "#8fb9e8", "#4a90d9", "#2a78d6", "#17457c"])

    if name == "envelope":
        ax = fig.add_subplot(111)
        im = ax.imshow(s["grid"], origin="lower", cmap=blues, vmin=0, vmax=100,
                       aspect="auto")
        ax.set_xticks(range(len(vx_grid)))
        ax.set_xticklabels([f"{v:+.0f}" for v in vx_grid])
        ax.set_yticks(range(len(h_grid)))
        ax.set_yticklabels([f"{h:.0f}" for h in h_grid])
        for i in range(len(h_grid)):
            for j in range(len(vx_grid)):
                v = s["grid"][i, j]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color="#ffffff" if v > 55 else INK)
        _style(ax, f"Landing success across the entry envelope  -  {cfg.runs} flights "
                   f"per cell, {s['success']:.1f} % overall",
               "horizontal entry speed vx [m/s]", "release altitude [m]")
        ax.grid(False)
        cb = fig.colorbar(im, ax=ax, pad=0.02)
        cb.set_label("flights that land [%]", color=INK2, fontsize=9)
        cb.ax.tick_params(colors=INK2, labelsize=8)

    elif name == "dispersion":
        axes = fig.subplots(1, 2)
        ok = flat[:, 0] > 0.5
        ax = axes[0]
        ax.scatter(flat[~ok, 2], flat[~ok, 1], s=14, c=BAD, alpha=0.55, linewidths=0,
                   label="failed")
        ax.scatter(flat[ok, 2], flat[ok, 1], s=14, c=GOOD, alpha=0.75, linewidths=0,
                   label="landed")
        ax.axvline(g_vh, color=INK2, lw=1.2, ls="--")
        ax.axhline(g_vz, color=INK2, lw=1.2, ls="--")
        ax.set_yscale("symlog", linthresh=5)
        _style(ax, "Where the vehicle actually arrives",
               "horizontal speed at touchdown [m/s]", "vertical speed [m/s]")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        ax = axes[1]
        ax.scatter(flat[~ok, 3], flat[~ok, 4], s=14, c=BAD, alpha=0.55, linewidths=0)
        ax.scatter(flat[ok, 3], flat[ok, 4], s=14, c=GOOD, alpha=0.75, linewidths=0)
        ax.axvline(g_tilt, color=INK2, lw=1.2, ls="--")
        ax.axhline(g_om, color=INK2, lw=1.2, ls="--")
        _style(ax, "Attitude at touchdown  (dashed = the most that can pass)",
               "tilt from vertical [deg]", "transverse rate [deg/s]")

    elif name == "single flight":
        if single is None:
            mid_h = float(h_grid[len(h_grid) // 2])
            single = fly_one(cfg, int(camp["seeds"][0]), mid_h, float(vx_grid[-1]),
                             n_tel=4000)
        out, tel = single
        axes = fig.subplots(3, 2)
        t = tel[:, 0]
        ax = axes[0][0]
        ax.plot(t, tel[:, 1], color=SERIES[0], lw=2)
        ax.axhline(0, color=INK2, lw=0.8)
        burn = tel[tel[:, 6] > 0.5]
        if len(burn):
            ax.axvspan(burn[0, 0], burn[-1, 0], color="#2a78d6", alpha=0.07)
        _style(ax, "Altitude", "time [s]", "h [m]")
        ax = axes[0][1]
        ax.plot(t, tel[:, 2], color=SERIES[0], lw=2, label="vertical")
        ax.plot(t, tel[:, 4], color=SERIES[1], lw=2, label="horizontal")
        ax.axhline(0, color=INK2, lw=0.8)
        _style(ax, f"Velocity  (touchdown {out[1]:.2f} m/s down, {out[2]:.2f} across)",
               "time [s]", "v [m/s]")
        ax.legend(frameon=False, fontsize=8)
        ax = axes[1][0]
        ax.plot(t, tel[:, 6], color=SERIES[0], lw=2, label="total thrust")
        ax.plot(t, tel[:, 11], color=SERIES[2], lw=1.6, label="D9 booster")
        ax.plot(t, tel[:, 7] * 100.0, color=SERIES[1], lw=1.6, label="clamp [%]")
        _style(ax, "Thrust and clamp", "time [s]", "N   /   clamp %")
        ax.legend(frameon=False, fontsize=8)
        ax = axes[1][1]
        ax.plot(t, tel[:, 5], color=SERIES[0], lw=2, label="tilt [deg]")
        ax.plot(t, tel[:, 8], color=SERIES[1], lw=1.2, label="servo 1 [deg]")
        ax.plot(t, tel[:, 9], color=SERIES[2], lw=1.2, label="servo 2 [deg]")
        _style(ax, "Attitude and both gimbal channels", "time [s]", "deg")
        ax.legend(frameon=False, fontsize=8)
        ax = axes[2][0]
        ax.plot(t, tel[:, 12], color=SERIES[0], lw=1.6, label="fin 1")
        ax.plot(t, tel[:, 13], color=SERIES[1], lw=1.6, label="fin 2")
        lim = cfg.fin_max_deflect
        ax.axhline(lim, color=INK2, lw=0.8, ls="--")
        ax.axhline(-lim, color=INK2, lw=0.8, ls="--")
        _style(ax, "Fin deflection  (opposed = airbrake, differential = steering)",
               "time [s]", "deg")
        ax.legend(frameon=False, fontsize=8)
        ax = axes[2][1]
        ax.plot(t, tel[:, 14], color=SERIES[2], lw=2)
        ax.axhline(0, color=INK2, lw=0.8)
        _style(ax, f"Roll rate  ({out[15]:.1f} deg/s at touchdown)", "time [s]",
               "deg/s")
        fig.suptitle(f"One flight - release {tel[0, 1]:.0f} m, ignition commanded at "
                     f"{out[5]:.1f} m, lit at {out[6]:.1f} m after "
                     f"{out[7] * 1000:.0f} ms, D9 "
                     f"{'used' if out[8] > 0.5 else 'not used'}",
                     color=INK, fontsize=11, x=0.01, ha="left")

    elif name == "ignition":
        axes = fig.subplots(1, 2)
        ax = axes[0]
        out4 = camp["out"]
        for i, h0 in enumerate(h_grid):
            cell = out4[i].reshape(-1, N_OUT)
            okc = cell[:, 0] > 0.5
            ax.scatter(np.full(okc.sum(), h0), cell[okc, 6], s=12, c=GOOD, alpha=0.6,
                       linewidths=0)
            ax.scatter(np.full((~okc).sum(), h0), cell[~okc, 6], s=12, c=BAD,
                       alpha=0.5, linewidths=0)
            ax.scatter([h0], [cell[0, 5]], s=30, c=INK, marker="_")
        ax.plot([], [], marker="_", color=INK, lw=0, label="commanded altitude")
        ax.plot([], [], marker="o", color=GOOD, lw=0, label="lit - landed")
        ax.plot([], [], marker="o", color=BAD, lw=0, label="lit - failed")
        _style(ax, "Where the motor actually lit  (spread = igniter delay)",
               "release altitude [m]", "ignition altitude [m]")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        ax = axes[1]
        xs = np.arange(len(vx_grid))
        ax.bar(xs, s["boost_grid"].mean(axis=0), color=SERIES[2], width=0.6)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{v:+.0f}" for v in vx_grid])
        ax.set_ylim(0, 108)
        _style(ax, "How often the on-board rule lit the D9",
               "horizontal entry speed vx [m/s]", "flights using the booster [%]")

    elif name == "gates":
        axes = fig.subplots(1, 2)
        ax = axes[0]
        names = [f"|v_z| < {g_vz:.3g}", f"|v_h| < {g_vh:.3g}", f"tilt < {g_tilt:.3g}",
                 f"rate < {g_om:.3g}", "ALL"]
        vals = [s["gate_vz"], s["gate_vh"], s["gate_tilt"], s["gate_om"], s["success"]]
        ax.barh(range(len(names)), vals, color=[SERIES[0]] * 4 + [SERIES[1]],
                height=0.6)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names)
        for i, v in enumerate(vals):
            ax.text(v + 1, i, f"{v:.1f} %", va="center", fontsize=8, color=INK2)
        ax.set_xlim(0, 112)
        ax.invert_yaxis()
        _style(ax, "Which gate is actually binding", "flights passing [%]", None)
        ax = axes[1]
        ax.hist(np.clip(flat[:, 1], 0, 25), bins=40, color=SERIES[0])
        ax.axvline(g_vz, color=BAD, lw=1.5, ls="--")
        _style(ax, f"Vertical touchdown speed  (p95 = {s['p95_vz']:.1f} m/s)",
               "|v_z| at touchdown [m/s]", "flights")
    return fig


def make_figures(camp, outdir="figures", single=None, subfolder=True, tag=""):
    """Write the campaign's figures. Returns the list of paths written.

    Each run gets its own timestamped folder under `outdir` so that campaigns do not
    overwrite each other's pictures, and a copy of each figure is refreshed at the
    top of `outdir` as the "latest" set (which is what the README shows).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shutil

    root = outdir
    os.makedirs(root, exist_ok=True)
    if subfolder:
        cfg0 = camp["cfg"]
        name = (f"run_{time.strftime('%Y%m%d_%H%M%S')}_{cfg0.motor}"
                f"_{camp['out'][:, :, :, 0].size}flights"
                + (f"_{tag}" if tag else ""))
        outdir = os.path.join(root, name)
        os.makedirs(outdir, exist_ok=True)

    sizes = {"envelope": (1.1 * len(camp["vx_grid"]) + 3.2,
                          0.52 * len(camp["h_grid"]) + 2.6),
             "dispersion": (11, 4.2), "single flight": (11.5, 10.0),
             "ignition": (11, 4.2), "gates": (11, 4.0)}
    files = {"envelope": "fig1_success_envelope.png",
             "dispersion": "fig2_touchdown_dispersion.png",
             "single flight": "fig3_single_flight.png",
             "ignition": "fig4_ignition_and_booster.png",
             "gates": "fig5_gates.png"}
    paths = []
    for key in FIGURES:
        fig = plt.figure(figsize=sizes[key], dpi=140)
        draw_figure(key, fig, camp, single=single)
        fig.tight_layout(rect=(0, 0, 1, 0.96) if key == "single flight" else None)
        p = os.path.join(outdir, files[key])
        fig.savefig(p, facecolor=fig.get_facecolor())
        plt.close(fig)
        paths.append(p)

    if subfolder:
        for p in paths:
            try:
                shutil.copyfile(p, os.path.join(root, os.path.basename(p)))
            except OSError:
                pass
    return paths


# ======================================================================
# --- REPORT / CLI -----------------------------------------------------
def save_campaign(camp, path):
    """Store the raw per-flight results so the figures can be redrawn without
    re-flying 5400 trajectories."""
    cfg = camp["cfg"]
    np.savez_compressed(path, out=camp["out"], h_grid=camp["h_grid"],
                        vx_grid=camp["vx_grid"], seeds=camp["seeds"],
                        cfg=np.array([repr(cfg)], dtype=object))
    return path


def load_campaign(path, cfg: "TvcConfig" = None):
    d = np.load(path, allow_pickle=True)
    if cfg is None:
        cfg = eval(str(d["cfg"][0]),                      # noqa: S307 - our own repr
                   {"TvcConfig": TvcConfig, "Motor": Motor, "Booster": Booster,
                    "Fins": Fins})
        if "leg_survival=" not in str(d["cfg"][0]):       # flown under the fixed gates
            cfg.leg_survival = 0.0
    return {"out": d["out"], "h_grid": d["h_grid"], "vx_grid": d["vx_grid"],
            "seeds": d["seeds"], "cfg": cfg}


def print_report(camp):
    s = summarise(camp)
    cfg = camp["cfg"]
    m, b = cfg.tables()
    print("=" * 78)
    print("LandSim Light - 3-D / TVC Monte Carlo")
    print("=" * 78)
    print(f"  motor             : {m.name}, {m.peak_thrust:.1f} N peak, "
          f"{m.burn_time:.2f} s, {m.total_impulse:.1f} Ns")
    print(f"  boosters carried  : {cfg.n_boosters} x {b.name} "
          f"({b.total_impulse:.1f} Ns each), lit by the on-board rule")
    if cfg.n_boosters:
        print(f"  booster mounting  : canted {cfg.booster_cant:.0f} deg through the "
              f"CG at azimuth {cfg.booster_azimuth:.0f} deg -> "
              f"{math.cos(math.radians(cfg.booster_cant)) * 100:.1f} % of its thrust "
              f"axial, {math.sin(math.radians(cfg.booster_cant)) * 100:.1f} % sideways")
    print(f"  mass / Cd         : {cfg.gross_mass:.3f} kg + boosters / {cfg.cd}")
    print(f"  diameter / area   : {cfg.diameter * 1000:.0f} mm / "
          f"{cfg.area * 1e4:.1f} cm2")
    print(f"  MMOI at gross     : {cfg.mmoi_transverse:.4f} kg m2 transverse, "
          f"{cfg.mmoi_roll:.5f} roll  (scaled with mass through the burn)")
    print(f"  arms              : gimbal {cfg.l_gimbal:.2f} m, body lift {cfg.l_cp:+.2f} m "
          f"(+ aft), body CN_alpha {cfg.cn_alpha:.2f}, viscous crossflow "
          f"{cfg.xflow_cd:.2f}, fin interference {cfg.fin_k():.2f}")
    print(f"  TVC servo         : +/-{cfg.servo_max:.1f} deg at {cfg.servo_ratio:.1f}:1"
          f" ({cfg.servo_max / cfg.servo_ratio:.1f} deg of nozzle), "
          f"{cfg.servo_speed:.0f} deg/s, {cfg.servo_accel:.0f} deg/s2, "
          f"step {cfg.servo_quant:.2f} deg")
    k0, k1 = cfg.twd_k(0.0), cfg.twd_k(1.0)
    if k0 > 0.0 or k1 > 0.0:
        print(f"  swinging motor    : S {cfg.gim_s_full * 1000:.1f}/{cfg.gim_s_empty * 1000:.1f}"
              f" g m, J_p {cfg.gim_j_full * 1e4:.1f}/{cfg.gim_j_empty * 1e4:.1f} kg cm2"
              f" (loaded/empty) -> K = J_p + S L {k0 * 1e4:.1f}/{k1 * 1e4:.1f} kg cm2")
        print(f"  w_twd             : {math.sqrt(12.0 * cfg.l_gimbal / max(k0, 1e-9)):.0f}"
              f" rad/s at 12 N, {math.sqrt(120.0 * cfg.l_gimbal / max(k0, 1e-9)):.0f}"
              f" rad/s at 120 N (loaded)")
        print(f"  TWD mitigation    : momentum feedback "
              f"{'ON' if cfg.twd_comp else 'off'} (K x {cfg.twd_k_model:.2f}, servo model "
              f"{cfg.twd_servo_wn:.0f} rad/s, {cfg.twd_lag * 1000:.0f} ms), pre-filter "
              + (f"{cfg.twd_wf_ratio:.2f} x w_twd, max {cfg.twd_wf_max:.0f} rad/s"
                 if cfg.twd_wf_ratio > 0.0 else "off"))
    else:
        print("  swinging motor    : massless nozzle (no reaction modelled)")
    print(f"  clamp             : {cfg.k_min:.2f}-{cfg.k_max:.2f} at "
          f"{cfg.throttle_speed:.1f} /s")
    f = cfg.fin_set()
    if f.enabled:
        print(f"  fins              : {f.describe()}")
        print(f"  airbrake mode     : {cfg.fin_brake}  "
              f"(free-fall Cd {cfg.fin_args()[1]:.3f} against {cfg.cd:.3f} bare)")
    else:
        print("  fins              : none")
    print(f"  entry grid        : {cfg.h_lo:.0f}-{cfg.h_hi:.0f} m step "
          f"{cfg.h_step:.0f}, vx 0 +/-{cfg.vx_max:.0f} m/s step {cfg.vx_step:.0f}")
    print(f"  gains             : wn {cfg.wn:.2f} / zeta {cfg.zeta:.2f} (TVC, "
          f"schedule {cfg.sched_tvc:+.2f}), wn {cfg.wn_fin:.2f} / zeta "
          f"{cfg.zeta_fin:.2f} (fins, schedule {cfg.sched_fin:+.2f}), "
          f"roll {cfg.roll_gain:.2f}")
    print(f"  dispersions       : igniter U(0, {cfg.ign_delay_max * 1000:.0f}) ms "
          f"(guidance pads {cfg.delay_pad * 1000:.0f} ms), "
          f"thrust +/-{cfg.thrust_scatter * 100:.0f} % over {cfg.thrust_tau * 1000:.0f} ms, "
          f"roll U(0, {cfg.roll_max:.0f}) deg/s, roll phase U(0, 360) deg")
    if cfg.alt_bias_max > 0.0:
        print(f"  altitude knowledge: bias U(+/-{cfg.alt_bias_max:.2f}) m until the "
              f"lidar acquires at {cfg.lidar_acq:.1f} m"
              + (f", then eased out over {cfg.lidar_blend:.2f} s"
                 if cfg.lidar_blend > 0.0 else ", then corrected as a step")
              if cfg.lidar_acq > 0.0 else ", never corrected")
    else:
        print("  altitude knowledge: exact")
    print(f"  wind              : mean U(0, {cfg.wind_max:.1f}) m/s at 10 m, "
          f"profile exp {cfg.wind_shear:.2f}, turbulence {cfg.gust:.2f} m/s over "
          f"{cfg.gust_tau:.1f} s{', mean known pre-flight' if cfg.wind_known else ''}"
          f"; air density +/-{cfg.rho_sig * 100:.0f} % (1 sigma)")
    print(f"  sensors           : attitude {cfg.att_sig:.2f} deg ({cfg.att_tau:.0f} s), "
          f"gyro bias {cfg.gyro_bias:.2f} + noise {cfg.gyro_noise:.2f} deg/s, "
          f"velocity {cfg.vel_sig:.2f} m/s ({cfg.vel_tau:.1f} s), accel "
          f"{cfg.acc_noise:.2f} m/s2, lag {cfg.ctrl_lag * 1000:.0f} ms")
    print(f"  hardware          : thrust misalignment {cfg.misalign:.2f} deg (1 sigma)"
          + (f", plume drag loss C_T ref {cfg.plume_ct:.1f}" if cfg.plume_ct > 0 else ""))
    print(f"  controller extras : attitude integral {cfg.att_ki:.1f} /s, planner "
          f"margin {cfg.plan_margin * 100:.0f} %, fins in free fall: {cfg.fin_freefall}")
    print(f"                      wind observer "
          f"{'on' if getattr(cfg, 'wind_observer', False) else 'off'}, booster side "
          f"force by {'zero-effort velocity' if getattr(cfg, 'guid_zev', False) else 'instant tilt'}"
          f", thrust forecast {getattr(cfg, 'plan_thrust_tau', 0.0):.2f} s")
    print(f"  flights           : {camp['out'].shape[0] * camp['out'].shape[1]} cells"
          f" x {cfg.runs} = {camp['out'][:, :, :, 0].size}")
    print()
    n_all = camp["out"][:, :, :, 0].size
    lo, hi = wilson(s["success"] / 100.0 * n_all, n_all)
    legs = cfg.leg_survival > 0.0
    crit = f"legs hold >= {cfg.leg_survival:g} %" if legs else "all five gates"
    print(f"  SUCCESS {'(' + crit + ')':<19}: {s['success']:5.1f} %"
          f"   [95 % interval {lo:.1f} - {hi:.1f} on {n_all} flights]")
    g_vz, g_vh, g_tilt, g_om = cfg_gates(camp)
    if legs:
        print(f"    a landing = nothing breaks in >= {cfg.leg_survival:g} % of simulated"
              f" touchdowns like it\n    chance that nothing breaks, mean of all flights:"
              f" {s['leg_ok']:.1f} %\n    the most each axis can be at all (together they"
              f" are tighter):")
    print(f"    |v_z| < {g_vz:.3g} m/s              : {s['gate_vz']:5.1f} %"
          f"   p95 {s['p95_vz']:6.2f} m/s")
    print(f"    |v_h| < {g_vh:.3g} m/s           : {s['gate_vh']:5.1f} %"
          f"   p95 {s['p95_vh']:6.2f} m/s")
    print(f"    tilt  < {g_tilt:.3g} deg             : {s['gate_tilt']:5.1f} %"
          f"   p95 {s['p95_tilt']:6.2f} deg")
    print(f"    rate  < {g_om:.3g} deg/s           : {s['gate_om']:5.1f} %"
          f"   p95 {s['p95_om']:6.2f} deg/s")
    print()
    print(f"  ... and over the {s['n_surv']} flights that survived the VERTICAL gate,"
          f" i.e. where\n      the horizontal and attitude corrections actually ran"
          f" to touchdown:")
    print(f"    |v_h| < {g_vh:.3g} m/s           : {s['gate_vh_c']:5.1f} %"
          f"   p95 {s['p95_vh_c']:6.2f} m/s")
    print(f"    tilt  < {g_tilt:.3g} deg             : {s['gate_tilt_c']:5.1f} %")
    print(f"    rate  < {g_om:.3g} deg/s           : {s['gate_om_c']:5.1f} %")
    print()
    print(f"  D9 lit in                  : {s['boost_rate']:5.1f} % of flights")
    print(f"  burnout before touchdown   : {s['burnout_rate']:5.1f} %")
    print(f"  mean commanded ignition    : {s['mean_h_cmd']:5.1f} m, "
          f"mean clamp {s['mean_k']:.2f}")
    print(f"  dV spent on steering       : {s['dv_tilt']:5.2f} m/s "
          f"(clamp waste {s['dv_clamp']:5.1f} m/s)")
    if s["max_hinge"] > 0.0:
        print(f"  nozzle hinge torque        : p95 {s['p95_hinge'] * 100:5.1f} N cm, "
              f"max {s['max_hinge'] * 100:5.1f} N cm  (servo sees / "
              f"{cfg.servo_ratio:.1f} through the linkage)")
        print(f"  reaction on the airframe   : p95 of the peak {s['p95_twd'] * 100:5.1f} N cm")
    print()
    n_h = camp["out"].shape[1] * camp["out"].shape[2]
    n_v = camp["out"].shape[0] * camp["out"].shape[2]
    print(f"  success [%] by release altitude   (95 % interval, {n_h} flights each)")
    print("     - a wiggle inside these brackets is sampling, not physics:")
    for h, v in zip(camp["h_grid"], s["by_h"]):
        lo, hi = wilson(v / 100.0 * n_h, n_h)
        print(f"    {h:6.1f} m : {v:5.1f}   [{lo:5.1f} - {hi:5.1f}]")
    print(f"  success [%] by horizontal entry speed   ({n_v} flights each)")
    for vx, v in zip(camp["vx_grid"], s["by_vx"]):
        lo, hi = wilson(v / 100.0 * n_v, n_v)
        print(f"    {vx:+5.1f} m/s : {v:5.1f}   [{lo:5.1f} - {hi:5.1f}]")


def verify():
    """Cheap invariants of the 3-D model - the things that are easy to get wrong
    and impossible to see in an aggregate success rate."""
    rng = np.random.default_rng(7)
    worst_basis = 0.0
    worst_inv = 0.0
    for _ in range(2000):
        b = rng.normal(size=3)
        b /= np.linalg.norm(b)
        g = rng.normal(size=3)
        u1 = np.array(gimbal_basis(b[0], b[1], b[2], g[0], g[1], g[2])[:3])
        u2 = np.array(gimbal_basis(b[0], b[1], b[2], g[0], g[1], g[2])[3:])
        worst_basis = max(worst_basis, abs(u1 @ b), abs(u2 @ b), abs(u1 @ u2),
                          abs(np.linalg.norm(u1) - 1.0),
                          abs(np.linalg.norm(u2) - 1.0))
        # dynamic inversion round trip: tau -> s -> tau
        tau = rng.normal(size=3)
        tau_perp = tau - (tau @ b) * b
        T_, L_ = 87.3, L_GIMBAL
        sv = np.cross(b, tau_perp) / (T_ * L_)
        back = -L_ * T_ * np.cross(b, sv)
        worst_inv = max(worst_inv, float(np.max(np.abs(back - tau_perp))))
    # roll rate is untouched by any modelled torque
    cfg = TvcConfig(roll_max=90.0, fins=False)
    worst_roll = 0.0
    for sd in range(11, 19):
        out, tel = fly_one(cfg, sd, 150.0, 7.0, n_tel=4000)
        worst_roll = max(worst_roll, abs(tel[0, 10] - out[15]))
    # with fins the roll IS controllable, and that is the point of them
    cfg_f = TvcConfig(roll_max=90.0)
    rolls_in, rolls_out = [], []
    for sd in range(11, 19):
        out, tel = fly_one(cfg_f, sd, 150.0, 7.0, n_tel=4000)
        rolls_in.append(tel[0, 10])
        rolls_out.append(out[15])
    f = cfg_f.fin_set()
    print("verification")
    print(f"  gimbal basis orthonormal to        : {worst_basis:.2e}")
    print(f"  dynamic inversion round trip       : {worst_inv:.2e}")
    print(f"  roll drift, fins OFF, 8 flights    : {worst_roll:.2e} deg/s "
          f"(the gimbal moment is perpendicular to the body axis by construction, "
          f"so without fins the inherited spin must survive untouched)")
    print(f"  roll, fins ON  : entry {np.mean(rolls_in):5.1f} deg/s "
          f"-> touchdown {np.mean(rolls_out):4.1f} deg/s (mean of 8)")
    print(f"  fin airbrake   : free-fall Cd {cfg_f.fin_args()[1]:.3f} against "
          f"{cfg_f.cd:.3f} bare, i.e. "
          f"{cfg_f.fin_args()[1] / cfg_f.cd:.2f}x the drag")

    ok = (worst_basis < 1e-9 and worst_inv < 1e-9 and worst_roll < 0.5
          and np.mean(rolls_out) < 5.0)

    # ---- the guidance law must tilt the thrust AGAINST the drift ----
    # A sign error here still lands the vehicle (the vertical channel is unaffected)
    # and only shows up as drift that never dies, so it is worth an explicit check.
    cfgv = TvcConfig()
    ux, uy, uz, _tg = guidance_dir(40.0, 6.0, 0.0, -40.0, cfgv.gross_mass, cfgv.cd,
                                   0.0, 0.0, cfgv.area)
    sign_ok = ux < 0.0 and uz > 0.9
    print(f"  guidance with +6 m/s of drift      : thrust direction "
          f"({ux:+.3f}, {uy:+.3f}, {uz:+.3f}) - horizontal component must be "
          f"NEGATIVE: {'ok' if sign_ok else 'WRONG SIGN'}")

    # ---- the fins alone must regulate attitude with the motor unlit ----
    # Everything in the burn is dominated by the nozzle, so a broken fin sign would
    # hide there. In the free fall the fins are the only actuator there is.
    cfgf = TvcConfig(roll_max=60.0, ign_delay_max=0.0, fins=True)
    _o, telf = fly_one(cfgf, 5, 150.0, 7.0, n_tel=4000)
    early = telf[(telf[:, 0] > 1.0) & (telf[:, 0] < 2.5)]
    late = telf[(telf[:, 6] < 0.5) & (telf[:, 0] > 3.5)]
    fin_ok = len(late) > 0 and np.abs(late[:, 5]).mean() < np.abs(early[:, 5]).mean()
    print(f"  fins alone, motor unlit            : tilt {np.abs(early[:, 5]).mean():.1f}"
          f" deg early -> {np.abs(late[:, 5]).mean() if len(late) else float('nan'):.1f}"
          f" deg at ignition: {'ok' if fin_ok else 'NOT CONVERGING'}")

    # ---- the lidar step must be a step, and only the computer may see it ----
    # The believed altitude has to carry the bias all the way down to the
    # acquisition height and then be exactly right, with the TRUE altitude never
    # disturbed. Getting this backwards would quietly hand the guidance the truth.
    cfgl = TvcConfig(alt_bias_max=1.0, lidar_acq=7.0, thrust_scatter=0.0,
                     ign_delay_max=0.0, roll_max=0.0)
    worst_hi, worst_lo, seen = 0.0, 0.0, 0
    for sd in range(6):
        ol, tl = fly_one(cfgl, sd, 160.0, 0.0)
        bias = ol[18]
        if abs(bias) < 0.05:
            continue
        seen += 1
        above = tl[(tl[:, 1] > 7.2) & (tl[:, 0] > 0.5)]
        below = tl[(tl[:, 1] < 6.8) & (tl[:, 1] > 0.3)]
        if len(above):
            worst_hi = max(worst_hi, np.abs(above[:, 19] - above[:, 1] - bias).max())
        if len(below):
            worst_lo = max(worst_lo, np.abs(below[:, 19] - below[:, 1]).max())
    step_ok = seen > 0 and worst_hi < 1e-9 and worst_lo < 1e-9
    print(f"  lidar step, {seen} flights           : believed-minus-true is the bias "
          f"to {worst_hi:.1e} m above 7 m and zero to {worst_lo:.1e} m below: "
          f"{'ok' if step_ok else 'WRONG'}")

    # ---- the plant's fin must BE the CFD fin ----
    # One fin in axial flow at each table speed, DEFLECTED by the table angle. An
    # all-moving fin turns itself, not the flow, so in body axes its force is the
    # wind-axis pair: lift sideways, drag straight back - the solver's own D column
    # (independent of the conversion above) and L = Fx cos a + Fz sin a. This
    # closes the loop through the interpolation and the force directions in
    # fin_forces - any sign or axis slip shows up here.
    worst_cfd = 0.0
    dfl = np.zeros(4)
    for r, vv in enumerate(FIN_CFD_V):
        for c, aa in enumerate(FIN_CFD_AOA):
            dfl[0] = aa
            ar_ = math.radians(aa)
            fx_, fy_, fz_, _a, _b, _c = fin_forces(
                0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, -vv, 0.0, 0.0, 0.0, dfl, 1, FIN_CFD_AREA, FIN_ARM,
                0.08, FIN_CFD_CL_ALPHA, 1.5, 1.0)
            # n = b x r = (0,0,1) x (1,0,0) = (0,1,0); the flow is along -z
            ref_l = 0.0 if c == 0 else (FIN_CFD_FX[r, c] * math.cos(ar_)
                                        + FIN_CFD_FZ[r, c] * math.sin(ar_))
            scale = FIN_CFD_FX[r, -1]
            worst_cfd = max(worst_cfd, abs(fy_ - ref_l) / scale,
                            abs(fz_ - FIN_CFD_D[r, c]) / scale, abs(fx_) / scale)
    cfd_ok = worst_cfd < 0.01
    print(f"  fin vs CFD table, 8 cases          : worst force error "
          f"{worst_cfd * 100:.2f} % of full scale: {'ok' if cfd_ok else 'WRONG'}")

    # ---- the environment stream must not disturb the dispersion stream ----
    # Every imperfection draws from its own generator, so switching them on must
    # leave the igniter delay and the altitude bias of every flight untouched -
    # otherwise an A/B between two environments is not a paired comparison.
    cfg_p = TvcConfig().perfect()
    cfg_e = replace(TvcConfig(), wind_max=4.0, gust=0.5, misalign=0.5)
    same = True
    for sd in range(5):
        o1, _t1 = fly_one(cfg_p, sd, 150.0, 2.0)
        o2, _t2 = fly_one(cfg_e, sd, 150.0, 2.0)
        same = same and o1[7] == o2[7] and o1[18] == o2[18]
    print(f"  dispersion draws with/without env  : "
          f"{'identical' if same else 'DIFFER'}")

    # ---- wind: a power-law profile, and the free fall drifts WITH it ----
    cfg_w = replace(TvcConfig().perfect(), wind_max=4.0, gust=0.0)
    worst_prof, downwind = 0.0, 0
    for sd in range(4):
        ow, tw = fly_one(cfg_w, sd, 160.0, 0.0, n_tel=4000)
        tw = tw[(tw[:, 0] > 0.0) & (tw[:, 1] > 1.0)]
        wm = np.hypot(tw[:, 24], tw[:, 25])
        ref = wm / (tw[:, 1] / 10.0) ** cfg_w.wind_shear
        if ref.mean() > 0.1:
            worst_prof = max(worst_prof, float(np.ptp(ref) / ref.mean()))
            k = np.argmin(np.abs(tw[:, 1] - ow[5]))           # at the ignition command
            if tw[k, 4] * tw[k, 24] + tw[k, 20] * tw[k, 25] > 0.0:
                downwind += 1
    wind_ok = worst_prof < 1e-6 and downwind >= 3
    print(f"  wind profile / free-fall drift     : profile error {worst_prof:.1e}, "
          f"{downwind}/4 drifting downwind: {'ok' if wind_ok else 'WRONG'}")

    # ---- the attitude estimate wanders with the stated sigma ----
    cfg_a = replace(TvcConfig().perfect(), att_sig=0.5)
    errs = []
    for sd in range(6):
        _oa, ta = fly_one(cfg_a, sd, 160.0, 0.0, n_tel=4000)
        errs.append(ta[ta[:, 0] > 0.0, 22])
    e_mean = float(np.concatenate(errs).mean())
    e_ref = 0.5 * math.sqrt(math.pi / 2.0)        # Rayleigh mean, two axes
    att_ok = 0.6 * e_ref < e_mean < 1.4 * e_ref
    print(f"  attitude-estimate error            : mean {e_mean:.2f} deg against "
          f"{e_ref:.2f} for 0.5 deg per axis: {'ok' if att_ok else 'WRONG'}")

    # ---- the planner's model of the flight must match the flight ----
    # This is the check that caught the terminal-law mismatch: if the projection
    # believes a different vehicle, every ignition altitude it picks is wrong.
    cfgp = TvcConfig(thrust_scatter=0.0, ign_delay_max=0.0, roll_max=0.0,
                     alt_bias_max=0.0, alt_pad=0.0).perfect()
    m2, b2 = cfgp.tables()
    mt2, mf2, mc2 = motor_arrays(m2)
    bt2, bf2, bb2 = booster_arrays(b2)
    bf2 = bf2 * math.cos(math.radians(cfgp.booster_cant))
    mass0 = cfgp.gross_mass + cfgp.n_boosters * b2.total_mass
    _fa, cd_free = cfgp.fin_args()
    gaps = []
    for h0 in (140.0, 160.0, 180.0):
        hc = plan_ignition(cfgp, h0, 0.0)
        o2, _t = fly_one(cfgp, 1, h0, 0.0, h_cmd=hc)
        _vx, vi, _t2 = freefall_to(h0, o2[6], 0.0, 0.0, cd_free, cfgp.area, mass0,
                                   0.005)
        proj = project_rh(o2[6], vi, 0.0, mass0 - m2.propellant_mass,
                          mt2, mf2, mc2, m2.propellant_mass, m2.total_impulse,
                          cfgp.cd_burn, cfgp.area, cfgp.k_min, cfgp.k_max,
                          bt2, bf2, bb2, b2.propellant_mass, 0.0, PLAN_TARGET_VZ)
        gaps.append(abs(proj + o2[1]))
    plan_ok = max(gaps) < 1.0
    print(f"  planner vs plant, no dispersions   : worst touchdown-speed gap "
          f"{max(gaps):.2f} m/s: {'ok' if plan_ok else 'MODELS DISAGREE'}")

    # ---- the clamp actuator must arrive, not ring ----
    # It had no braking: every commanded step overshot by 80-100 % of its own size.
    cfg_k = TvcConfig(thrust_scatter=0.0, ign_delay_max=0.0, roll_max=0.0).perfect()
    _ok, tk = fly_one(cfg_k, 1, 150.0, 0.0, n_tel=4000)
    kk = tk[tk[:, 6] > 0.5, 7]
    k_ok = len(kk) > 5 and kk.min() >= cfg_k.k_min - 1e-9 and kk.max() <= cfg_k.k_max + 1e-9
    k_a, k_r, worst_os = 0.5, 0.0, 0.0
    for stp in (0.02, 0.05, 0.2, 0.4):
        k_a, k_r, k_c, pk = 0.5, 0.0, 0.5 + stp, 0.5
        for _n in range(600):
            e_k = k_c - k_a
            d_k = 1.0 if e_k > 0 else (-1.0 if e_k < 0 else 0.0)
            kd = d_k * min(THROTTLE_SPEED, math.sqrt(2 * THROTTLE_ACCEL * abs(e_k)),
                           abs(e_k) / DT_PHYS)
            k_r += clampf(kd - k_r, -THROTTLE_ACCEL * DT_PHYS, THROTTLE_ACCEL * DT_PHYS)
            k_a += k_r * DT_PHYS
            pk = max(pk, k_a)
        worst_os = max(worst_os, (pk - k_c) / stp)
    k_ok = k_ok and worst_os < 0.10
    print(f"  clamp actuator, 4 step sizes       : worst overshoot "
          f"{worst_os * 100:.1f} % of the step: {'ok' if k_ok else 'RINGS'}")

    # ---- the wind observer must find the wind, with the right sign ----
    cfg_o = replace(TvcConfig().perfect(), wind_max=3.0, gust=0.0)
    errs_o, mags_o = [], []
    for sd in range(6):
        _oo, to = fly_one(cfg_o, sd, 160.0, 3.0, n_tel=4000)
        to = to[(to[:, 0] > 2.5) & (to[:, 6] < 0.5)]
        if len(to):
            errs_o.append(np.hypot(to[:, 26] - to[:, 24], to[:, 27] - to[:, 25]).mean())
            mags_o.append(np.hypot(to[:, 24], to[:, 25]).mean())
    obs_ok = len(errs_o) > 0 and np.mean(errs_o) < 0.5 * np.mean(mags_o) + 0.3
    print(f"  wind observer, 6 flights           : mean error "
          f"{np.mean(errs_o):.2f} m/s on a mean wind of {np.mean(mags_o):.2f} m/s: "
          f"{'ok' if obs_ok else 'NOT CONVERGING'}")

    ok = (ok and sign_ok and fin_ok and plan_ok and step_ok and cfd_ok and same
          and wind_ok and att_ok and k_ok and obs_ok)
    print(f"  -> {'OK' if ok else 'FAILED'}")
    return ok


def main():
    ap = argparse.ArgumentParser(description="LandSim Light - 3-D / TVC campaign")
    ap.add_argument("--runs", type=int, default=40, help="flights per grid cell")
    ap.add_argument("--h-lo", type=float, default=140.0)
    ap.add_argument("--h-hi", type=float, default=180.0)
    ap.add_argument("--h-step", type=float, default=5.0)
    ap.add_argument("--vx-max", type=float, default=7.0)
    ap.add_argument("--vx-step", type=float, default=1.0)
    ap.add_argument("--motor", default=landsim.DEFAULT_MOTOR, choices=sorted(landsim.MOTOR_TABLES))
    ap.add_argument("--mass", type=float, default=landsim.GROSS_MASS)
    ap.add_argument("--cd", type=float, default=CD_AXIAL)
    ap.add_argument("--diameter", type=float, default=DIAMETER * 1000,
                    help="body diameter [mm]")
    ap.add_argument("--mmoi", type=float, default=None,
                    help="transverse MMOI at the gross mass [kg m^2] "
                         "(default: slender rod, m*L^2/12)")
    ap.add_argument("--mmoi-roll", type=float, default=None,
                    help="roll MMOI at the gross mass [kg m^2]")
    ap.add_argument("--l-gimbal", type=float, default=L_GIMBAL,
                    help="CG -> nozzle pivot [m]")
    ap.add_argument("--l-cp", type=float, default=L_CP,
                    help="CG -> centre of the BODY normal force, + aft, - towards the "
                         "leading (motor) end [m]; the fins are modelled separately")
    ap.add_argument("--cn-alpha", type=float, default=C_N_ALPHA,
                    help="body normal-force slope [1/rad]")
    ap.add_argument("--servo-max", type=float, default=TVC_SERVO_MAX, help="deg")
    ap.add_argument("--servo-ratio", type=float, default=TVC_RATIO,
                    help="servo deg per nozzle deg")
    ap.add_argument("--servo-speed", type=float, default=TVC_MAX_SPEED, help="deg/s")
    ap.add_argument("--servo-accel", type=float, default=TVC_MAX_ACCEL,
                    help="deg/s^2")
    ap.add_argument("--servo-quant", type=float, default=SERVO_QUANT, help="deg")
    tw = ap.add_argument_group(
        "swinging motor ('tail wags dog')",
        "Mass properties of everything the gimbal swings, about the pivot, loaded and "
        "empty (measure them - see twd_analysis.py --help). S is the static moment "
        "m*l, + when the centre of mass is on the NOZZLE side of the pivot. The numbers "
        "themselves are --gim-s-full ... --twd-servo-wn, listed with the environment.")
    tw.add_argument("--no-twd", action="store_true",
                    help="massless nozzle: no reaction modelled (the old plant)")
    tw.add_argument("--twd-comp", action="store_true",
                    help="controller: momentum-consistent feedback ON (off by default)")
    ap.add_argument("--throttle-speed", type=float, default=THROTTLE_SPEED,
                    help="clamp travel per second [1/s]")
    ap.add_argument("--throttle-accel", type=float, default=THROTTLE_ACCEL)
    ap.add_argument("--k-min", type=float, default=K_MIN,
                    help="minimum clamp setting (0.1 = flaps block 90 %%)")
    ap.add_argument("--k-max", type=float, default=K_MAX)
    ap.add_argument("--thrust-mult", type=float, default=1.0)
    ap.add_argument("--boosters", type=int, default=0)
    ap.add_argument("--ign-delay", type=float, default=IGN_DELAY_MAX,
                    help="igniter delay is U(0, this) [s]")
    ap.add_argument("--delay-pad", type=float, default=None,
                    help="what the guidance pads for [s]; default is the measured "
                         "optimum for the spread, delay_pad(spread)")
    ap.add_argument("--thrust-scatter", type=float, default=THRUST_SCATTER)
    ap.add_argument("--thrust-tau", type=float, default=THRUST_TAU)
    ap.add_argument("--roll-max", type=float, default=ROLL_RATE_MAX)
    ap.add_argument("--lidar-acq", type=float, default=LIDAR_ACQ_H,
                    help="altitude at which the lidar acquires the ground [m], "
                         "0 = never")
    ap.add_argument("--alt-bias", type=float, default=ALT_BIAS_MAX,
                    help="altitude bias before acquisition, U(-x, +x) [m], "
                         "0 = the computer knows the truth")
    ap.add_argument("--alt-pad", type=float, default=ALT_PAD,
                    help="how much LOWER than the altimeter the guidance assumes "
                         "it might be, before the lidar acquires [m]")
    ap.add_argument("--lidar-blend", type=float, default=LIDAR_BLEND,
                    help="time constant for easing the lidar correction in [s], "
                         "0 = apply it as a step")
    for _lab, _attr, _unit, _note in ENV_FIELDS:
        ap.add_argument("--" + _attr.replace("_", "-"), type=float,
                        default=getattr(TvcConfig, _attr), dest="env_" + _attr,
                        help=f"{_lab} [{_unit}] - {_note}")
    ap.add_argument("--wind-known", action="store_true",
                    help="the computer gets the mean wind before the flight")
    ap.add_argument("--no-wind-observer", action="store_true",
                    help="switch the on-board wind observer off")
    ap.add_argument("--no-zev", action="store_true",
                    help="cancel the booster's side force by an instantaneous tilt "
                         "(the old law) instead of steering the zero-effort velocity")
    ap.add_argument("--fin-freefall", choices=("vertical", "trim", "passive", "asleep"),
                    default="vertical", help="what the fins do during the free fall")
    ap.add_argument("--perfect", action="store_true",
                    help="switch every environment / sensor / hardware imperfection "
                         "off (still air, true state, perfect nozzle)")
    ap.add_argument("--leg-survival", type=float, default=None,
                    help="a landing = nothing breaks in at least this %% of simulated "
                         f"touchdowns (default {LEG_SURVIVAL:g}; 0 = use the fixed "
                         "--gate-* limits, which giving any of them also does)")
    ap.add_argument("--gate-vz", type=float, default=None,
                    help=f"vertical touchdown limit [m/s] (default {GATE_VZ:g})")
    ap.add_argument("--gate-vh", type=float, default=None,
                    help=f"horizontal touchdown limit [m/s] (default {GATE_VH:g})")
    ap.add_argument("--gate-tilt", type=float, default=None,
                    help=f"tilt limit at touchdown [deg] (default {GATE_TILT:g})")
    ap.add_argument("--gate-rate", type=float, default=None,
                    help="transverse rate limit at touchdown [deg/s] "
                         f"(default {GATE_OMEGA:g})")
    ap.add_argument("--tilt-min", type=float, default=TILT_MIN,
                    help="guidance tilt cone at the pad [deg] - keep it well under "
                         "the tilt gate")
    ap.add_argument("--tilt-slope", type=float, default=TILT_SLOPE, help="deg/m")
    ap.add_argument("--tilt-cap", type=float, default=TILT_CAP, help="deg")
    ap.add_argument("--no-fins", action="store_true",
                    help="fly without fin control (gimbal only, roll uncontrolled)")
    ap.add_argument("--fin-count", type=int, default=FIN_COUNT)
    ap.add_argument("--fin-root", type=float, default=FIN_ROOT * 1000, help="mm")
    ap.add_argument("--fin-tip", type=float, default=FIN_TIP * 1000, help="mm")
    ap.add_argument("--fin-span", type=float, default=FIN_SPAN * 1000, help="mm")
    ap.add_argument("--fin-arm", type=float, default=FIN_ARM, help="m from the CG")
    ap.add_argument("--fin-deflect", type=float, default=FIN_MAX_DEFLECT,
                    help="deg, +/-")
    ap.add_argument("--fin-travel", type=float, default=FIN_TRAVEL_TIME,
                    help="s, end stop to end stop")
    ap.add_argument("--fin-aero", choices=("cfd", "analytic"), default="cfd",
                    help="fin lift/drag: the CFD table (default) or the old analytic "
                         "Helmbold + NACA 0012 model")
    ap.add_argument("--fin-brake", choices=("auto", "always", "off"), default="auto",
                    help="when the fins are splayed as airbrakes")
    ap.add_argument("--fin-drift-null", action="store_true",
                    help="try to kill the sideways drift aerodynamically before "
                         "ignition (measured: does not pay on this airframe)")
    ap.add_argument("--booster-cant", type=float, default=D9_CANT,
                    help="deg the D9 is canted from the body axis (it is aimed "
                         "through the CG, so it makes no moment)")
    ap.add_argument("--booster-azimuth", type=float, default=D9_AZIMUTH,
                    help="deg, body-fixed azimuth of the D9 mounting")
    ap.add_argument("--wn", type=float, default=WN_DEFAULT,
                    help="TVC attitude bandwidth [rad/s]")
    ap.add_argument("--zeta", type=float, default=ZETA_DEFAULT)
    ap.add_argument("--wn-fin", type=float, default=WN_FIN_DEFAULT,
                    help="attitude bandwidth on the fins alone [rad/s]")
    ap.add_argument("--zeta-fin", type=float, default=ZETA_FIN_DEFAULT)
    ap.add_argument("--roll-gain", type=float, default=FIN_ROLL_GAIN)
    ap.add_argument("--sched-tvc", type=float, default=0.0,
                    help="TVC bandwidth ~ (real thrust / 100 N) ** this")
    ap.add_argument("--sched-fin", type=float, default=0.0,
                    help="fin bandwidth ~ (dynamic pressure / 700 Pa) ** this")
    ap.add_argument("--tune", action="store_true",
                    help="fit the seven controller gains first, then fly the campaign "
                         "with them")
    ap.add_argument("--tune-budget", type=int, default=60,
                    help="candidate gain sets to fly while tuning")
    ap.add_argument("--tune-runs", type=int, default=12,
                    help="flights per entry state while tuning")
    ap.add_argument("--tune-workers", type=int, default=0,
                    help="worker processes for the tuner (0 = one per core)")
    ap.add_argument("--gains", default="tvc_gains.json",
                    help="gain file to load if it exists (and to write with --tune)")
    ap.add_argument("--no-gains", action="store_true",
                    help="ignore the gain file and use the built-in defaults")
    ap.add_argument("--no-gyro-ff", action="store_true")
    ap.add_argument("--no-thrust-estimator", action="store_true",
                    help="fly the planner on the tabulated thrust curve instead of "
                         "the accelerometer's estimate of the real one")
    ap.add_argument("--figures", default="figures", help="output directory")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--save", default="", help="write the raw results to an .npz")
    ap.add_argument("--load", default="",
                    help="redraw the report and figures from a saved .npz")
    ap.add_argument("--verify", action="store_true",
                    help="run the model's invariant checks and exit")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if args.verify:
        verify()
        return

    mass = args.mass
    diam = args.diameter / 1000.0
    cfg = TvcConfig(motor=args.motor, gross_mass=mass, cd=args.cd,
                    diameter=diam,
                    mmoi_transverse=(args.mmoi if args.mmoi is not None
                                     else mass * L_BODY * L_BODY / 12.0),
                    mmoi_roll=(args.mmoi_roll if args.mmoi_roll is not None
                               else mass * 0.5 * (diam / 2.0) ** 2),
                    l_gimbal=args.l_gimbal, l_cp=args.l_cp, cn_alpha=args.cn_alpha,
                    servo_max=args.servo_max, servo_ratio=args.servo_ratio,
                    servo_speed=args.servo_speed, servo_accel=args.servo_accel,
                    servo_quant=args.servo_quant,
                    twd_comp=args.twd_comp,
                    throttle_speed=args.throttle_speed,
                    throttle_accel=args.throttle_accel,
                    k_min=args.k_min, k_max=args.k_max,
                    thrust_mult=args.thrust_mult, n_boosters=max(0, args.boosters),
                    h_lo=args.h_lo, h_hi=args.h_hi, h_step=args.h_step,
                    vx_max=args.vx_max, vx_step=args.vx_step, runs=args.runs,
                    ign_delay_max=args.ign_delay,
                    delay_pad=(args.delay_pad if args.delay_pad is not None
                               else default_delay_pad(args.ign_delay)),
                    thrust_scatter=args.thrust_scatter, thrust_tau=args.thrust_tau,
                    lidar_acq=args.lidar_acq, alt_bias_max=args.alt_bias,
                    lidar_blend=args.lidar_blend, alt_pad=args.alt_pad,
                    roll_max=args.roll_max,
                    **touchdown_criterion(args),
                    tilt_min=args.tilt_min, tilt_slope=args.tilt_slope,
                    tilt_cap=args.tilt_cap,
                    wn=args.wn, zeta=args.zeta,
                    wn_fin=args.wn_fin, zeta_fin=args.zeta_fin,
                    roll_gain=args.roll_gain, sched_tvc=args.sched_tvc,
                    sched_fin=args.sched_fin,
                    fins=not args.no_fins, fin_count=args.fin_count,
                    fin_root=args.fin_root / 1000.0, fin_tip=args.fin_tip / 1000.0,
                    fin_span=args.fin_span / 1000.0, fin_arm=args.fin_arm,
                    fin_max_deflect=args.fin_deflect,
                    fin_travel_time=args.fin_travel, fin_brake=args.fin_brake,
                    fin_aero=args.fin_aero,
                    fin_drift_null=args.fin_drift_null,
                    booster_cant=args.booster_cant,
                    booster_azimuth=args.booster_azimuth,
                    gyro_ff=not args.no_gyro_ff)
    from dataclasses import replace as _replace
    cfg = _replace(cfg, wind_known=args.wind_known, fin_freefall=args.fin_freefall,
                   wind_observer=not args.no_wind_observer, guid_zev=not args.no_zev,
                   **{a: getattr(args, "env_" + a) for _l, a, _u, _n in ENV_FIELDS})
    if args.no_twd:
        cfg = _replace(cfg, gim_s_full=0.0, gim_s_empty=0.0, gim_j_full=0.0, gim_j_empty=0.0)
    if args.perfect:
        cfg = cfg.perfect()
    if args.tune:
        g, rep = tune_gains(cfg, budget=args.tune_budget, runs=args.tune_runs,
                            workers=args.tune_workers or None,
                            on_progress=None if args.quiet else print)
        cfg = cfg.with_gains(g)
        save_gains(g, rep, args.gains)
        print(f"  gains written to {args.gains}\n")
    elif not args.no_gains:
        g = load_gains(args.gains)
        if g is not None:
            cfg = cfg.with_gains(g)
            print(f"  gains loaded from {args.gains}\n")

    if args.load:
        camp = load_campaign(args.load)
    else:
        camp = run_campaign(cfg, on_progress=None if args.quiet else print)
    if args.save:
        save_campaign(camp, args.save)
    print_report(camp)
    if not args.no_figures:
        try:
            paths = make_figures(camp, args.figures)
            print("\n  figures written:")
            for p in paths:
                print(f"    {p}")
        except Exception as exc:                       # noqa: BLE001
            # A campaign is fifteen minutes of flying; a plotting problem must not
            # throw it away. Say exactly what broke and how to redraw it.
            import traceback
            print("\n  FIGURES FAILED - the campaign itself is fine.")
            traceback.print_exc()
            print(f"\n  {type(exc).__name__}: {exc}")
            if "matplotlib" in f"{exc}":
                print("\n  'No module named matplotlib.backends.registry' means a "
                      "HALF-UPGRADED matplotlib -\n  new .py files over an old "
                      "install. Clean it out and reinstall:\n"
                      "      pip uninstall -y matplotlib   (twice - old copies hide "
                      "behind each other)\n"
                      "      pip install --no-cache-dir matplotlib")
            if args.save:
                print(f"  the results are saved; redraw them later with:\n"
                      f"    python3 tvc_sim.py --load {args.save}")
            else:
                print("  re-run with --save results.npz to keep the raw results, "
                      "then redraw with --load results.npz")


if __name__ == "__main__":
    main()
