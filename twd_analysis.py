#!/usr/bin/env python3
"""
The swinging motor ("tail wags dog") - linear analysis and ground measurements.

The gimbal pivot is not at the centre of mass of what it swings: the 240 mm motor
sits 100 mm above the pivot (fins side) and 140 mm below it (nozzle side). Moving
the nozzle therefore pushes the airframe the other way, and the pitch equation of
the vehicle becomes

    I theta'' = -T L' delta - K delta''           K  = J_p + S L
                                                 L' = L + S / M

    I    transverse MMOI of the whole vehicle about its CG      [kg m2]
    T    thrust (after the clamp)                               [N]
    L    vehicle CG -> gimbal pivot                             [m]
    J_p  MMOI of the swinging assembly about the pivot axis     [kg m2]
    S    its static moment about the pivot, m*l, + nozzle side  [kg m]
    M    vehicle mass                                           [kg]

so delta -> theta has a pair of zeros on the imaginary axis at

    w_twd = sqrt(T L' / K)

Below w_twd the nozzle turns the vehicle the way it is meant to; above it the
reaction of the swinging mass wins and it turns it the OTHER way. A loop that still
has gain above w_twd - the rate (D) term of the attitude loop rises with frequency -
sees its feedback change sign there: the positive feedback the vehicle is feared to
shake itself apart with. The lower the thrust (clamp closed, tail-off), the lower
w_twd: 30 rad/s (5 Hz) at 12 N on this vehicle.

Two mitigations, both in tvc_sim.py and in the flight code (common/guidance.cpp):

  1. MOMENTUM-CONSISTENT FEEDBACK. The vehicle's angular momentum
         H = I w + K (b x s')
     is changed by the thrust's torque only. Feeding the attitude loop
         w_H = w + (K/I)(b x s'),   e_H = e - (K/I)(b x s)
     instead of the gyro and the attitude alone - s being the nozzle the computer
     itself commanded - removes the reaction from what the loop sees: the plant
     becomes T L / (I s^2) again, exactly, when K is right.
  2. A PRE-FILTER on the nozzle command, second order, bandwidth
         w_f = min(ratio * w_twd(T), w_f,max)
     so that the command carries nothing at the frequencies where the reaction wins.
     It is the safety net for a K that is wrong, a servo that is late and the
     compliance nobody modelled.

This script

  * prints gain and phase margins and checks the closed-loop poles for the four
    combinations (nothing / feedback / filter / both) at a range of thrusts,
    loaded and empty - `python twd_analysis.py`
  * draws the open-loop Bode plot at one thrust - `--plot --thrust 12`
  * turns ground measurements into S, J_p and K, and prints the tvc_sim.py flags
    and the flight parameters (gim.*) to use - `python twd_analysis.py measure ...`
    (see `measure --help` and the measurement guide in the README).
"""
import argparse
import math
import os
import sys

import numpy as np

import tvc_sim as ts

G = 9.80665


# ---------------------------------------------------------------------------
# polynomials (highest power first, numpy convention)
# ---------------------------------------------------------------------------
def _pade2(tau):
    """2nd-order Pade approximation of exp(-s tau): (num, den)."""
    if tau <= 0.0:
        return np.array([1.0]), np.array([1.0])
    a = tau * tau / 12.0
    return np.array([a, -tau / 2.0, 1.0]), np.array([a, tau / 2.0, 1.0])


def _pm(*ps):
    out = np.array([1.0])
    for p in ps:
        out = np.polymul(out, p)
    return out


class Loop:
    """The TVC attitude loop around one axis, linearised.

    Plant      I theta'' = T L' x + K x''            (x = -delta, the deflection that
                                                       makes positive torque)
    Servo      x = Sv(s) x_c,  Sv = ws^2/(s^2 + 2 zs ws s + ws^2)
    Delay      the measurement is tau old (sensor -> actuator lag + half a 200 Hz tick)
    Controller the flight code's own: rate loop k_rate, angle k_th, integral ki,
               dynamically inverted with the thrust it believes in,
                   x_c = F(s) * (I/(T L)) k_rate (k_th (1 + ki/s) e - theta')
    Compensation  theta_H = theta - (K_hat/I) x_f(t - tau_c)
    """

    def __init__(self, I, T, L, K, Lp=None, wn=8.0, zeta=1.0, ki=2.0,
                 ws=60.0, zs=0.6, tau=0.0125, comp=False, k_hat=None, tau_c=0.010,
                 wf=0.0, zf=ts.TWD_ZETA_F, wm=None, zm=ts.TWD_ZETA_M):
        self.I, self.T, self.L, self.K = I, T, L, K
        self.Lp = L if Lp is None else Lp
        self.wn, self.zeta, self.ki = wn, zeta, ki
        self.ws, self.zs, self.tau = ws, zs, tau
        self.comp = comp
        self.k_hat = K if k_hat is None else k_hat
        self.tau_c = tau_c
        self.wf, self.zf = wf, zf
        # the flight computer's MODEL of the servo, which the compensation reads
        self.wm = ws if wm is None else wm
        self.zm = zm

    # ---- frequency response, exact delays ----
    def L_jw(self, w):
        s = 1j * np.asarray(w, dtype=float)
        kr = 2.0 * self.zeta * self.wn
        kth = self.wn / (2.0 * self.zeta)
        g = self.I * kr / (self.T * self.L)
        C = g * (s + kth * (1.0 + self.ki / s))
        F = 1.0
        if self.wf > 0.0:
            F = self.wf ** 2 / (s * s + 2.0 * self.zf * self.wf * s + self.wf ** 2)
        P = (self.T * self.Lp + self.K * s * s) / (self.I * s * s)
        Sv = self.ws ** 2 / (s * s + 2.0 * self.zs * self.ws * s + self.ws ** 2)
        D = np.exp(-s * self.tau)
        Sm = self.wm ** 2 / (s * s + 2.0 * self.zm * self.wm * s + self.wm ** 2)
        Q = (self.k_hat / self.I) * Sm * np.exp(-s * self.tau_c) if self.comp else 0.0
        return C * F * (P * Sv * D - Q)

    # ---- closed-loop characteristic polynomial, Pade delays ----
    def char_poly(self):
        kr = 2.0 * self.zeta * self.wn
        kth = self.wn / (2.0 * self.zeta)
        g = self.I * kr / (self.T * self.L)
        if self.ki > 0.0:
            Cn, Cd = g * np.array([1.0, kth, kth * self.ki]), np.array([1.0, 0.0])
        else:
            Cn, Cd = g * np.array([1.0, kth]), np.array([1.0])
        if self.wf > 0.0:
            Fn = np.array([self.wf ** 2])
            Fd = np.array([1.0, 2.0 * self.zf * self.wf, self.wf ** 2])
        else:
            Fn, Fd = np.array([1.0]), np.array([1.0])
        Pn = np.array([self.K, 0.0, self.T * self.Lp])
        Pd = np.array([self.I, 0.0, 0.0])
        Sn = np.array([self.ws ** 2])
        Sd = np.array([1.0, 2.0 * self.zs * self.ws, self.ws ** 2])
        Dn, Dd = _pade2(self.tau)
        if self.comp:
            Qn0, Qd0 = _pade2(self.tau_c)
            Qn = (self.k_hat / self.I) * self.wm ** 2 * Qn0
            Qd = _pm(Qd0, np.array([1.0, 2.0 * self.zm * self.wm, self.wm ** 2]))
        else:
            Qn, Qd = np.array([0.0]), np.array([1.0])
        # L = Cn Fn (Pn Sn Dn Qd - Qn Pd Sd Dd) / (Cd Fd Pd Sd Dd Qd)
        num = _pm(Cn, Fn, np.polysub(_pm(Pn, Sn, Dn, Qd), _pm(Qn, Pd, Sd, Dd)))
        den = _pm(Cd, Fd, Pd, Sd, Dd, Qd)
        return np.polyadd(den, num)

    def poles(self):
        return np.roots(self.char_poly())

    def stable(self):
        p = self.poles()
        return bool(np.all(p.real < -1e-6)), p

    def margins(self, w=None):
        """(worst phase margin [deg], its frequency, worst gain margin [dB], its freq)."""
        if w is None:
            w = np.logspace(-1, 4, 40000)
        Lw = self.L_jw(w)
        mag = np.abs(Lw)
        ph = np.unwrap(np.angle(Lw))
        pm, w_pm = math.inf, float("nan")
        gm, w_gm = math.inf, float("nan")
        lm = np.log(mag)
        for i in np.nonzero(np.diff(np.sign(lm)))[0]:
            f = lm[i] / (lm[i] - lm[i + 1])
            phi = math.degrees(ph[i] + f * (ph[i + 1] - ph[i]))
            m = (phi + 180.0) % 360.0
            m = m - 360.0 if m > 180.0 else m
            if abs(m) < abs(pm):
                pm, w_pm = m, w[i] + f * (w[i + 1] - w[i])
        # Gain margin: phase crossings of -180 (mod 360) ABOVE the main crossover.
        # The ones below it (the double integrator plus the integral put the phase
        # under -180 at low frequency) are the conditional-stability end and say
        # how much gain may be LOST, not how much may be added.
        pc = (np.degrees(ph) + 180.0) / 360.0
        k = np.floor(pc)
        w_c = w_pm if math.isfinite(w_pm) else 0.0
        for i in np.nonzero(np.diff(k))[0]:
            if w[i] <= w_c:
                continue
            g_db = -20.0 * math.log10(max(mag[i], 1e-300))
            if g_db < gm:
                gm, w_gm = g_db, w[i]
        return pm, w_pm, gm, w_gm


# ---------------------------------------------------------------------------
def vehicle_from_args(a):
    cfg = ts.TvcConfig()
    I = a.mmoi if a.mmoi else cfg.mmoi_transverse
    return I


def k_of(a, burned):
    s_ = a.s_full + (a.s_empty - a.s_full) * burned
    j_ = a.j_full + (a.j_empty - a.j_full) * burned
    return j_ + s_ * a.l_gimbal, s_


def loop_for(a, T, burned, comp, wf_ratio):
    m = a.mass - a.prop * burned
    I = a.mmoi * m / a.mass                    # the simulation scales MMOI with mass
    K, S = k_of(a, burned)
    Lp = a.l_gimbal + S / m
    fac = (max(T, 8.0) / ts.T_SCHED_REF) ** a.sched if a.sched != 0.0 else 1.0
    wn = a.wn * min(max(fac, ts.SCHED_LO), ts.SCHED_HI)
    k_hat = K * a.k_model
    w_twd = math.sqrt(T * a.l_gimbal / k_hat) if k_hat > 0 else math.inf
    wf = min(wf_ratio * w_twd, a.wf_max) if wf_ratio > 0.0 else 0.0
    return Loop(I, T, a.l_gimbal, K, Lp=Lp, wn=wn, zeta=a.zeta, ki=a.ki,
                ws=a.servo_wn, zs=a.servo_zeta, tau=a.lag + 0.0025, comp=comp,
                k_hat=k_hat, tau_c=a.twd_lag, wf=wf, wm=a.servo_model), math.sqrt(T * Lp / K) if K > 0 else math.inf


def cmd_margins(a):
    cases = [("nothing", False, 0.0), ("feedback", True, 0.0),
             ("filter", False, a.wf_ratio), ("both", True, a.wf_ratio)]
    if a.wf_ratio <= 0.0:
        cases = cases[:2]
    print("=" * 96)
    print("Swinging motor ('tail wags dog') - linear TVC loop, one axis")
    print("=" * 96)
    for burned in (0.0, 1.0):
        K, S = k_of(a, burned)
        print(f"  {'LOADED' if burned == 0 else 'EMPTY '} : S = {S * 1000:.2f} g m, "
              f"K = J_p + S L = {K * 1e4:.2f} kg cm2, vehicle I = "
              f"{a.mmoi * (a.mass - a.prop * burned) / a.mass:.3f} kg m2, "
              f"K/I = {K / (a.mmoi * (a.mass - a.prop * burned) / a.mass) * 100:.2f} %")
    print(f"  loop: wn {a.wn:.2f} rad/s x (T/100 N)^{a.sched:+.2f}, zeta {a.zeta:.2f}, "
          f"ki {a.ki:.1f} /s;  servo {a.servo_wn:.0f} rad/s / {a.servo_zeta:.2f};  "
          f"lag {a.lag * 1000:.1f} ms (+2.5 ms sampling)")
    print(f"  mitigation: feedback with K x {a.k_model:.2f}, servo model {a.servo_model:.0f} rad/s, "
          f"{a.twd_lag * 1000:.0f} ms old; "
          f"pre-filter {a.wf_ratio:.2f} x w_twd capped at {a.wf_max:.0f} rad/s")
    print()
    print("  PM = worst phase margin over every gain crossover [deg] (at rad/s), "
          "GM = worst gain margin [dB],")
    print("  'UNSTABLE' = a closed-loop pole in the right half plane (Pade delays).")
    for burned in (0.0, 1.0):
        print()
        print(f"  --- {'loaded' if burned == 0 else 'empty'} motor ---")
        hdr = f"  {'T [N]':>6} {'w_twd':>6} |"
        for name, _, _ in cases:
            hdr += f" {name:^24} |"
        print(hdr)
        for T in a.thrusts:
            line = ""
            w_tw = None
            for name, comp, wfr in cases:
                lp, w_tw = loop_for(a, T, burned, comp, wfr)
                pm, w_pm, gm, w_gm = lp.margins()
                ok, _ = lp.stable()
                if not ok:
                    cell = "UNSTABLE"
                    cell += f" PM {pm:+5.0f}" if math.isfinite(pm) else ""
                else:
                    cell = f"PM {pm:4.0f} @{w_pm:4.0f}" if math.isfinite(pm) else "PM  inf"
                    cell += f" GM {gm:4.1f}" if math.isfinite(gm) else " GM inf"
                line += f" {cell:<24} |"
            print(f"  {T:6.1f} {w_tw:6.0f} |" + line)
    print()
    print("  Read it as: 'nothing' is the flight code before this change. A row that is "
          "UNSTABLE there and")
    print("  stable to the right is the positive feedback loop the mitigation removes.")


def cmd_plot(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    w = np.logspace(0, 3.3, 3000)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    cases = [("massless nozzle", None), ("nothing", (False, 0.0)),
             ("feedback", (True, 0.0)), ("filter", (False, a.wf_ratio)),
             ("both", (True, a.wf_ratio))]
    for name, c in cases:
        if c is None:
            lp, _ = loop_for(a, a.thrust, a.burned, False, 0.0)
            lp.K = 0.0
            lp.Lp = lp.L
        else:
            lp, w_tw = loop_for(a, a.thrust, a.burned, c[0], c[1])
        Lw = lp.L_jw(w)
        ax1.semilogx(w, 20 * np.log10(np.abs(Lw)), label=name, lw=1.3)
        ax2.semilogx(w, np.degrees(np.unwrap(np.angle(Lw))), label=name, lw=1.3)
    _, w_tw = loop_for(a, a.thrust, a.burned, False, 0.0)
    for ax in (ax1, ax2):
        ax.axvline(w_tw, color="0.5", ls=":", lw=1)
        ax.grid(True, which="both", alpha=0.3)
    ax1.axhline(0, color="k", lw=0.8)
    ax2.axhline(-180, color="k", lw=0.8)
    ax1.set_ylabel("|L| [dB]")
    ax2.set_ylabel("phase [deg]")
    ax2.set_xlabel("rad/s   (dotted: w_twd)")
    ax1.set_title(f"Open loop at {a.thrust:.0f} N, "
                  f"{'loaded' if a.burned == 0 else 'empty'} motor")
    ax1.legend(fontsize=8)
    ax1.set_ylim(-60, 60)
    os.makedirs("figures", exist_ok=True)
    path = os.path.join("figures", f"twd_bode_{a.thrust:.0f}N.png")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"  wrote {path}")


# ---------------------------------------------------------------------------
# ground measurements -> S, J_p, K
# ---------------------------------------------------------------------------
def cmd_measure(a):
    print("=" * 78)
    print("Swinging motor - from the ground measurements")
    print("=" * 78)
    S = None
    if a.scale_g is not None:
        # 1. static moment: the motor balanced level on a kitchen scale
        F = (a.scale_g - a.tare_g) / 1000.0          # kg of force on the scale
        S = F * a.scale_r * (1.0 if a.side == "nozzle" else -1.0)
        print(f"  1. static moment  : {a.scale_g - a.tare_g:.1f} g at {a.scale_r * 1000:.0f} mm "
              f"on the {a.side} side -> S = {S * 1000:+.2f} g m  "
              f"(centre of mass {'nozzle' if S > 0 else 'fin'} side of the pivot)")
        if a.mass_swing:
            print(f"     with {a.mass_swing * 1000:.0f} g swinging that is l = "
                  f"{S / a.mass_swing * 1000:+.1f} mm from the pivot")
    elif a.s is not None:
        S = a.s
    J = None
    if a.period is not None:
        # 2. physical pendulum about the pivot (optionally with a test mass)
        if S is None:
            sys.exit("  the pendulum needs S: give --scale-g/--scale-r or --s")
        s_tot = abs(S) + a.test_mass * a.test_r
        if s_tot <= 0.0:
            sys.exit("  nothing to swing: S = 0 and no test mass")
        J_tot = s_tot * G * a.period ** 2 / (4.0 * math.pi ** 2)
        J = J_tot - a.test_mass * a.test_r ** 2
        print(f"  2. pendulum       : T = {a.period:.3f} s"
              + (f" with {a.test_mass * 1000:.0f} g at {a.test_r * 1000:.0f} mm"
                 if a.test_mass > 0 else "")
              + f" -> J_p = {J * 1e4:.2f} kg cm2 about the pivot")
        if abs(S) < 0.003 and a.test_mass <= 0.0:
            print("     WARNING: S is small, the period is long and bearing friction "
                  "dominates - repeat it with a test mass (--test-mass, --test-r)")
    elif a.j is not None:
        J = a.j
    I_veh = None
    if a.bifilar_period is not None:
        # 4. the whole vehicle on two strings
        I_veh = (a.veh_mass * G * a.bifilar_d ** 2 * a.bifilar_period ** 2
                 / (16.0 * math.pi ** 2 * a.bifilar_len))
        print(f"  4. bifilar        : T = {a.bifilar_period:.3f} s, d = "
              f"{a.bifilar_d * 1000:.0f} mm, strings {a.bifilar_len * 1000:.0f} mm, "
              f"{a.veh_mass:.3f} kg -> I = {I_veh:.4f} kg m2 transverse")
        print(f"     (tvc_sim.py --mmoi {I_veh * a.mass_ref / a.veh_mass:.4f} at the "
              f"{a.mass_ref:.3f} kg gross mass)")
    K = None
    if S is not None and J is not None:
        K = J + S * a.l_gimbal
        print(f"  -> K = J_p + S L  = {J * 1e4:.2f} + {S * 1000:.2f} g m x "
              f"{a.l_gimbal * 1000:.0f} mm = {K * 1e4:.2f} kg cm2")
    if a.step_dpsi is not None:
        # 3. in-situ check: the hanging vehicle yaws when the nozzle steps
        I_use = I_veh if I_veh is not None else a.mmoi_veh
        if I_use is None:
            sys.exit("  the step test needs the vehicle's MMOI: --bifilar-* or --mmoi-veh")
        K_step = I_use * abs(a.step_dpsi) / abs(a.step_ddelta)
        print(f"  3. step test      : nozzle {a.step_ddelta:+.2f} deg -> airframe "
              f"{a.step_dpsi:+.3f} deg -> K = I dpsi/ddelta = {K_step * 1e4:.2f} kg cm2")
        if K is not None:
            print(f"     against {K * 1e4:.2f} kg cm2 from 1+2: "
                  f"{(K_step / K - 1) * 100:+.0f} %  (> 25 % apart: something swings "
                  f"that 1+2 did not include - wires, a loose mount, the servo horn)")
        if a.step_dpsi * a.step_ddelta > 0:
            print("     NOTE: airframe and nozzle turned the SAME way - K < 0, the centre "
                  "of mass of the assembly is well on the fin side. Check the signs.")
    if S is not None and J is not None:
        tag = a.state
        print()
        print(f"  for the {tag} motor:")
        print(f"     tvc_sim.py   --gim-s-{tag} {S:.5f} --gim-j-{tag} {J:.6f}")
        print(f"     flight param gim.s_{tag}_kgm = {S:.5f}   gim.j_{tag}_kgm2 = {J:.6f}")


def main():
    cfg = ts.TvcConfig()
    gains = ts.load_gains() if hasattr(ts, "load_gains") else None
    wn0, z0, s0 = cfg.wn, cfg.zeta, cfg.sched_tvc
    if gains:
        try:
            wn0, z0, s0 = gains[0], gains[1], gains[5]
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")

    def vehicle(p):
        p.add_argument("--mass", type=float, default=cfg.gross_mass, help="kg gross")
        p.add_argument("--prop", type=float, default=cfg.propellant, help="kg")
        p.add_argument("--mmoi", type=float, default=cfg.mmoi_transverse,
                       help="kg m2 transverse at the gross mass")
        p.add_argument("--l-gimbal", type=float, default=cfg.l_gimbal,
                       help="m, vehicle CG -> pivot")
        p.add_argument("--s-full", type=float, default=ts.GIM_S_FULL, help="kg m")
        p.add_argument("--s-empty", type=float, default=ts.GIM_S_EMPTY, help="kg m")
        p.add_argument("--j-full", type=float, default=ts.GIM_J_FULL, help="kg m2")
        p.add_argument("--j-empty", type=float, default=ts.GIM_J_EMPTY, help="kg m2")
        p.add_argument("--wn", type=float, default=wn0, help="TVC loop bandwidth")
        p.add_argument("--zeta", type=float, default=z0)
        p.add_argument("--sched", type=float, default=s0, help="schedule exponent")
        p.add_argument("--ki", type=float, default=cfg.att_ki, help="1/s")
        p.add_argument("--servo-wn", type=float, default=60.0,
                       help="rad/s, servo as a 2nd-order system (measure it!)")
        p.add_argument("--servo-zeta", type=float, default=0.6)
        p.add_argument("--lag", type=float, default=cfg.ctrl_lag,
                       help="s, sensor -> actuator")
        p.add_argument("--k-model", type=float, default=ts.TWD_K_MODEL,
                       help="K the controller assumes / true K")
        p.add_argument("--twd-lag", type=float, default=ts.TWD_LAG,
                       help="s, sensor lag the compensation assumes")
        p.add_argument("--servo-model", type=float, default=ts.TWD_SERVO_WN,
                       help="rad/s, the servo bandwidth the compensation assumes")
        p.add_argument("--wf-ratio", type=float, default=ts.TWD_WF_RATIO)
        p.add_argument("--wf-max", type=float, default=ts.TWD_WF_MAX, help="rad/s")

    pm = sub.add_parser("margins", help="(default) margins and poles vs thrust")
    vehicle(pm)
    pm.add_argument("--thrusts", type=float, nargs="+",
                    default=[8.0, 12.0, 20.0, 40.0, 70.0, 120.0])
    pp = sub.add_parser("plot", help="Bode plot of the open loop")
    vehicle(pp)
    pp.add_argument("--thrust", type=float, default=12.0)
    pp.add_argument("--burned", type=float, default=0.0, help="0 loaded .. 1 empty")
    pq = sub.add_parser(
        "measure", help="ground measurements -> S, J_p, K",
        description="See the measurement guide (README, 'The swinging motor'). Every "
                    "length in METRES, every mass in KG, scale readings in GRAMS.")
    pq.add_argument("--state", choices=("full", "empty"), default="full",
                    help="loaded (or a mass dummy) or empty motor")
    pq.add_argument("--l-gimbal", type=float, default=cfg.l_gimbal)
    pq.add_argument("--scale-g", type=float, help="1. scale reading, grams")
    pq.add_argument("--tare-g", type=float, default=0.0,
                    help="1. scale reading with the motor lifted off, grams (the spacer)")
    pq.add_argument("--scale-r", type=float, help="1. pivot axis -> scale contact, m")
    pq.add_argument("--side", choices=("nozzle", "fin"), default="nozzle",
                    help="1. which end rests on the scale")
    pq.add_argument("--mass-swing", type=float, help="optional, kg, to print l")
    pq.add_argument("--s", type=float, help="S if already known, kg m")
    pq.add_argument("--period", type=float, help="2. pendulum period, s")
    pq.add_argument("--test-mass", type=float, default=0.0, help="2. kg")
    pq.add_argument("--test-r", type=float, default=0.0, help="2. pivot -> test mass, m")
    pq.add_argument("--j", type=float, help="J_p if already known, kg m2")
    pq.add_argument("--step-ddelta", type=float, help="3. nozzle step, deg")
    pq.add_argument("--step-dpsi", type=float, help="3. airframe yaw it caused, deg")
    pq.add_argument("--mmoi-veh", type=float, help="3. vehicle MMOI if known, kg m2")
    pq.add_argument("--bifilar-period", type=float, help="4. s")
    pq.add_argument("--bifilar-d", type=float, help="4. distance between strings, m")
    pq.add_argument("--bifilar-len", type=float, help="4. string length, m")
    pq.add_argument("--veh-mass", type=float, default=cfg.gross_mass,
                    help="4. vehicle mass as hung, kg")
    pq.add_argument("--mass-ref", type=float, default=cfg.gross_mass,
                    help="4. gross mass the simulation's --mmoi refers to, kg")

    argv = sys.argv[1:]
    if not argv or argv[0].startswith("-") and argv[0] not in ("-h", "--help"):
        argv = ["margins"] + argv
    a = ap.parse_args(argv)
    if a.cmd == "margins":
        cmd_margins(a)
    elif a.cmd == "plot":
        cmd_plot(a)
    elif a.cmd == "measure":
        cmd_measure(a)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
