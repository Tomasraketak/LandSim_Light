# LandSim Light

## Quick start (Windows cmd)

```bat
:: install (once)
git clone -b main https://github.com/Tomasraketak/LandSim_Light.git
cd LandSim_Light
python -m pip install -r requirements.txt

:: run
python gui.py
python tvc_sim.py --runs 120

:: update (from inside the LandSim_Light folder)
git pull
python -m pip install -r requirements.txt
```

`gui.py` is the graphical front end; `tvc_sim.py` runs the 3-D Monte Carlo
campaign from the command line (`--help` lists every option, `--verify` runs the
self-checks).

### Driving it from another program (`landsim_api.py`)

Every input field (label, default, unit, hint), the switches and the jobs live in
`landsim_api.py`; `gui.py` takes them from there, and so does the Daidalos diagnostic
console, whose *LandSim simulace* tab runs everything below without opening this GUI.

    python landsim_api.py describe          # JSON: groups, fields, switches, modes
    python landsim_api.py run spec.json     # one job

`spec.json` is `{"mode": ..., "values": {"mass": "2.85", ...}, "choices": {"motor":
"long", ...}, "out_dir": ..., "stop_file": ...}`; missing values are the defaults.
Modes: `campaign`, `single`, `tune`, `window1d`, `ascent`, `twd`, `verify`, `info`. The
log streams on stdout, `@@PROGRESS done total` lines carry the progress, the job stops
when `stop_file` appears, and the last line, `@@RESULT path`, points to `result.json`
(headline, figures, the summary / gains / flight vector). `API_VERSION` changes only
when this protocol does. Tests: `python -m pytest test_landsim_api.py`.

1D (vertical axis only) simulation of a propulsive landing of a small rocket with
a solid motor that can only be throttled by thrust-spoiler flaps.

## Model

* Rocket: 2.85 kg gross (277 g propellant), 105 mm diameter, Cd = 0.35, ISA sea-level air.
* Motor: thrust curve reconstructed from the fraction-of-peak / rise-time / decay-time
  table by linear interpolation between the tabulated points
  (burn ≈ 2.61 s, peak 120.4 N, total impulse ≈ 222 Ns).
* Throttling: flaps block up to 90 % of the thrust, so the effective thrust is
  `throttle * F_motor(t)` with `throttle ∈ <0.1, 1.0>`. The blocked thrust is
  **wasted** – the propellant burns according to the nominal curve, so the burn
  time and the mass history do not depend on the throttle setting.
* The throttle profile is split into 100 ms phases; every phase has its own value.

## What it computes

For a free fall from a configurable altitude (default 150 m) it searches, with a
vectorised differential-evolution optimiser over the throttle profile, the range of
ignition altitudes for which a touchdown below 3 m/s is achievable, and prints the
lowest and the highest such altitude together with the throttle / thrust profile.

## Extra knobs

* `--motor long|short` (GUI: radio buttons) switches between the two motor lookup
  tables — both burn the same 277 g of propellant:
  * **long** – 120.4 N peak, 2.613 s burn, 221.8 Ns
  * **short** – 269.4 N peak, 1.554 s burn, 258.8 Ns
* `--thrust-mult` (GUI: *Thrust multiplier*) scales the whole motor lookup table by a
  float > 0 before the simulation starts; everything else (burn time, mass history)
  stays as it is.
* `--search-min` / `--search-max` (GUI: *Search from* / *Search to*) limit the range of
  ignition altitudes that is searched.
* The feasible set is treated as a single contiguous window, so the coarse scan stops
  at the first failure after a series of successes.
* The report also gives the time from the release down to each of the two ignition
  altitudes and the resulting time window for the ignition command.

## Klima D9 boosters (third mode)

> **Daidalos flies without a D9 and since December 2026 every default is 0 boosters** (GUI,
> API and command line). Results below that carry one were run with `--boosters 1` and do
> not describe the vehicle; the numbers that do are in *Main motor alone (no D9)*.

On top of the throttled main motor the rocket may carry up to N **Klima D9**
boosters (curve from the manufacturer's RockSim file: 25 N peak, 2.242 s, 19.96 Ns,
27.1 g each, 16.1 g of it propellant). A booster is a pure on/off device: the
optimiser only chooses *whether* and *when* to light each one — once lit it burns
its whole curve and cannot be throttled, stopped or relit, and it may just as well
stay unused for the whole flight. The carried boosters' mass is added to the rocket
(`--no-booster-mass` turns that off).

* CLI: `--boosters 0..N`, `--booster-window` (how long after the main ignition a
  booster may still be lit, default main burn + 4 s).
* GUI: the *Klima D9 boosters* spinbox with its own ignition-window box.

With the long motor and the default vehicle the window of usable ignition altitudes
grows from 45.4–56.3 m (no booster) to 41.9–61.6 m (1) and 37.4–67.1 m (3).

## Side calculation: apogee from the ground

`ascent(cfg, throttle)` simulates a vertical launch from rest at ground level with
the same vehicle, motor and drag model and returns the apogee, the burnout state,
the peak speed and the peak acceleration. It is completely separate from the
landing search.

* CLI: printed before every run; `--ascent` runs only this, `--ascent-throttle`
  sets a constant throttle.
* GUI: the **Apogee from ground** button with its own throttle box.

With the default vehicle: **long** motor -> apogee ≈ 171 m (burnout 70.7 m, 45.8 m/s),
**short** motor -> apogee ≈ 264 m (burnout 61.7 m, 67.3 m/s, 7.8 g).

---

# 3-D / TVC mode (`tvc_sim.py`)

The 1-D modes ask *whether a soft landing is possible at all*. This one asks whether a
real controller flies it. Structure, gains and several of the hard-won details follow
[Landing-Rocket-Sim](https://github.com/Tomasraketak/Landing-Rocket-Sim); the vehicle,
the motor, the throttle clamp and the D9 booster are this project's.

## What is modelled

* **Two translational axes** (vertical z, horizontal x) and the **full attitude problem
  in 3-D**: the airframe rolls at U(0, 90) deg/s in either direction with no actuator
  able to stop it. Attitude is carried as two body-fixed unit vectors - the thrust axis
  `b` and a transverse reference `g` that marks the roll orientation - never as Euler
  angles, because the two servos are bolted to the airframe and their axes roll with it.
* **Fin control**: four all-moving NACA 0012 fins (lift and drag from CFD), +/-15 deg in 100 ms, 0.50 m aft of
  the CG - steering, the only roll authority on the vehicle, and airbrakes. See the
  section below.
* **Two TVC channels**: +/-5 deg of nozzle, servo 500 deg/s and 2000 deg/s^2
  through the real linkages (X 1.86:1 motor, Y 1.72:1 outer ring; `TVC_LINK`), 0.15 deg quantisation, on a 0.70 m arm.
* **Aerodynamics**: axial force; the BODY's slender-body normal force acting at the
  leading (motor) end, 0.60 m ahead of the CG, where it destabilises; the viscous
  crossflow (Jorgensen) that dominates broadside; transverse aero damping; and the fins
  on top, with Barrowman's fin-body interference. The fins are what make the vehicle
  stable - about 1.2 calibres. See *The audit* below for why this changed.
* **The throttle clamp** of the 1-D modes (10-100 %, diverted impulse wasted, burn
  duration fixed) and **one Klima D9** lit by an on-board rule.
* **Dispersions**: igniter delay U(0, 300 ms) - the guidance pads for 400 ms, see the
  sweep below - instantaneous thrust scatter up to
  +/-15 % correlated over a 700 ms window, roll rate U(0, 90) deg/s, initial roll
  ANGLE U(0, 360 deg) - which matters because the D9 is canted, see below - a 0.25 deg
  attitude alignment error at an arbitrary azimuth, an **altitude bias of U(+/-1 m)
  that the lidar only corrects at 7 m**, and the entry grid
  (release 140-180 m in 5 m steps, vx 0 to +/-7 m/s in 1 m/s steps).
* **An imperfect world** (all inputs, all switchable, `--perfect` turns them off):
  wind up to 2 m/s at 10 m with a 1/7 power-law profile and 0.3 m/s turbulence; a
  flight computer that sees its state through a 0.3 deg attitude-estimate error, a
  0.1 deg/s gyro bias and noise, a 0.1 m/s velocity-estimate error, accelerometer
  noise and a 10 ms transport delay; a 0.25 deg thrust misalignment; and air density
  scattered 3 %.

<a name="landing-criterion"></a>
**What counts as a landing.** A touchdown is a success when **nothing on the rocket
breaks in at least 90 % of simulated touchdowns** with the same vertical speed,
horizontal speed, tilt and transverse rate. "Breaks" means a part over its strength, the
landing motor on the ground, or the rocket tipped over. The four numbers are judged
together: the more tilt and drift, the slower the descent has to be. Largest vertical
speed that still passes [m/s], at zero rate:

| tilt \ horizontal speed | 0 m/s | 0.5 m/s | 1.0 m/s | 1.5 m/s |
|---|---|---|---|---|
| 0 deg | 3.2 | 3.1 | 2.9 | 2.5 |
| 4 deg | 2.9 | 2.8 | 2.6 | 2.0 |
| 8 deg | 2.6 | 2.4 | 2.1 | 1.5 |
| 10 deg | 2.4 | 2.3 | 1.9 | 1.1 |
| 12 deg | 2.2 | 2.0 | 1.7 | 0.6 |

The probability is a fit (`landing_legs.json`, read by `landing_legs.py`) to 6848
touchdowns of the parts of 31 December 2026: 3.58 kg landed, 1.2 mm walls, `trup_P1_v6`,
`trup_P2_v6`, `pouzdro_pruziny_v6`, `pist_v7`, `patka_v2`, a damp mown meadow. The leg
hinges on P1 are almost always the first part to go. The fit carries a small safety shift
(+0.25 in log-odds, up to 0.05 m/s). Another 1024 touchdowns flown right at the limit
broke something in 8.0 % of cases; in the worst part of the range, 6 - 8 deg of tilt, it
was 13 %. **The strengths and the soil are estimates.** With every part 30 % weaker the
limit at 4 deg and 0.5 m/s drops from about 2.8 to 1.8 m/s. Refit the file when the legs,
the mass or a measured strength changes.
Beyond 4 m/s, 12 deg, 1.5 m/s sideways or 60 deg/s nothing was simulated and it counts as
a failure.

The pass mark is an **input** (`--leg-survival`, or *Nothing breaks in* in the GUI).
Setting it to 0 brings back the older fixed gates, each on its own: **|vz| < 4 m/s,
|vh| < 0.5 m/s, tilt < 4 deg, transverse rate < 30 deg/s** (`--gate-vz --gate-vh
--gate-tilt --gate-rate`; typing any of them selects the gates too). **The success rates
quoted further down were measured with the fixed gates.** The same 2700 flights of the
default rocket give 93.1 % with the legs and 97.3 % with the gates. The flight is scored
outside the compiled kernel, so changing the criterion never changes a trajectory. The
rate is the **transverse** one only: roll is uncontrollable by design and does not tip
the vehicle over.

> **Writing the flight computer?** Everything the vehicle decides, when it decides it
> and with which numbers is written up plainly in
> [The flight algorithm, step by step](#flight-algorithm).

## Guidance

* ZEV-style commanded thrust **direction** with drag credit and an altitude-dependent
  tilt cone (capped at 20 deg - much tighter than the reference's 45 deg, because this
  vehicle's vertical margin cannot pay for a wide one).
* Cascade attitude loop on the error rotation vector `e = asin|b x u| * unit(b x u)`,
  inner rate loop on the gyro, gyroscopic decoupling of the roll-induced cross-axis
  torque, and **dynamic inversion** `s = (b x tau)/(L*T)` so one gain set stays valid
  across a 100:1 thrust range. omega_n = 9 rad/s, zeta = 1.
* **A receding-horizon clamp level, re-solved at 10 Hz**: "the constant clamp that,
  applied from now on, puts me on the pad at 0.5 m/s", held for 0.3 s with full clamp
  assumed afterwards. The reference's four-segment coast-then-slam ladder is the wrong
  family here - the grain cannot be saved, so what has to be shaped is the tail.
* **The D9 rule**: the booster is lit only when the plan says the main motor cannot
  close the landing even at full clamp. It cannot then be throttled, stopped or relit.

## Fin control

Four all-moving cruciform fins (the airframe's own geometry: 120 mm root, 63 mm tip,
70 mm span, 26.6 deg sweep), NACA 0012, **+/-15 deg with 50 ms end stop to end stop**
(a Blue Bird **BMS-117WV+** per fin, see below),
mounted **0.50 m aft of the CG**. Deflection limit, travel time, arm and the whole
planform are editable in the GUI and on the command line.

They do three different jobs, and the mixer keeps them separate:

```
delta_i = roll + A*cos(phi_i) + B*sin(phi_i)   +   brake * (+1,-1,+1,-1)
          \____________ control ____________/       \___ pure drag ___/
```

* **Steering.** A and B are solved from the torque the gimbal *cannot* deliver -
  the whole demand while the motor is unlit, and whatever is left when the nozzle is
  at its stop. The fins' own crossflow angle of attack is cancelled in the mixer, the
  same dynamic inversion the nozzle gets, done in the fin's variable: without it the
  commanded deflection and the delivered angle of attack differ by the vehicle's
  sideslip and the two actuators limit-cycle against each other.
* **Roll**, which the gimbal provably cannot touch. A slow rate damper (1.5 rad/s,
  capped at 2 deg of travel): the roll inertia is 0.004 kg m^2, so one degree of fin
  is worth ~800 deg/s^2 and a loop sized by authority instead of by inertia demands
  more than a 333 deg/s actuator can track.
* **Airbrakes.** Splayed +,-,+,- the set cancels its own lift and roll torque and
  leaves pure drag: **free-fall Cd 0.704 against 0.350 bare, 2.01x** (CFD fin, splay
  held below the stall - see below). Control is allocated first and the brake takes
  what travel is left.

### Fin lift and drag come from CFD

One fin, alone, simulated at 20 and 40 m/s and 0 / 3 / 7 / 10 deg (plus one
not-quite-converged 50 m/s / 10 deg case). The table sits in `tvc_sim.py` exactly as
the solver returned it - body-frame `Fx`, `Fz` and the solver's own drag `D` - and is
turned into wind-axis coefficients on the fin's planform area (64.0 cm^2, rho 1.225):

```
L = Fx cos a + Fz sin a        D = Fx sin a - Fz cos a      (reproduces the D column to 1e-4 N)
```

| | 0 deg | 3 deg | 7 deg | 10 deg |
|---|---|---|---|---|
| CL at 20 m/s | 0 | 0.094 | 0.222 | 0.318 |
| CL at 40 m/s | 0 | 0.092 | 0.219 | 0.316 |
| CD at 20 m/s | 0.049 | 0.054 | 0.072 | 0.095 |
| CD at 40 m/s | 0.048 | 0.052 | 0.070 | 0.093 |

The plant interpolates bilinearly in |angle of attack| and airspeed (clamped to
20-40 m/s; the 50 m/s point agrees with both to 3 % and is left out because it did not
converge). Against the analytic model it replaces, the CFD says:

| | analytic (Helmbold, mirrored AR 1.53) | CFD |
|---|---|---|
| lift slope | 2.13 /rad | **1.80 /rad** - 15 % less authority, linear to 10 deg |
| zero-lift drag CD0 | 0.012 | **0.048** - four times; thick blunt edges at Re ~1e5 |
| induced factor dCD/dCL^2 | 0.25 | **0.45** |
| fins at 0 deg, as body dCd | 0.036 | **0.142** |
| airbrake (15 deg), as body dCd | 0.231 | **0.458** |

The controller's inversion uses the CFD slope (the 7 deg secant, 1.80 /rad), so it is
not surprised by the lost authority. `--verify` flies the plant's own `fin_forces` at
all eight table points - one fin deflected by the table angle in axial flow, which is
the same geometry as the fin fixed and the flow inclined - and asserts that lift and
drag come back as the solver's numbers (worst error 0.02 % of full scale).

**What the table does not cover: anything past 10 deg.** The lift continues on the
7-10 deg slope up to the 14 deg stall assumed before, the drag on the polar fitted
through the last two points, and past stall the lift decays while the drag keeps
growing like a flat plate. The airbrake at 15 deg lives entirely in that extrapolated
region, so **one CFD case at 15 deg and one at 20 deg would be the most valuable next
data** - they would pin down both the brake and where the fin actually stalls.

`--fin-aero analytic` (and the "aero" box in the GUI) brings back the old model for
comparison.

**What it did to the landing.** Same gains, same seeds, 16200 flights each:

| fin aerodynamics | success | \|vz\| gate | p95 \|vz\| | tilt gate |
|---|---|---|---|---|
| analytic (before) | 96.4 % [96.1-96.7] | 97.3 % | 3.16 m/s | 99.1 % |
| **CFD table** | **97.6 % [97.4-97.8]** | **98.1 %** | **2.86 m/s** | 99.4 % |

+1.2 points, and almost all of it in the vertical channel. That is the drag, not the
lift: the fins now cost dCd 0.142 even at zero deflection, so the burn has 28 % more
aerodynamic help (`cd_burn` 0.386 -> 0.493) on a vehicle whose whole problem is
arriving with more energy than the grain can take out. The 15 % of lift slope the CFD
took away costs nothing measurable - the attitude loop never needed the authority,
and its inversion was told the new slope.

**The gains were NOT refitted, on purpose.** `--tune` on the CFD fin returned a set
with four of the seven gains on the edges of their search box (wn 4.0, zeta 0.60,
zeta_fin 1.60, sched_fin -0.57), and flown on the full grid it scored **97.2 %
[97.0-97.5] - worse** than the old gains' 97.6 %. The tuner's 108 flights per
candidate cannot resolve a half-point difference at 97 %, so it was fitting its own
noise; the old gains stay. (The same retuned set on the analytic fin: 96.0 %.)

### Why a splayed airbrake rolls the vehicle - and how it was fixed

The splay pattern (+,-,+,-) is roll-neutral **only while every fin sits at the same
|angle of attack|**, because the roll moment is the plain sum of the four fin forces
and the lift curve is odd. With sideslip the crossflow adds to one fin of a pair and
subtracts from the other, so equal angles of attack need *unequal deflections* - and
once the fins stall (15 deg of splay plus the sideslip of a weathercocking airframe is
past stall), a pattern of equal deflections stops cancelling. Measured on the
analytic fin model, four fins at a plain +/-15 deg (the CFD fin gives 0.021, 0.168 and
0.302 N m in the first column - the same story, a little milder at large sideslip):

| sideslip | roll moment | with the crossflow cancelled in the command |
|---|---|---|
| 2 deg | 0.025 N m | -0.001 |
| 10 deg | 0.221 N m | -0.003 |
| 30 deg | 0.651 N m | 0.011 |

Those look tiny until you divide by the roll inertia, `m*R^2/2 = 0.004 kg m^2`:
0.2 N m held for one second is 45 rad/s. That is the whole story of the 340 deg/s
spin-up seen in the first version.

The fix is in the mixer, and it is two lines: the crossflow correction is applied to
every fin, and **the brake magnitude is equalised across the set** (the tightest fin's
remaining travel sets it for all four) instead of each fin getting whatever room it
happens to have left. Squeezing the fins into unequal travel is what re-created the
unequal angles the correction had just removed. Roll excursions during the free fall
went from 200-340 deg/s to 30-80 deg/s, and the roll damper takes them from there.

The residual is real, not numerical: at large sideslip the correction needs more than
+/-15 deg (at 20 deg of sideslip it asks for 36 deg) and the fins simply saturate.
That is why the attitude loop also stays asleep for most of the free fall - it wakes
40 m above the commanded ignition altitude, far enough to settle, late enough that the
long descent is flown at trim instead of at a fought-for attitude.

### ... and why it still spun at 110-170 deg/s: the brake sat past the stall

Even with the equalised brake, most flights arrived at ignition rolling at 110-170
deg/s (p90 300+), with the peak about a second before the motor lit - it looked like
an ignition transient, but it was there with the airframe dead vertical and no
sideslip at all. The cause was the brake angle: **15 deg of splay on a fin that stalls
at 14 deg**. Past the stall the lift curve slopes backwards, and the roll damper works
by adding the same small deflection to all four fins - so every roll command produced
the opposite torque:

| brake splay | roll torque for +1 deg of roll command (42 m/s) |
|---|---|
| 10-13 deg | **+0.072 N m** (right way) |
| 14 deg | +0.023 N m (at the peak, little authority) |
| 15 deg | **-0.025 N m** (backwards) |

The damper was therefore a roll *exciter*, held at a limit cycle only by its own 2 deg
travel cap. The fix is in the mixer: the brake may not push any fin's **angle of
attack** (deflection minus crossflow) past `stall - 1.5 deg`, the same way it already
may not push the deflection past the end stop. Peak roll rate after the entry spin
has decayed, 60 flights each from 160 m:

| entry vx | before | after |
|---|---|---|
| 0 m/s | 147 deg/s (p90 172) | **7** (p90 13) |
| 3 m/s | 13 (p90 19) | 9 (p90 15) |
| 7 m/s | 172 (p90 313) | **11** (p90 21) |

The brake costs a little drag for it (free-fall Cd 0.704 against 0.808) and
nothing measurable in success: **97.4 % [97.2-97.7]** against 97.6 % [97.4-97.8] on
the same 16200 flights. The roll gate at touchdown was never the problem - the damper
wins once the brake stows at ignition - but a vehicle cartwheeling its roll axis at
170 deg/s into the burn is not one to fly.

(Measured with the 14 deg stall of that audit; the default is 22 deg now.) The stall is still an assumption - the CFD stops at 10 deg. If a 15 and a
20 deg case show the real fin stalling later (likely for an aspect ratio this low),
`FIN_ALPHA_STALL` moves up and the brake gets its full travel back automatically.

### Everything about the vehicle is an input

Nothing about the airframe is baked into the compiled kernel any more - it is handed
in as one array, so the GUI and the command line can change the vehicle rather than
only the scenario:

| | |
|---|---|
| airframe | gross mass, propellant, diameter, Cd |
| inertia | **transverse and roll MMOI**, given directly at the gross mass and scaled with mass through the burn (the GUI can fill them from the slender-rod and solid-cylinder formulas as a starting point) |
| arms | CG to nozzle pivot, CG to centre of pressure, body CN_alpha |
| TVC | servo travel, servo:nozzle ratio, speed, acceleration, command quantisation |
| clamp | minimum and maximum setting, slew rate and acceleration |
| fins | count, root/tip chord, span, arm, deflection limit, travel time |
| booster | count, cant angle, mounting azimuth |

### Fitting the gains instead of guessing them

Seven numbers in the controller are not fixed by any physics: the two bandwidths, the
two damping ratios, the roll-damper gain and the two schedule exponents. `--tune` fits
them on the ground against a reduced campaign (9 entry states x 12 flights per
candidate, 60 candidates, differential evolution) and writes `tvc_gains.json`, which
every later run loads automatically.

It takes about two minutes on four cores: candidates are evaluated a generation at a
time across worker processes (`--tune-workers`, one per core by default, never more
than there are candidates in a generation), and the search flies a cheap `--tune-runs`
per candidate after which the best five are **re-flown on three times as many seeds** -
a gain set that only looked good because of eight lucky flights does not survive that,
and the extra flights are paid for only at the end.

> **Do not nest process pools.** The tuner used to hand each candidate to a worker
> process, and the campaign inside that worker then asked for a pool of its own - N x N
> processes competing for N cores, each of them importing numba from scratch. On Linux
> that made tuning about twice as slow as it needed to be; on Windows and macOS, where
> a new process re-imports everything instead of forking, the whole run collapsed into
> process startup and looked like it had hung. The campaign inside a tuning worker now
> runs single-process, and progress is reported **per candidate** with an elapsed time
> and an estimate of what is left, so a slow run can be told apart from a stuck one.
> Stop is honoured per candidate too, not per generation.

Three things keep it honest and affordable:

* **Common random numbers** - every candidate flies the identical seed list over the
  identical entry states, so a difference between two gain sets is a difference
  between the gain sets, not sampling noise.
* **The ignition altitudes are solved once.** They depend on the vehicle and the entry
  state, never on the gains, and they cost more than the flights do.
* **The score is not raw success.** Success on this vehicle is dominated by the
  propulsive |vz| gate, which the gains barely move, so a success-only objective is
  nearly flat and the search wanders. The cost is the miss fraction plus a bounded
  margin penalty on all four gates, which keeps the gradient where the gains act.

**Scheduling.** Both actuators are already dynamically inverted, so the loop gain is
nominally independent of throttle and airspeed. What inversion cannot undo is the
authority limit - at 12 N of clamped thrust the nozzle makes a tenth of the torque it
makes at 120 N - so the demanded bandwidth is additionally scaled by
`(T_real/100 N)**sched_tvc` for the nozzle and `(q/700 Pa)**sched_fin` for the fins,
with the exponents left for the tuner to find. It found them clearly non-zero:

| | fitted | meaning |
|---|---|---|
| `wn` / `zeta` (TVC) | 5.93 / 0.72 | slower and lighter than the guessed 9.0 / 1.0 |
| `sched_tvc` | **+0.33** | gentle at low clamp, aggressive at full thrust |
| `wn_fin` / `zeta_fin` | 6.54 / 1.59 | heavily damped - the fins fly the free fall |
| `sched_fin` | +0.02 | flat: the fin loop wants no schedule at all |
| `roll_gain` | 1.86 | close to the hand-set 1.5 |

What it bought, on the full 5400-flight campaign:

| | guessed gains | **tuned** |
|---|---|---|
| success | 44.9 % | **45.4 %** |
| tilt gate | 98.8 % (p95 7.3 deg) | **100.0 %** (p95 5.6 deg) |
| rate gate | 99.3 % (p95 46 deg/s) | **100.0 %** (p95 **7.3** deg/s) |
| \|vh\| gate | 87.2 % | 89.7 % |
| **dV spent on steering** | 0.37 m/s | **0.13 m/s** |

Success moves by half a point, which is honest: it is capped by the thrust scatter and
the igniter spread, and no gain set touches either. But the attitude channels stop
costing anything at all - every flight now lands inside the tilt and rate gates, the
touchdown rate drops by a factor of six, and the burn gives away a third as much of its
thrust to steering. Success once again equals the |vz| gate exactly: the controller is
no longer part of the problem.

### What the gates cost, and the one guidance change they forced

The gates moved from |vz| < 3 / |vh| < 0.75 / tilt < 10 / rate < 60 to
**|vz| < 4 / |vh| < 0.5 / tilt < 4 / rate < 30**. Scoring the *same* 5400 flights both
ways separates the requirement change from everything else:

| | old gates | new gates, same controller |
|---|---|---|
| success | 74.0 % | **54.1 %** |
| \|vz\| | 74.0 % | 77.9 % *(4 m/s is easier)* |
| \|vh\| | 94.0 % | 88.8 % |
| tilt | 100.0 % | **66.9 %** |
| rate | 100.0 % | 100.0 % *(p95 is 6.6 deg/s - 30 was never in danger)* |

The rate gate was free and the vertical gate got easier; **the whole cost is tilt**.
And the cause was sitting in the guidance law: the tilt cone the vehicle is allowed to
command is `1.5 deg/m * h + TILT_MIN`, and `TILT_MIN` was **4 deg** - exactly the new
gate. The guidance was authorised to arrive on the limit, so of course it sometimes
did.

Lowering that floor is the fix, and it is a real trade rather than a free win - a
tighter cone protects the tilt gate and starves the horizontal channel:

| tilt cone at the pad | success | tilt gate | p95 tilt | \|vh\| gate |
|---|---|---|---|---|
| 4.0 deg (as it was) | 62.9 % | 76.7 % | 5.16 deg | 89.5 % |
| 2.5 deg | 75.7 % | 90.3 % | 4.54 deg | 89.2 % |
| **1.5 deg** (now) | 75.6 % | 95.1 % | **3.99 deg** | 87.3 % |
| 0.8 deg | 72.5 % | 97.5 % | 3.58 deg | 84.0 % |

1.5 deg is chosen over 2.5 not for its mean but for its margin: at 2.5 deg the p95 tilt
is 4.54 deg, i.e. the 95th percentile sits *outside* a 4 deg gate. `--tilt-min`,
`--tilt-slope` and `--tilt-cap` are all settable.

**After re-tuning the gains for the new gates: 75.0 % [73.8 - 76.2]** - back above where
it was under the old, looser set, with tilt passing 88.7 % and the rate gate untouched
at 100 %. The tuner's cost normalises each gate by its own limit, so tightening a gate
automatically buys that channel more attention.

### The fin servo: a BMS-117WV+, and why it changes nothing

> **Update, December 2026.** The servo is not 1:1: it drives the fin through a 1.90:1
> four-bar linkage (12.1 / 31.8 / 23.0 mm), so end stop to end stop is 59 deg of shaft,
> 0.06 s unloaded, and the model now uses **0.10 s**. The table below, where 0.09 s
> and 0.05 s land the same, is why nothing else moved. The geometry and the equation are in
> `docs/KINEMATIKA_SERV.md` of Daidalos_Landing_Rocket_Code.

Each fin is driven by a **Blue Bird BMS-117WV+**: a coreless micro servo quoted at
**0.06 s/60 deg at 7.4 V** (0.05 s at 8.4 V) and 5.5-7.1 kg.cm, no load. Driven 1:1,
the +/-15 deg of fin travel is 30 deg of shaft, so end stop to end stop is **0.03 s**
unloaded. The model uses **0.05 s**, which is that with a generous derate for hinge
moment, linkage slop and the fact that the manufacturer measures unloaded. That is
still nearly twice the 0.09 s the earlier placeholder assumed.

Measured over the same 16200 flights, common random numbers, nothing else touched:

| fin travel, end to end | success |
|---|---|
| 0.09 s (old placeholder) | 74.88 % [74.2 - 75.5] |
| 0.05 s (BMS-117WV+) | 74.90 % [74.2 - 75.6] |

**A difference of 0.01 points - i.e. none at all.** That is the expected answer, not a
disappointing one: the fin loop runs at 8.94 rad/s, about 1.4 Hz, and asks for a few
degrees of deflection at a time. A 0.09 s servo already slews a 3 deg step in 9 ms,
an order of magnitude inside the loop's own time constant, so the actuator was never
the limiting element. The BMS-117WV+ is the right part for other reasons - it has the
torque to hold a fin against 40 m/s of dynamic pressure without deflecting under load,
which the model assumes and a weaker servo would not deliver - but the pay-off is
holding the commanded angle, not reaching it faster.

### What the igniter delay spread costs (0 - 600 ms)

The igniter fires, and some time later thrust appears. That time is drawn
`U(0, spread)` and the vehicle **cannot know its own draw in advance**. Against it the
guidance has exactly one lever: the **pad**, the extra altitude it adds to `h_cmd` so
that even the slowest igniter still lights above the altitude the plan needs
(section 3 of the algorithm). The pad is a ground-tuned constant in the firmware.

Sweeping the spread with the pad **frozen at 300 ms**, and again with the pad
**re-tuned for each spread** (16200 flights per point in the first series, 8100 in the
second, common random numbers throughout):

| spread | pad frozen at 300 ms | pad re-tuned | best pad |
|---|---|---|---|
| 0 ms | 76.6 % | **77.9 %** | 200 ms |
| 100 ms | 76.0 % | **76.5 %** | 200 ms |
| 200 ms | 76.1 % | **76.1 %** | 300 ms |
| 300 ms | 74.9 % | **75.8 %** | 400 ms |
| 400 ms | 62.0 % | **75.3 %** | 400 ms |
| 500 ms | 49.3 % | **72.8 %** | 500 ms |
| 600 ms | 41.2 % | **64.7 %** | 600 ms |

![igniter delay sweep](figures/ignition_delay_sweep.png)

Three things fall out of this.

**1. The spread itself is cheap; the pad being wrong is ruinous.** Going from a perfect
igniter to a 300 ms spread costs **2 points** (77.9 -> 75.8) if the pad is set for it.
Leaving the pad at 300 ms while the real spread is 600 ms costs **36 points**
(77.9 -> 41.2). The dangerous quantity is not the scatter, it is the **mismatch between
the scatter and what the firmware assumed**.

**2. The failure is one-sided, and it is always the vertical gate.** At 600 ms with a
300 ms pad the |vz| gate collapses to 42.7 % and p95 touchdown speed is 32.7 m/s - the
long draws light so late that the vehicle is simply still falling when it arrives. The
tilt gate barely moves (76 %), because attitude was never the problem. Under-padding
kills; over-padding merely wastes impulse holding the vehicle up, which is why the
re-tuned curve is nearly flat out to 400 ms and the optimum pad sits about **100 ms
above the spread** with another 100-200 ms of flat ground past it.

**3. Beyond ~400 ms the pad stops being able to buy the loss back.** The usable
ignition band `h_max - h_min` is only about 14 m; a 600 ms spread is ~26 m of fall, so
no single `h_cmd` can cover every draw, and the last 13 points (77.9 -> 64.7) are
structural. This is the same impulse limit as everywhere else in this project: there is
not enough motor to absorb an ignition that arrives late.

**For the flight computer**, in order of value: (a) *measure* your igniter spread on the
bench and set the pad to that plus 100 ms - `default_delay_pad()` in `tvc_sim.py` does
exactly this and is what the sim now uses by default; (b) if you can shrink the spread,
the first 300 ms are almost free to give up, so spend the effort on the pad instead;
(c) never let the real spread exceed the pad - if you are unsure, pad high, since the
curve is flat above the optimum and a cliff below it.

### What the flight computer is allowed to know

The controller used to read the *true* thrust out of the plant for its dynamic
inversion and its terminal law - a small cheat, but a cheat. It now estimates it the
way hardware would, from a body-axial accelerometer:

```
T_measured = a_axial * m - (aerodynamic axial force, which the computer models)
t_scale   += (clamp(T_measured / (T_table(t) * clamp_setting), 0.6, 1.4) - t_scale)
             * dt / 0.25 s          // and t_scale is clamped to [0.7, 1.3]
```

One filtered scalar, a handful of flops, and it feeds the planner what the motor is
really doing instead of what the catalogue says. `--no-thrust-estimator` flies the
tabulated curve instead.

**It is worth about ten points** - 90.4 % [89.3-91.4] with it against 79.8 %
[78.3-81.2] without, on 3000 flights each across 140-180 m. That makes it the single
most valuable thing the flight computer knows, which is what you would expect for a
vehicle whose whole problem is a +/-15 % motor: knowing the grain is running weak two
tenths of a second after ignition is worth far more than discovering it from the
trajectory a second later.

> This number used to read the other way round - "it buys nothing", 61.1 % against
> 62.9 % - and that was a **bug, not a finding**. `project_vz`, the forward simulation
> the clamp planner solves, took `t_scale` as an argument and then integrated the
> tabulated thrust curve without ever multiplying by it. The estimator ran, the
> filter converged, the number was correct, and the one consumer it was written for
> threw it away. It only ever reached the gain scheduling. If a carefully measured
> A/B says a good idea is worthless, check that the idea is actually connected.

The estimator stays on by default, as it did before - it is what the real vehicle will
have to do, and the model should not fly on information the hardware cannot get.

### The vehicle is impulse-limited, and here is the measurement

Four independent attempts to improve the guidance all came back flat, which is itself
the finding. Splitting 1800 flights by how the motor performed and how high it lit:

| | ignited high | ignited low |
|---|---|---|
| **strong motor** (above-nominal impulse) | 84.3 % | 82.0 % |
| **weak motor** (below-nominal impulse) | 38.1 % | 38.8 % |

Read across: the ignition altitude is worth **two points**. Read down: the motor is
worth **forty-four**. The +/-15 % instantaneous scatter, correlated over 0.7 s and
integrated over a 2.6 s burn, comes out as about +/-4 % of delivered impulse - which
is +/-3 m/s of dV against a margin of about 2. The igniter spread, which used to look
like the villain, is no longer the binding constraint at all.

That is why every one of these came back inside its confidence interval:

| change | result |
|---|---|
| accelerometer thrust estimate feeding the planner | 61.1 % vs 62.9 % - no change |
| sizing the ignition altitude on a de-rated motor (-5 %, -10 %) | 62.9 %, 63.4 % vs 61.5 % - inside noise |
| planner aiming for -1.0 / -1.5 / -2.0 m/s instead of -0.5 | 61.1 / 60.0 / 51.9 % - no gain, then worse |
| igniting lower or higher within the feasible band | two points |

**The control law is at its ceiling on this airframe.** What is left is propulsion:
more impulse, a tighter motor, or a lower entry speed. That is a vehicle decision, not
a guidance one, and no amount of gain tuning will substitute for it.

### Reading the numbers: a 40-flight cell is worth +/-14 points

The by-altitude table used to wander - 160 m worse than 180 m, and so on - which
looks like physics and is not. Two things were wrong with how it was measured, and
both are now fixed:

* **Every cell flew the same seed list.** Common random numbers are right for
  comparing two *configurations*, but using one list for every *cell* means
  neighbouring release altitudes fail on the identical igniter draws, so the whole
  curve moves together and wanders. Seeds are now offset per cell: a given cell and
  run index still gets the same seed in every configuration (the comparison stays
  exact) while the cells are independent of each other.
* **No confidence intervals.** 28 successes out of 40 is 70 %, and its 95 % interval
  is **[55 %, 82 %]**. The report now prints the interval next to every rate, with a
  line saying in as many words that a wiggle inside the brackets is sampling.

Measured properly, the trend is exactly what it should be. Same vehicle, vx = 0,
1000 flights per altitude instead of 40:

| release | 140 | 150 | 160 | 170 | 180 |
|---|---|---|---|---|---|
| success, **40 flights** | 52.5 | 75.0 | 65.0 | 60.0 | 60.0 |
| success, **1000 flights** | 66.5 | 72.8 | 69.3 | 66.0 | **63.4** |
| mean touchdown speed | 2.53 | 2.72 | 2.95 | 3.13 | **3.40 m/s** |

Monotone from 150 m up, and the mean touchdown speed rises monotonically the whole
way: a higher release means more speed at the ignition altitude and less margin. The
"180 m beats 160 m" was a 40-flight artefact.

(The dip at 140 m is real and is the other end of the same trade: from that low a
release the vehicle arrives slowly enough that it over-brakes and floats, and the
plan has to spoil a lot of a grain it cannot save.)

### ... and a 4000-flight cell can still be nonsense, if the PLAN is noisy

Sampling was not the whole story. Cranking the flights per cell up and finding the
map *still* jagged - 53 %, 34 %, 80 % between neighbouring entry states - means the
noise is not in the flights, it is in the number they all share: the **commanded
ignition altitude**, solved once per cell.

`find_ignition` looks for the band of altitudes from which the landing still closes,
by testing `project_rh(h) >= -2.3 m/s` on a scan of altitudes. That is a THRESHOLD on
a simulated number, and the simulated number was not converged. Its inner planner
integrated at 30 ms, which left it

* **0.18 m/s pessimistic**, and
* **rough to +/-0.09 m/s** between ignition altitudes only 0.5 m apart - pure
  integration noise, not physics.

For the default vehicle that does not matter: with the D9 the projection sits at
-2.16 m/s over a 21 m span, comfortably clear of the -2.3 m/s test, so the band is
found cleanly and the map is smooth. Take the booster away and the whole curve slides
down INTO the noise band, and then whether a given altitude counts as "usable" is
decided by integration error. The band would be found at one release altitude and
missed 10 m higher, at random:

| no D9, vx = 0 | 140 m | 150 m | 160 m | 170 m | 180 m |
|---|---|---|---|---|---|
| commanded ignition, before | 46.1 | **42.8** | 45.4 | **62.4** | 58.3 m |
| commanded ignition, after | 51.9 | 55.4 | 56.3 | 56.6 | 58.1 m |

And when the scan found nothing feasible at all, the fallback silently **dropped the
igniter pad**: the command went out at the one altitude that still worked, the
igniter then took its 0-300 ms, and every flight lit below the only point that had a
chance. That is the 20 % cell in the table below.

Three lines of fix: integrate the pre-flight projection at 10 ms inside and 5 ms
outside (0.009 m/s of bias, 0.015 m/s of roughness, 3.5x the cost - and it is paid
once per entry state, never per flight), refine the fallback peak properly instead of
taking the best coarse sample, and **always apply the pad**.

| 600 flights, vx = 0 | before | after |
|---|---|---|
| no D9, 150 m | 20.5 % | **80.0 %** |
| no D9, 170 m | 73.7 % | 70.5 % |
| no D9 + 1.15x thrust, 150 m | 26.2 % | **86.2 %** |
| no D9 + 1.15x thrust, 170 m | 80.3 % | **82.8 %** |
| D9, 150 m (the default) | 80.8 % | 81.5 % |

Note the second row of that table before the fix: **more impulse made the vehicle
worse**, and a lower release was worse than a higher one. Whenever a simulation says
something that backwards, the number it is saying it about is usually not the
physics - it is a threshold sitting inside somebody's numerical noise.

### The map was also not symmetric in +/-vx, and it should have been

Same story, different mechanism. A -7 m/s entry scored 62.7 % against 69.7 % at
+7 m/s - seven points, on a vehicle that is mirror-symmetric about its own axis.

The cause was a missing DISPERSION, not a bug in the physics. The airframe left the
release point at a fixed roll orientation every single flight, so the D9 - bolted on
at a body-fixed azimuth and canted 15 deg - always pushed the same way relative to
the entry velocity. Entries moving *with* that push were harder than entries moving
against it. The roll RATE was dispersed; the roll ANGLE was not.

Drawing the initial roll phase from U(0, 2*pi) costs one random number and makes the
grid symmetric, as it has to be:

| h0 = 160 m, 600 flights each | -7 | -5 | -3 | 0 | +3 | +5 | +7 |
|---|---|---|---|---|---|---|---|
| before | 62.7 | 68.2 | 77.2 | 78.5 | 78.3 | 77.0 | 69.7 |
| after | 75.7 | 83.2 | 90.5 | 90.3 | 90.3 | 83.7 | 74.2 |

(all +vx 84.9 % against all -vx 85.2 % - a third of a point apart, which is what
symmetry looks like when it is measured on 4200 flights a side.)

### The lidar only sees the ground at 7 m - and that turned out to be a gift

Until a lidar has ground return, altitude comes from a barometer and a double
integration, and it carries a **bias**: a pressure offset, a launch-site elevation
that was never quite right, drift. The vehicle flies the whole descent on that
number. Then the lidar acquires - around 7 m on a small unit - and the truth arrives
all at once, as a step in what the computer believes its altitude to be, with about a
second of flight left. `--alt-bias` sets the bias, `--lidar-acq` the altitude it is
corrected at, and everything the flight computer decides now reads a *believed*
altitude while the physics reads the true one.

Handled naively - trust the altimeter, take the step when it comes - a +/-1 m bias
costs **4.2 points** (90.5 % -> 86.3 %, 9600 flights each). But the average hides
what is actually going on:

| +/-1 m bias, by which way it is wrong | success |
|---|---|
| believes it is LOW, so lights high | 96.9 % |
| within half a metre | 91.6 % |
| believes it is HIGH, so lights low | **65.3 %** |

All of the cost is in one direction, and it is the same asymmetry the igniter delay
has: **igniting high is recoverable by throttling down, igniting low is not.**

The obvious fix is the wrong one. Padding the ignition ALTITUDE for the bias, exactly
as the igniter pad does for the delay, buys nothing at all - 86.1 % against 86.3 %,
and the 65 % group stays at 65.8 %. That is worth understanding: the bias is not a
one-off error at the ignition point, it is in **every plan the vehicle solves for the
whole burn**. Moving where it lights does not fix what it does afterwards.

What works is to bias the altitude the guidance *plans from*: "assume you may be
`alt_pad` metres LOWER than you read, until the lidar settles it". The vehicle then
brakes as though the ground were a metre closer, all the way down, and the margin is
dropped the instant the lidar acquires:

| +/-1 m bias, 9600 flights each | success | p95 \|vz\| | burnout |
|---|---|---|---|
| no margin | 86.3 % | 6.97 m/s | 0.3 % |
| margin 0.5 m | 94.0 % | 4.58 m/s | 0.7 % |
| **margin 1.0 m** | **97.0 %** | 3.37 m/s | 1.4 % |
| margin 1.5 m | 97.2 % | 3.56 m/s | 3.1 % |
| margin 2.0 m | 94.6 % | 4.06 m/s | 7.2 % |

**And it is worth more than the bias ever cost.** With a perfect altimeter and the
same 1 m margin the vehicle scores **98.7 %** against 90.5 % without it. The margin
is not really compensating for the lidar at all - it is using headroom the planner
was leaving on the table. The plan aims to arrive at the pad at 0.5 m/s; the landing
gear will take **4 m/s**. Aiming to be nearly stopped a metre up instead, and letting
the terminal law fly the last metre at ~2 m/s, spends a little of that headroom and
buys a great deal of robustness against everything else: p95 touchdown speed falls
from 5.9 to 3.0 m/s.

Three things follow, and the third is a hardware decision:

* **Take the step raw.** Easing the correction in over a time constant is measurably
  worse - 85.3 % at 0.2 s and 84.7 % at 0.5 s against 86.3 % for a clean step. The
  10 Hz replan absorbs a step in its own state without complaint; what it cannot use
  is an altitude it knows to be stale.
* **The margin must be dropped at acquisition.** Left in - a lidar that never
  acquires - the same configuration collapses to 51.9 % with 55.8 % burning out,
  because the vehicle hovers waiting for a ground that is already under it.
* **Buy range.** Acquiring at 15 m instead of 7 m is worth 3 points on its own
  (89.4 % against 86.3 %, naive handling). The longer the lidar sees, the less of the
  descent is flown on a guess.

A caveat worth stating plainly: the margin's value comes from the gap between what
the plan aims for and what the gear survives. It is sized against `--gate-vz`. Fit a
landing gear that only takes 1 m/s and the 1 m margin becomes a liability - re-run the
sweep above before trusting it.

### Things that were checked and turned out NOT to be the problem

Written down because a negative result is worth as much as a positive one:

* **Planner vs plant.** With every dispersion off, the clamp planner predicts a
  touchdown of -1.9 m/s and the plant delivers -1.2 to -1.9 m/s. The models agree to
  under a metre per second, and the residual is in the safe direction. This check is
  now part of `--verify`, because the one time they *did* disagree it cost 18 points.
* **D9 timing.** The pre-flight ignition search assumes the booster is lit at thrust
  onset; in flight the rule lights it, on this vehicle, within 0.05 s of onset in
  every flight. No inconsistency.
* **A planning margin on the thrust scatter.** The failures are "lit too low for a
  motor that then came in 15 % weak", so sizing the ignition altitude on a de-rated
  motor should help. Measured on 1500 flights per setting: nominal 61.5 %
  [59.0-63.9], -5 % 62.9 % [60.4-65.3], -10 % 63.4 % [60.9-65.8]. The intervals
  overlap; the effect is one to two points at most and it is **not** shipped as a
  default on that evidence.
* **Guidance sign and fin-only attitude control**, both now asserted in `--verify`:
  with +6 m/s of drift the commanded thrust direction is (-0.098, 0, +0.995) - tilted
  *against* the drift - and with the motor unlit the fins alone take the weathercock
  transient from 34 deg down to 4 deg by ignition.

### Why isn't the |vh| gate 100 %? It is.

89.7 % looked like a horizontal-control limit. It is not - it is the vertical failures
being counted twice. Conditioning on the flights that survived the |vz| gate, i.e. the
ones where the horizontal correction actually ran to touchdown:

| | all 5400 flights | the 2453 that survived \|vz\| |
|---|---|---|
| \|vh\| < 0.75 m/s | 89.7 % | **100.0 %** |
| p95 \|vh\| | 1.03 m/s | **0.28 m/s** |
| tilt < 10 deg | 100.0 % | 100.0 % |
| rate < 60 deg/s | 100.0 % | 100.0 % |

And it is 100 % in **every** entry-drift cell, not just on average:

| entry vx | -7 | -5 | -3 | 0 | +3 | +5 | +7 |
|---|---|---|---|---|---|---|---|
| \|vh\| gate, all flights | 70.8 | 83.1 | 98.9 | 100 | 100 | 86.9 | 74.4 |
| \|vh\| gate, \|vz\| survivors | **100** | **100** | **100** | **100** | **100** | **100** | **100** |
| mean \|vh\| of survivors [m/s] | 0.22 | 0.18 | 0.17 | 0.16 | 0.14 | 0.17 | 0.18 |

The reason is timing, not authority. The lateral law is `a = -v_h/t_go`, which is
asymptotic: it converges over the last second or so of the burn, and the fins only
firm it up as dynamic pressure allows. A flight that runs out of grain at 12 m and
arrives at the ground a second and a half early is scored on a correction that was
still in progress - so its 1.5 m/s of leftover drift is a *symptom of the propulsive
failure*, not an independent one. Nothing is wrong with the horizontal channel: give it
the flight it was designed for and it lands inside a third of its gate.

The report and the GUI now print both readings, because only the conditional one says
anything about the controller.

### Do the fins save the motor from steering with its own thrust?

Yes, and it is measurable - it is just a small term on this vehicle. The steering loss
`dV = integral T(1 - u_z)/m dt` is what the burn gives away by not pointing straight up:

| | dV spent on steering | \|vh\| gate | p95 \|vh\| |
|---|---|---|---|
| with fins | **0.37 m/s** | 87.2 % | 1.07 m/s |
| without fins | 0.57 m/s | 75.2 % | 1.45 m/s |

The fins carry the attitude work the gimbal would otherwise have to do, and the
horizontal channel lands twice as tightly. But against ~70 m/s of usable dV, half a
metre per second of steering loss was never the thing standing between this vehicle
and a landing - the thrust scatter is.

### Aerodynamic drift nulling: implemented, measured, does not pay

The obvious next step is to kill the sideways velocity **before** ignition with the
airframe's own normal force - free, no propellant. It is implemented
(`--fin-drift-null`) and it is off by default, because it does not work here:

* entry drift at ignition, 160 m release with vx = +7 m/s: **6.2 m/s with it, 6.2 m/s
  without**. All of that reduction is plain drag along the flight path.
* success on the coarse grid: 41.0 % with, 43.0 % without.

Two reasons, both structural. An all-moving fin has to spend the body's angle of attack
on cancelling its own crossflow before it can steer at all, so past ~10 deg of trim the
set saturates - asymmetrically, which puts the roll straight back (18 deg of commanded
tilt re-introduced 290 deg/s of spin). And the airframe is statically stable enough
that what the fins *can* hold is a few degrees, worth under 1 m/s^2 of side force,
most of which is spent damping the weathercock oscillation rather than accumulating in
one direction.

### The D9 is canted 15 degrees

The booster is not axial: it is canted 15 deg and aimed **through the CG**, so it makes
no moment, but 25.9 % of its thrust goes sideways and only 96.6 % of its impulse
upwards - and, being bolted to the airframe, that side force **rotates with the roll**.
The planner is handed the axial component only; the controller feeds the lateral one
forward, because the flight computer knows it lit the booster and knows which way the
airframe points, so the cant is a known input rather than a disturbance to be
discovered through the velocity error. Without that feedforward the cant costs 5 points
of \|vh\| and 4 of tilt; with it, most of that comes back.

The cant is not free even so - against an axially mounted D9, all else equal:

| | success | \|vz\| | \|vh\| | dV on steering |
|---|---|---|---|---|
| D9 canted 15 deg | 44.9 % | 46.5 | 87.2 | 0.37 m/s |
| D9 axial | 49.6 % | 49.6 | 91.3 | 0.25 m/s |

It costs about 4-5 points, and it costs them in the vertical channel: 3.4 % of the
booster's impulse never points up, and the main motor has to lean to cancel what does
go sideways. Both `--booster-cant` and `--booster-azimuth` are settable.

### The swinging motor ("tail wags dog")

The gimbal pivot is not at the centre of mass of what it swings: the 240 mm motor sits
~100 mm above the pivot and ~140 mm below it, so the swinging assembly's CG is ~2 cm on
the nozzle side. To swing it, the servo pushes on the airframe, and the airframe gets
the reaction. Per axis, small angles:

    I theta'' = -T L' delta  -  K delta''        K  = J_p + S L    (S = m l, + nozzle side)
                                                 L' = L + S / M

so delta -> theta has a pair of zeros on the imaginary axis at `w_twd = sqrt(T L' / K)`.
Below it the thrust wins; above it the reaction wins and the nozzle turns the vehicle
the WRONG way. If the rate loop still has gain there - and its D term rises with
frequency, and the dynamic inversion `s = (b x tau)/(T L)` raises it further at low
thrust, exactly where `w_twd` is lowest (12 N with the clamp shut: 29 rad/s) - the
feedback changes sign and the nozzle chatters. A slow servo hides this; a fast one
finds it.

**Plant.** `fly()` takes the nozzle's real acceleration from the servo model (rate and
acceleration limited, through the 2:1 linkage) and adds `tau = -K (b x s'')`, with
`s'' = cos(n) n'' - sin(n) n'^2` per gimbal axis, plus the moved CG in the thrust arm.
S and J_p are interpolated between loaded and empty on propellant burned. The report
prints the peak hinge torque (`J_p n'' + S a_axial sin n`) and the reaction on the
airframe.

**Controller.** Two mitigations, both mirrored bit for bit in the flight code
(`guidance.cpp`, fw 3.38):

* a 2nd-order **pre-filter** on the nozzle command (zeta 0.7), bandwidth
  `min(twd_wf_ratio * w_twd(T_est, K(burned)), twd_wf_max)`, recomputed every tick. It
  has no energy where the reaction wins, so the loop cannot close there with the wrong
  sign, and it limits the nozzle's acceleration, which shrinks the kick itself. ON by
  default (2.0 x, cap 150 rad/s);
* **momentum-consistent feedback** (`--twd-comp`): the loop is fed `w + (K/I)(b x s')`
  and `e - (K/I)(b x s)`, the angular momentum the thrust alone changes, so it sees a
  clean `T L/(I s^2)`. `s` must be the nozzle's REAL position, so it runs a servo model
  (`twd_servo_wn`) delayed by `twd_lag`; fed the command itself it forms a loop of its own
  and the linear analysis has it unstable at every thrust. Even with the servo model it
  adds no robustness to the filter, and with K over-estimated 2x it costs phase margin
  (26 -> 10 deg), so it is OFF.

Exact inversion (choosing `s` so that thrust + reaction torque = the wanted torque) is not
an option: it puts closed-loop poles at `+-j w_twd`, undamped.

**Linear analysis** - `twd_analysis.py`: the attitude loop exactly as the firmware runs it
(P angle -> P rate -> integrator, inversion, gain schedule), 2nd-order servo, delay,
pre-filter and reaction. Phase / gain margins per thrust, loaded and empty, and closed-loop
poles (Pade) for stability:

    python twd_analysis.py                                  # nothing / feedback / filter / both
    python twd_analysis.py --servo-wn 200 --lag 0.004       # fast servo, small delay
    python twd_analysis.py plot --thrust 12                 # Bode plot into figures/
    python twd_analysis.py measure --help                   # ground measurements -> numbers

Over a grid of 288 cases (servo 60 / 120 / 250 rad/s, delay 4 / 12.5 ms, K x1 / x2.5, two
gain sets, six thrusts, loaded / empty) the loop is unstable in 42 with nothing, 19 with the
feedback alone, and **0 with the pre-filter** (worst phase margin 26 deg, gain margin
4.1 dB; massless nozzle 36 deg / 5.6 dB).

**Campaigns** - 2700 flights each (135 entry states x 20), the whole imperfect world:
(run before the second audit was merged; after it, 810 flights each: massless nozzle
99.8 %, swinging motor + pre-filter 99.8 % - the same picture)

| run | servo | motor | mitigation | success | rate p95 | hinge torque peak | reaction p95 |
|---|---|---|---|---|---|---|---|
| S0 | slow (2000 deg/s2) | massless | - | 96.0 % | 12.1 deg/s | - | - |
| S1 | slow | estimate | none | 96.0 % | 12.0 | 5.9 N cm | 24 N cm |
| S2 | slow | estimate | pre-filter | 96.0 % | 12.3 | 5.8 N cm | 24 N cm |
| F0 | fast (30000 deg/s2) | massless | - | 95.4 % | 11.7 | - | - |
| F1 | fast | estimate | none | 95.5 % | 11.7 | 74 N cm | 363 N cm |
| F2 | fast | estimate | pre-filter | 95.6 % | 11.9 | 74 N cm | 363 N cm |
| F3 | fast | estimate | feedback | 95.9 % | 11.8 | 74 N cm | 363 N cm |
| F4 | fast | estimate | both | 95.3 % | 11.9 | 74 N cm | 363 N cm |
| H1 | fast | 2.5x heavier | none | 95.7 % | 12.9 | 185 N cm | 908 N cm |
| H2 | fast | 2.5x heavier | pre-filter | 95.5 % | 12.2 | 185 N cm | 907 N cm |
| H3 | fast | 2.5x heavier | pre-filter, K under-estimated 2x | 95.9 % | 12.0 | 186 N cm | - |

Every row is inside +/-0.7 points, i.e. sampling. With the gains fitted here
(`tvc_gains.json`, softer than the firmware's) the 3-D loop does not chatter even with
the heavy motor and the fast servo; the only hint is the rate p95 of the heavy motor
without the filter. The instability shows in the linear analysis and in the firmware's
host test (`guid_test`, firmware gains, a servo without an acceleration limit: a 3x heavy
motor without the filter chatters at 400 reversals/s, rate rms 19 deg/s; with it, 1.8
deg/s). So it is real, it depends on the servo and the gains, and the filter costs
nothing here - hence ON. The peak hinge torque and reaction are set by the servo's
acceleration limit, not by the filter: any sizeable move runs the servo at its maximum
acceleration for a moment, `J_p * eps_max` (heavy: 0.007 x 262 rad/s2 = 1.83 N m). Size
the servo for that, divided by the linkage ratio.

**Numbers.** Defaults are estimates (assembly 0.50 / 0.23 kg, CG 20 / 25 mm nozzle side,
J_p of a 240 x 38 mm cylinder): S 10.0 / 5.8 g m, J_p 28 / 14 kg cm2, K 98 / 55 kg cm2,
2.1 % of the vehicle's transverse MMOI. They are `--gim-s-full`, `--gim-s-empty`,
`--gim-j-full`, `--gim-j-empty` (and in the GUI with the environment); `--no-twd` is the
old massless nozzle. How to measure them - static moment on a kitchen scale, the motor as
a physical pendulum, a nozzle step on the hung vehicle as a check - is in the flight
code's `docs/TVC_GIMBAL_REAKCE.md` (Czech); `twd_analysis.py measure` does the sums and
prints the flags.

## The audit (October 2026): physics, control theory, algorithm

Everything was re-read line by line - plant, aerodynamics, actuators, guidance,
attitude loops, fin mixer, planner, estimator - and every suspicion was MEASURED
before anything was changed (5000 paired flights per variant on a 25-cell grid,
140-180 m x vx -7..+7; the full 16200-flight grid for the final numbers). Several
things that looked like improvements were measured and thrown out; they are listed
too, because a negative result is still a result.

### The one-line summary

| same imperfect world (wind <= 2 m/s, sensors, misalignment, lag) | success |
|---|---|
| controller and aerodynamics **before** the audit | **49.4 %** [48.0-50.8] |
| controller and aerodynamics **after** the audit | **95.9 %** [95.3-96.4] |
| after the audit, in a perfect world (`--perfect`) | 99.2 % [98.9-99.4] |

The old number - 97.4 % - was real, but it was the success rate in still air with a
flight computer that read the true state and a nozzle that pointed exactly where it
was told. Put the same controller into a world with any one of those imperfections
and it fell apart; the audit is mostly the story of why, and of the fixes.

### What was wrong

**1. The fins were counted twice.** The body's normal force sat 0.35 m aft of the CG,
described in the code as "the body-plus-fins average" - and the fins were then
modelled again, explicitly, on top. The two numbers cannot even be a whole-vehicle
pair: with this fin set, a body that made the WHOLE vehicle come out at CN_alpha 2.0
and 0.35 m would need a negative normal-force slope of its own. The modelled vehicle
had **4.1 calibres** of static margin; the geometry gives about **1.2** (the body's
lift belongs at the leading end, 0.60 m AHEAD of the CG, where slender-body theory
puts it; the fins at 0.50 m aft with Barrowman's interference factor 1.43). An
over-stable model is not a safe error here: it made the airframe weathercock three
times harder into any crosswind, and it hid everything below.

**2. Fin stall at 14 deg is a 2-D number.** NACA 0012 stalls there in a wind tunnel;
a fin of aspect ratio 0.8 (1.5 mirrored in the body) stalls far later - the
low-aspect-ratio data put it at 20-30 deg. The CFD stops at 10 deg, so this is still
an assumption; the default is now **22 deg** (`--fin-stall`). It matters: at 14 deg the
realistic vehicle loses 4 points (91.7 % against 95.9 %), because a marginally stable
airframe released into a crosswind starts at a large angle of attack and needs its
fins NOT to be stalled to recover.

**3. The mixer could command a fin past the stall.** The deflection was limited to
+/-15 deg of TRAVEL, but with a crossflow 15 deg of travel can be 25 deg of angle of
attack, where more command makes LESS force and the loop asking for it runs away.
Every fin command is now clipped to `stall - 1.5 deg` of angle of attack, as the brake
already was.

**4. During the free fall the fins could not stabilise anything.** The attitude loop
slept until 40 m above ignition, and the mixer cancelled each fin's crossflow angle of
attack (for the brake's roll neutrality). Cancelling the crossflow turns a fin into a
weathervane - it removes exactly the restoring force fins exist for. On the
over-stable model nobody noticed, because the body term carried the stability. On the
real geometry the vehicle tumbled: **3.6 %** success with the fins left asleep. They
now hold the body axis vertical for the whole free fall (`--fin-freefall vertical`;
`trim` - along the flight path - and `passive` were measured and are a little worse).

**5. The attitude loop had no integral.** A proportional loop answers a CONSTANT
torque - a 0.25 deg misaligned thrust line, wind on the body - with a constant
attitude error, `tau / (I wn^2)`, about a degree for 0.3 N m here; a degree of tilt is
0.5 m/s of drift over the burn, which is the whole horizontal gate. One misaligned
nozzle took the old controller from 96 % to 75 %. The nozzle loop now has an integral
(2 /s, clamped, perpendicular to the body axis, reset at ignition): **worth 26
points** in the realistic world (69.6 % without it).

**6. The thrust estimator subtracted the TRUE aerodynamic force** from the
accelerometer reading - something no sensor can measure separately - and ignored the
D9's 15 deg cant. It now subtracts the computer's own drag model, at its own density
and velocity estimate, and only the booster's axial share.

**7. The clamp planner counted on all of the thrust it estimated.** Nearly every
remaining vertical failure was a vehicle still burning when it arrived too fast. The
planner now holds back 3 % of the estimated thrust (`--plan-margin`): +1.3 points.
6 % and 10 % were measured and are worse - they stop the vehicle high and burn out.

### What was missing - each imperfection on its own, on the OLD controller

| added to the perfect world | success | what fails |
|---|---|---|
| nothing | 96.3 % | |
| wind <= 4 m/s + 0.5 m/s turbulence | **32.2 %** | horizontal gate |
| thrust misalignment 0.25 deg | **74.8 %** | horizontal gate |
| attitude-estimate error 0.5 deg | 94.0 % | horizontal |
| velocity-estimate error 0.15 m/s | 95.6 % | horizontal |
| 10 ms control lag | 95.9 % | |
| gyro bias 0.1 + noise 0.05 deg/s | 96.3 % | nothing |
| air density +/-3 % | 96.2 % | nothing |

The attitude and velocity errors are cheap alone and expensive together: their
error budgets add up against a 0.5 m/s gate. That part is NOT a controller problem -
the tilt error is unobservable from the IMU and the velocity error is what the
velocity is known to - it is the avionics spec, and it is an input.

### Tried, measured, and thrown out

* **A horizontal disturbance observer** (IMU specific force minus the modelled
  thrust, fed to the guidance): 69.2 % against 84.4 % without. An attitude-estimate
  error is invisible to it, and the nozzle-angle model adds noise of its own.
* **A higher navigation gain** (`a = -N v / t_go`, N = 2, 3) and a cap on N/t_go: worse
  or no better. The outer loop's bandwidth already runs into the attitude loop's in
  the last metre; asking for more makes the cascade ring.
* **A horizontal-velocity integral** in the guidance: much worse (36 %), it winds up
  on the large drift at ignition and overshoots.
* **A stronger attitude integral** (3-4 /s) destabilises the loop; 2 /s is the knee.
* **Tilt-aware planning** (the planner discounting the thrust by cos(tilt)): no effect.
* **Retro-propulsion drag loss** (`--plume-ct`): the jet leaves the leading end into
  the oncoming air and should kill most of the forebody drag at C_T = T/(qA) ~ 10.
  Modelled, it RAISES success by ~1.5 points - but only because the estimator then
  under-reads the thrust and the planner brakes harder, the same thing the 3 %
  margin does honestly. Off by default until there is data for its size.
* **Re-fitting the gains** on the new model: 96.5 % [96.2-96.7] against 96.3 % with
  the old set, inside the noise and with one gain on the edge of its box - kept the
  old ones.

### Wind is now the limit

| mean wind at 10 m (turbulence) | success |
|---|---|
| none | 98.0 % |
| <= 2 m/s (0.3) - the default | 95.9 % |
| <= 3 m/s (0.4) | 80.4 % |
| <= 4 m/s (0.5) | 61.9 % |
| <= 4 m/s, mean wind known before the flight | 61.1 % |

Above about 2.5 m/s the vehicle released with no airspeed starts BROADSIDE to the
relative wind, and a 1.2-calibre airframe with 64 cm^2 fins does not have the fin
authority to get its nose out of a high-angle-of-attack trim: it glides sideways at
up to 14 m/s and arrives at ignition with more drift than the burn can remove.
Knowing the wind does not help - it is an authority problem, not an information
problem. That is a vehicle-design finding: **bigger fins, more static margin, or a
release with some airspeed**, not a gain.

### What would make these numbers real

The three inputs everything above leans on, in order:
1. **The CP and CN_alpha of the real vehicle** - from OpenRocket or Barrowman by hand -
   so the body term (`--cn-alpha`, `--l-cp`) is the body and not a guess.
2. **CFD of the fin at 15, 20 and 25 deg** - where it really stalls (`--fin-stall`)
   decides both the airbrake and the crosswind recovery.
3. **The avionics' real attitude and velocity accuracy** during powered flight
   (`--att-sig`, `--vel-sig`) - the horizontal gate is spent almost entirely on them.

## The second audit (November 2026): TVC, clamp, and what the computer knows

A second line-by-line pass over the physics and the two control laws - the nozzle
(TVC) and the clamp. Every change was measured on 3240 paired flights (the full grid
x 24, common random numbers) before it was kept; the final number is the full
16200-flight campaign.

| same imperfect world, same vehicle | success |
|---|---|
| before this audit | 96.1 % |
| + clamp actuator that brakes, + no truth leaks (bug fixes, neutral) | 95.6 % |
| + booster side force steered as zero-effort velocity | 97.5 % |
| + on-board wind observer | 98.5 % |
| + planner forecasts the thrust scatter decaying to the table | 99.4 % |
| + terminal law knows the booster, descent cap 1.4 m/s | 99.5 % |
| + gains re-fitted on the corrected model | **99.7 %** |

(3240 flights each, +/-0.3 points; the 16200-flight figure is in *Results*.)

### What was wrong (bugs - fixed whether or not they paid)

**1. The clamp actuator had no brakes.** The model slewed at 12.8 /s towards the
command and only started decelerating (257 /s^2) once it had arrived - it needs 0.32
of its travel to stop. Every step the planner commanded overshot by 80-100 % of its
own size and rang for ~200 ms, and the thrust rang with it. The gimbal servos already
had the deceleration-aware law (`v = sqrt(2 a |e|)`); the clamp now has the same one,
and an end stop takes the rate out instead of letting it wind up. Overshoot is now
5 %. (`--verify` checks it.)

**2. The clamp law read the TRUE thrust.** `k_from_plan` in the plant was handed
`t_nom`, the dispersed thrust - the one number on the vehicle nothing on board can
measure. The terminal law divided by it. It now gets the table times the computer's
own accelerometer estimate. The booster feedforward had the same leak.

**3. "Wind known" corrected the body and not the fins.** With `--wind-known` the
body-moment feedforward used the air-relative velocity, but the fin mixer's
crossflow term still read the ground velocity. The two errors largely cancel when
both are wrong, so handing the computer the wind made it fly 4 points WORSE (91.4 %
against 95.6 %) - and the previous audit concluded from that that wind was "an
authority problem, not an information problem". It is an information problem: with
the mixer fixed, knowing the wind is worth +1.2 points and removes the whole class
of free-fall attitude losses.

**4. The terminal descent law ignored the booster.** It commanded `m a / T_main`
with 9 N of D9 thrust arriving on top, so the vehicle sank ~1.1 m/s slower than the
reference. Planner and plant agreed with each other, so nothing failed - the 2.5 m/s
cap was simply not what flew. The law now subtracts the booster's axial thrust and
the cap with a D9 burning is the 1.4 m/s that was actually being flown (median touchdown
2.0 -> 1.8 m/s); with the main motor alone it stays 2.5 m/s.

**5. Small ones.** The guidance's drag credit used the bare-body Cd where the planner
uses body + fins; the thrust estimator overwrote the variable the ignition gate reads;
stale comments on the fin servo.

Everything else in the physics was re-derived and holds: the axisymmetric Euler
equations and the gyroscopic decoupling, the gimbal moment and its inversion, the fin
force directions and the mixer signs, the slender-body and crossflow terms, the OU
processes, the mass and inertia histories, the touchdown sub-step, the 1-D model.

### What was added (improvements to the algorithm)

**A. The booster's side force is steered as zero-effort velocity.** The canted D9
pushes sideways with 0.86 m/s^2 for 2.2 s. The old law cancelled it with an
instantaneous tilt feedforward - but the guidance only sets a DIRECTION, so the
feedforward was scaled by (real thrust)/(requested thrust), 0.3x to 1.8x through the
burn, and it vanished in 250 ms when the D9 tailed off, a few tenths of a second
before touchdown. The remaining side impulse is known exactly (table x thrust
estimate x sin 15 deg, and the chord of the arc if the airframe is still rolling), so
the law now steers `v + dv_still_to_come` instead of `v`. Median |vh| 0.22 -> 0.16 m/s,
median touchdown tilt 1.9 -> 1.2 deg: **+2.5 points** (`--no-zev` for the old law).

**B. An on-board wind observer.** One flight in ninety lost its attitude in the free
fall: at 12 m/s of fall a 3 m/s wind is 15 deg of angle of attack the computer does
not know about, the fins are feathered into the wrong crossflow, and the clipped
fin command cannot out-vote the error. But the unexplained torque is
`(q/V) (l_cp A CN_a + n/2 arm S CL_a K) (b x d_wind)` and the gyros see it at once.
A Luenberger rate observer turns what its prediction cannot explain into a wind
estimate, within about a second of the fins waking up; the estimate is carried down
the burn on the 1/7 profile. **+1.0 point**, the 99th percentile of |vh| falls from
1.6 to 0.43 m/s, and it is insensitive to its two gains (`--no-wind-observer`).

**C. The planner forecasts the thrust.** The +/-15 % scatter wanders with a 0.7 s
correlation time, and the planner projected the scale it measured NOW all the way
to burnout. A strong first half second made it throw thrust away at the clamp
minimum; when the scatter swung to -10 % there was nothing left, and the vehicle
arrived at 8 m/s with the motor still burning. The projection now lets today's
deviation decay to the table (`--plan-thrust-tau`, 0 = the old behaviour):
**+0.9 point**, 99th-percentile |vz| 4.0 -> 3.3 m/s. 0.35, 0.7 and 1.5 s all work.

**D. Gains re-fitted.** The old set was fitted to the ringing clamp. On the corrected
model the tuner moves the nozzle loop to wn 8.2 / zeta 1.04 with the full thrust
schedule: p95 |vh| 0.35 -> 0.30 m/s, p95 tilt 2.3 -> 1.95 deg on seeds it never saw.

### Tried, measured, and thrown out

* **Dynamic inversion of the horizontal channel** (tilt whose sine is a_h m / T, with
  the body's lift subtracted): 59-93 % at every navigation gain tried. Early in the
  burn the clamped-down motor has less sideways authority than the body's own lift
  takes back, and the exact inversion spends the whole cone on it.
* **Fading the fin loop in with airspeed** (passive at low speed): 92-93 %. Holding
  vertical all the way down is what kills the drift.
* **More planner margin** (6, 9, 12 %): 97.7 / 92.7 / 82.1 % - it stops high and burns out.
* **N = 1.2 - 3 and a cap on N/t_go**, with the new law as well: still worse than N = 1.

### Main motor alone (no D9)

The vehicle is now expected to fly WITHOUT the booster, so this is the number that
matters: `python3 tvc_sim.py --delay-pad 0.3`

| 16200 flights, no booster | success |
|---|---|
| before this audit (3240-flight grid) | 95.3 % |
| after | **98.2 %** [98.0 - 98.4] |

|vz| < 4 m/s 98.3 % (p95 2.9 m/s), |vh| < 0.5 m/s 99.8 % (p95 0.31 m/s), tilt and rate
100 %. Full listing in `RESULTS_no_booster.txt`. Two settings are specific to it:

* **Terminal descent cap 2.5 m/s**, not the 1.4 m/s flown with a D9 burning. Without
  the booster's impulse a slow final approach burns out high: 2.0 m/s gives 94.1 %,
  1.4 m/s 93.6 %, 2.5 m/s 97.4 %. The code picks the cap by whether a D9 is lit.
* **Igniter pad 0.30 s** instead of the default 0.40 s: 98.2 % against 97.4 %
  (0.25 s: 95.6 %, 0.35 s: 98.0 %, 0.5 s: 96.0 %). The default rule was fitted with
  the booster on board.

Every remaining failure is vertical - there is no spare impulse without the D9.

### What is left

On the 16200-flight campaign the remaining failures are almost all vertical: an
early igniter, a motor that runs weak late, no impulse left. The single-run levers
left are operational - a measured wind before release (`--wind-known`), a tighter
igniter - or hardware: velocity and attitude estimates are still worth ~2 points
each (`--vel-sig 0`, `--att-sig 0`).

## Results (16200 flights, 135 entry states x 120)

> Run with one D9 on board (`--boosters 1`), which Daidalos does not fly.

![Landing success across the entry envelope](figures/fig1_success_envelope.png)

| | |
|---|---|
| success, all five gates | **99.8 %**  [95 % interval 99.7 - 99.8] |
| \|vz\| < 4 m/s | 99.8 % (p95 2.7 m/s) |
| \|vh\| < 0.5 m/s | 100.0 % (p95 0.30 m/s) |
| tilt < 4 deg | 100.0 % (p95 2.0 deg) |
| transverse rate < 30 deg/s | 100.0 % (p95 4.6 deg/s) |
| D9 lit | 100 % of flights |
| burnout before touchdown | 9.3 % (in the last decimetres, after a soft arrival) |
| dV spent on steering | 0.08 m/s (clamp waste 23.6 m/s) |

These are the numbers after *The second audit* (96.3 % before it; the full listing is
in `RESULTS.txt`). The paragraphs and per-altitude / per-speed tables below were
written for the 96.3 % campaign and describe its trends; the current breakdown is
99.0 - 100.0 % across release altitudes and 99.4 - 100.0 % across entry speeds.

**This is in an imperfect world** - wind up to 2 m/s, a flight computer that only
has estimates of its attitude and velocity, a 10 ms delay, a misaligned nozzle - see
*The audit* above. The previous 97.4 % was in still air with perfect knowledge; the
same vehicle and controller in a perfect world (`--perfect`) now make 99.2 % on the
25-cell comparison grid. The horizontal gate is where the imperfect world is paid
for: 97.7 % of the flights that survive the vertical gate pass it, against 99.6 %
before - most of the difference is the attitude- and velocity-estimate error budget.

The altitude bias is still modelled: the flight computer does not know its own
altitude to better than a metre until 7 m - see *The lidar only sees the ground at
7 m*.

Success by release altitude, with its 95 % interval on 1800 flights each - monotone, as
it should be, and the trend is only two intervals wide across the whole range:

| release [m] | 140 | 150 | 160 | 170 | 180 |
|---|---|---|---|---|---|
| success [%] | 96.4 | **97.8** | 96.3 | 95.6 | **95.3** |
| 95 % interval | 96-97 | 97-98 | 95-97 | 95-96 | 94-96 |

Success by horizontal entry speed is symmetric to within a point, which it has to be
for a vehicle that is mirror-symmetric about its own axis: 92.7 % at -7 m/s against
93.5 % at +7 m/s, rising to ~98 % inside +/-3 m/s.

> **Mass.** These are for the current default vehicle, **2.85 kg gross**. The tables
> further down that compare configurations (fins on/off, brake modes, the D9 cant, the
> gain fit) were measured at the previous 3.2 kg default; their *comparisons* stand -
> every row of each table flew the same vehicle - but their absolute percentages are
> for the heavier rocket. Re-run any of them with one command if you need the numbers
> for 2.85 kg.

> The jump from 45 % came from a **plant/planner inconsistency**, not from tuning: the
> projection assumed a terminal descent law that the plant was no longer flying, so the
> planner was solving for a vehicle that did not exist. Flying the same clamp law it
> solves for took burnout-before-touchdown from 30 % to 1 %.

> **And the jump from 76 % to 86 % came from three more of the same kind** - all found
> by chasing one complaint, "the success map looks random". None of them was in the
> physics; all three were in what the guidance was allowed to see:
>
> 1. The thrust estimate never reached the clamp planner (`project_vz` took `t_scale`
>    and ignored it). **+10 points**, and it turned a documented "this buys nothing"
>    into the most valuable signal on the vehicle.
> 2. The pre-flight ignition search tested a hard feasibility threshold against a
>    projection that was 0.18 m/s biased and +/-0.09 m/s rough. Harmless with the D9,
>    catastrophic without it - 20 % where it should be 80 % - and the source of the
>    "random" map. Converging the projection and never dropping the igniter pad fixed
>    it.
> 3. The airframe always left the release point at the same roll angle, so the canted
>    D9 always pushed the same way across the entry velocity. That alone made +vx and
>    -vx differ by seven points. The initial roll phase is now dispersed.

(with the tuned gains from `tvc_gains.json` - see *Fitting the gains* below)

**Success equals the vertical gate exactly.** With fin control the attitude
problem is essentially closed - tilt and rate pass on **every** flight and the roll the
vehicle arrived with is nulled every time - and what is left is propulsive. (With an
axially mounted D9 the number is ~4 points higher; the 15 deg cant is what costs it -
see below.)

Turning one thing off at a time (16 flights x 25 cells each, common random numbers):

| configuration | success | \|vz\| | \|vh\| | tilt | rate | p95 rate |
|---|---|---|---|---|---|---|
| fins + airbrake (default) | **46.2 %** | 46.2 | 86.8 | 99.8 | 99.8 | 39 deg/s |
| fins, brake deployed all flight | 46.2 % | 48.2 | 84.2 | 98.5 | 93.5 | 64 |
| fins, no airbrake | 45.0 % | 46.8 | 84.8 | 99.0 | 97.5 | 53 |
| **no fins at all** | **40.0 %** | 41.0 | 78.8 | 98.8 | 96.5 | 55 |
| fins, no D9 booster | 13.2 % | 13.2 | 42.0 | 99.8 | 99.0 | 7 |
| fins, no thrust scatter | **85.5 %** | 85.8 | 99.5 | 99.8 | 100.0 | 16 |

* **The fins are worth about 6 points** and they buy it in the vertical channel, not
  the attitude one: the airbrake takes energy out of the free fall before the motor
  ever lights.
* **The D9 is worth 33 points.** Without it the main motor alone cannot close this
  landing from 140-180 m at all - 13 %.
* **The +/-15 % thrust scatter is still the dominant term**, worth ~39 points on its
  own. It is what stands between this vehicle and a solved problem.

The band of usable ignition altitudes is about 14 m wide and the 300 ms igniter
spread is about 13.5 m of it, so no command altitude covers every delay. Sweeping the
commanded ignition altitude by hand at 150 m / vx = 0 put the optimum at **56-58 m**,
and the planner picks **56.6 m** by itself - the pre-flight logic is right, the
vehicle is short of margin.

![Where the vehicle arrives](figures/fig2_touchdown_dispersion.png)
![A single flight](figures/fig3_single_flight.png)
![Ignition and booster use](figures/fig4_ignition_and_booster.png)
![Which gate binds](figures/fig5_gates.png)

<a name="flight-algorithm"></a>

## The flight algorithm, step by step

*This section is written to be turned into flight-computer code. It says what the
vehicle decides, when it decides it, and with which numbers - the intuition first, the
formula second. Everything here is what `tvc_sim.py` actually flies; the constants are
its current values.*

### 0. The shape of it

The vehicle is released nose-down at 140-180 m, falls, lights a motor it cannot
throttle down (only spoil), and has to arrive under 3 m/s. Four things are being
decided continuously:

| decision | how often | what sets it |
|---|---|---|
| **where to point** (thrust direction) | 200 Hz | how fast it is falling and drifting |
| **nozzle angle** (2 servos) | 200 Hz | the gap between where it points and where it should |
| **fin angles** (4 servos) | 200 Hz | whatever the nozzle cannot do + roll + airbrake |
| **clamp setting** (how much thrust to spoil) | 10 Hz | a forward simulation of the rest of the flight |

Two decisions are one-shot: **when to light the main motor** and **whether to light the
D9**.

Three loop rates. 200 Hz for anything with a servo on the end of it, 10 Hz for the
clamp planner (it runs a forward simulation, so it is the expensive one), and the state
estimator as fast as the sensors allow. The simulation integrates its physics at 1 kHz;
that number is a simulation detail, not a firmware requirement.

### 1. What the flight computer has to know

| symbol | meaning | where it comes from |
|---|---|---|
| `h` | altitude above the pad [m] | fused baro + LiDAR. **Biased by up to a metre until the lidar acquires at 7 m**, and the guidance plans a metre low on purpose until it does - see *The lidar only sees the ground at 7 m* |
| `v = (vx, vy, vz)` | velocity in world axes [m/s], `vz` negative while falling | fused |
| `b` | unit vector along the thrust axis (points **up** out of the vehicle) | attitude estimate |
| `g_ref` | a second unit vector, fixed in the airframe, perpendicular to `b` | attitude estimate |
| `omega` | angular rate vector [rad/s] | gyro |
| `m` | current mass [kg] | start mass minus burnt propellant (from the motor table) |
| `T` | current real thrust [N] | motor table x clamp setting |
| `t_burn` | seconds since thrust onset | detected by the accelerometer |

**Why two attitude vectors and no Euler angles.** `b` alone says which way the vehicle
points but not which way round it is - and the four fins and two gimbal servos are
bolted to the airframe, so when it rolls, their axes roll with it. `g_ref` marks that
roll orientation. From the two of them:

```
u1 = normalise(g_ref - (g_ref . b) b)      // first servo/fin axis
u2 = b x u1                                 // second, perpendicular to both
```

`u1, u2` is the plane the nozzle deflects in and the plane the fins live in. A
quaternion or rotation matrix gives you all of this: `b` is one column, `g_ref` another.
No angle in the whole controller ever wraps, and there is no gimbal lock anywhere.

### 2. Phases

```
   RELEASE  ──►  FREE FALL  ──►  APPROACH  ──►  IGNITION  ──►  BURN  ──►  TERMINAL  ──► DOWN
                 fins = airbrake   (nothing     command sent   clamp planner  h < 3 m
                 + roll damper     changes -    (thrust comes  runs at 10 Hz  and slow
                 + hold vertical   kept as a    0-300 ms later)
                                   label)
```

**FREE FALL** - the fins (a) splay as airbrakes with what travel is left, (b) damp
roll, and (c) **hold the body axis vertical**. This used to be left to the airframe's
own static margin, with the attitude loop asleep - fine on a model that was counted
4 calibres stable, a tumble (3.6 % success) on the real ~1.2-calibre geometry, see *The
audit*. Holding vertical used to spin the vehicle up (340 deg/s) because hard,
unequal fin deflections roll it; with every fin kept below its stall angle of attack
it no longer does. The nozzle is parked at zero - with no
thrust behind it, it makes no torque anyway.

**APPROACH** - formerly where the attitude loop woke up, 40 m above the commanded
ignition altitude; with the fins flying the whole free fall it is no longer a separate
phase (`--fin-freefall asleep` brings the old behaviour back for comparison).

**IGNITION** - at `h <= h_cmd` the igniter fires. Thrust arrives 0-300 ms later; that
uncertainty is the single biggest thing this vehicle has to live with. The airbrake
stows so the full fin travel belongs to the controller.

**BURN** - the clamp planner takes over. The D9 rule is armed.

**TERMINAL** - the last few metres, under a narrow condition (below).

### 3. When to light the main motor

**This is computed on the ground, not in flight.** The search below is far too heavy
for 10 Hz, and it does not need to run in flight: it depends only on the release
altitude and the entry drift, both known before the flight. Compute a small table on a
PC - release altitude x horizontal speed -> `h_cmd` - and store it in the firmware.

Three numbers decide it:

1. **`h_min`, the floor.** The lowest altitude from which the vehicle can still stop at
   all. Found by simulating the landing from a range of altitudes and taking the lowest
   one that arrives softer than 2.3 m/s.
2. **The igniter pad.** Between "fire the igniter" and "thrust appears" the vehicle
   falls. Sized on the **worst case** delay, not the average, because the asymmetry is
   brutal: igniting too high is recoverable (throttle down), igniting too low is not
   recoverable at all.
   ```
   pad = |vz at h_min| * t_delay_max  +  0.5 * 9.81 * t_delay_max^2
   ```
   `t_delay_max` is the configurable **pad** (`--delay-pad`), not the spread itself.
   With `t_delay_max = 0.40 s` and ~44 m/s, that is about **18.4 m**.
3. **`h_max`, the ceiling.** The grain burns for its fixed 2.6 s whatever the clamp
   does, so igniting too high means burning out with altitude left and falling the rest
   of the way. Found the same way as `h_min`, from above.

```
h_cmd = min(h_min + pad, h_max)
```

On this vehicle the usable band `h_max - h_min` is about 14 m and the igniter spread is
13.5 m of it, so `h_cmd` usually lands on `h_max`. That is deliberate: when the spread
is wider than the band, putting the command at the **top** and letting the spread hang
down through it is what maximises the overlap. Anything lower throws away the
short-delay flights as well as the long-delay ones.

For the default vehicle the answer is **≈ 56 m** from a 150 m release, and a hand sweep
of the commanded altitude confirms the optimum is 56-58 m.

### 4. Where to point - the guidance law (200 Hz)

The question "which way should the thrust point" is answered as a **direction vector**,
never as two angles.

```
t_go   = clamp(2 * h / max(|vz|, 0.5), 0.25, inf)     // rough time left to the pad
a_req  = ( -vx / t_go + bias_x ,  -vy / t_go + bias_y ,  |vz| / t_go + 9.81 )
```

`bias_x, bias_y` is a known horizontal input fed forward - on this vehicle the side
force of the canted D9 once it is lit (section 9). It is where a wind-trim integrator
would also go; this simulation models no wind, so its gain is zero.

*In words:* `t_go` is how long the vehicle has left if it keeps decelerating at a
constant rate - `2h/|vz|` is exactly that. `-v/t_go` is the acceleration that kills the
current velocity in that time, and it is the minimum-effort answer for a
"arrive with zero velocity, land wherever" problem. The vertical term adds gravity,
which the thrust must carry before it does anything else.

**Credit the drag.** The air is already decelerating the vehicle, so asking thrust for
the whole job over-tilts and over-throttles:

```
drag = 0.5 * 1.225 * A * Cd * |v|^2
a_req += drag * v / (|v| * m)          // component-wise, all three axes
```

**Limit the tilt.** Tilting away from vertical costs vertical thrust
(`cos` of the tilt) - the one thing this vehicle cannot spare. So the horizontal part
is clamped into a cone that is wide up high and tight near the pad:

```
tilt_max = clamp(1.5 [deg/m] * h + 4 [deg], 0, 20 [deg])
if |a_req_horizontal| > tan(tilt_max) * a_req_vertical:  scale the horizontal part down
u = normalise(a_req)                     // THE COMMANDED THRUST DIRECTION
```

### 5. Nozzle angle - the attitude loop (200 Hz)

**Step 1 - how far off are we?** As a rotation vector, not an angle pair:

```
c     = b x u
angle = asin(min(|c|, 1))
if (b . u) < 0:  angle = pi - angle        // more than 90 deg off
e     = c * (angle / |c|)                  // length = the angle, direction = the axis
```

`e` points along the axis you must turn about, and its length is the angle. No wrap, no
gimbal lock, and because it is perpendicular to `b` by construction the loop can never
ask for a roll the nozzle cannot make.

**Step 2 - split off the roll.** The nozzle makes no torque about the body axis, so
feeding the roll rate into the loop asks for the impossible:

```
w_roll = omega . b
w_t    = omega - w_roll * b                // the part the nozzle can reach
```

**Step 3 - two nested proportional loops** (outer on angle, inner on rate), written
with the two numbers that mean something physically - bandwidth and damping:

```
wn_eff = wn * clamp( (T / 100 N) ^ sched_tvc , 0.35, 2.0 )    // see "scheduling"
k_th   = wn_eff / (2 * zeta)               // outer: angle -> rate command
k_rate = 2 * zeta * wn_eff                 // inner: rate error -> angular acceleration
i_e      += e * dt   (motor lit only; keep it perpendicular to b, |i_e| <= 0.05 rad s)
alpha_req = k_rate * (k_th * (e + ki * i_e) - w_t)        // ki = 2 /s
tau_req   = I_t * alpha_req
```

The integral is not optional. A misaligned nozzle or a CG off the axis is a constant
torque, and without it the loop holds a constant attitude error - about a degree here,
which is the whole horizontal gate. In the audit it was worth 26 points.

**Step 4 - cancel what the air is already doing.** The fins and body make a
weathercock torque; the controller knows it, so it subtracts it instead of discovering
it through the error:

```
tau_req -= q * A * CN_alpha * L_cp * (b x a_hat)      // a_hat = -v/|v|,  q = 0.5*rho*|v|^2
```

**Step 5 - cancel the spin coupling.** A spinning body responds at 90 degrees to where
it was pushed. For an axisymmetric body that cross term is exactly:

```
tau_req += (I_t - I_a) * w_roll * (b x w_t)
```

**Step 6 - dynamic inversion: torque -> nozzle angle.** This is the step that makes one
gain set valid across the whole burn. The torque a deflection produces is proportional
to thrust, and thrust runs from 120 N down to 12 N along the curve times a 0.1-1.0
clamp - a 100:1 sweep in loop gain if you map controller output straight to a servo
angle. Because the deflection vector `s` is perpendicular to `b`, the relation inverts
**exactly**:

```
s = (b x tau_req) / (T * L_gimbal)        // T = REAL post-clamp thrust, floor it at 8 N
servo1 = asin(clamp(s . u1, -0.999, 0.999)) * servo_ratio     // [deg]
servo2 = asin(clamp(s . u2, -0.999, 0.999)) * servo_ratio
```

Then clamp to +/-10 deg, round to the 0.15 deg command step, and - **while the motor is
unlit, command zero**: a gimbal with no thrust behind it only chatters.

### 6. Fin angles (200 Hz)

The fins do three jobs at once and the mixer keeps them separate:

```
delta_i = roll_term + A*cos(phi_i) + B*sin(phi_i) + crossflow_i  +  brake * (+1,-1,+1,-1)
          \________________ control ___________________________/    \___ pure drag ___/
```
`phi_i = i * 90 deg` is where fin *i* sits around the body.

**a) Steering - only what the nozzle could not do.** Compute the torque the nozzle will
actually deliver with the command from step 6 above, and hand the fins the remainder:

```
tau_gimbal = -L_gimbal * T * (b x s_commanded)        // zero while the motor is unlit
tau_fin    = tau_req - tau_gimbal
k_t = 2 * fin_arm * q * S_fin * CL_alpha_fin          // torque per radian of deflection
A = -(tau_fin . u1) / k_t         // NOTE THE MINUS: the fins are AFT of the CG, so for
B = -(tau_fin . u2) / k_t         // the same force they make the opposite torque
```

**b) Roll - the only actuator that can.** Rate damping towards zero, deliberately slow:

```
tau_roll = I_a * roll_gain * (0 - w_roll)
k_r = n_fins * roll_arm * q * S_fin * CL_alpha_fin
roll_term = clamp(tau_roll / k_r, -2 deg, +2 deg)
```
Why so gentle: the roll inertia is only ~0.004 kg m2, so **one degree of fin is worth
about 800 deg/s2**. A loop sized by how much authority there is, rather than by how
little inertia there is, asks for more than a 333 deg/s actuator can track and the roll
axis limit-cycles at hundreds of deg/s.

**c) Cancel each fin's own crossflow.** An all-moving fin's *angle of attack* is its
deflection **minus** the sideways airflow it already sees. Different fins see different
crossflow, so equal deflections are not equal angles:

```
n_i = b x r_i                        // r_i = the fin's spanwise direction
crossflow_i = degrees( (v . n_i) / max(-(v . b), 3 m/s) )
```
This is the same dynamic inversion the nozzle gets, done in the fin's own variable.
Without it the fins fight their own weathercock moment through the loop and end up in a
limit cycle with the gimbal.

**d) Airbrake.** Splayed alternately (+,-,+,-) the four fins cancel each other's lift
and roll torque and leave pure drag - **2.01x the vehicle's bare drag** (splay held 1.5 deg below the stall), deployed for
the whole free fall, stowed at ignition. Two rules matter:

* **control first, brake with what is left**, and
* **the brake magnitude is the same on all four fins** - take the tightest fin's
  remaining travel and give that much to all of them.

That second rule is not cosmetic. Squeezing each fin into whatever travel it happens to
have left makes their angles unequal again, and unequal angles on a splayed brake is a
roll torque: measured, 0.02 N m at 2 degrees of sideslip and 0.65 N m at 30. Equalised,
the residual is 0.005 N m.

**e) Never command a fin past the stall.** After a), b) and c), clip every fin's
*angle of attack* - not just its deflection - to `stall - 1.5 deg`:

```
a_i = delta_i - crossflow_i
delta_i = crossflow_i + clamp(a_i, -(stall - 1.5), +(stall - 1.5))
```
With a crossflow, 15 deg of travel can be 25 deg of angle of attack, where more
command gives LESS force and the loop that asked for it runs away.

**f) Authority gate and the free fall.** Below **8 m/s** of airspeed the fins do
nothing for control (the `1/q` in `k_t` runs away). During the free fall the fin
attitude loop holds the body axis **vertical** (its own gains, `wn_fin`, `zeta_fin`)
the whole way down - the fins, not the body, are what make this airframe stable, and
with the crossflow cancelled in c) they only stabilise anything if the loop is
flying them. The roll damper and the airbrake run the whole way down.

**g) Actuator.** +/-15 deg, 50 ms end stop to end stop = **600 deg/s**, rate-limited.

### 7. Scheduling: aggressiveness follows authority

Both actuators are already dynamically inverted, so the loop gain is nominally
independent of throttle and airspeed. What inversion cannot undo is the **authority
limit**: at 12 N of clamped thrust the nozzle can make one tenth of the torque it makes
at 120 N, and a loop demanding the same bandwidth simply saturates. So:

```
motor lit:    wn_eff = wn_tvc * clamp( (T_real / 100 N)  ^ sched_tvc, 0.35, 2.0 )
motor unlit:  wn_eff = wn_fin * clamp( (q / 700 Pa)      ^ sched_fin, 0.35, 2.0 )
```

The exponents were **fitted, not guessed** (see *Fitting the gains*), and they came out
clearly non-zero: `sched_tvc = +0.60`, `sched_fin = +0.47`. Gentle when the actuator is
weak, aggressive when it is strong.

### 8. How much thrust to spoil - the clamp planner (10 Hz)

**The plan is one number**: *the constant clamp level which, applied from now on, puts
me on the pad at 0.5 m/s.* Re-solved ten times a second, that one number is adaptive -
it comes down through the burn exactly as much as the flight so far turned out to need.

**The forward simulation.** One dimension, vertical only, from the current `h, vz` and
the current point on the motor curve to the ground, in ~20 ms steps:

```
loop until h <= 0:
    T_nom = motor_table(t)                        // the tabulated curve
    m     = dry + propellant_left(t)              // the clamp does NOT slow the grain
    k     = (t - t_plan < 0.30 s) ? k_candidate : k_max      // <-- see below
    if terminal_gate(h, vz, T_nom, m):  k = terminal_law(h, vz, m, T_nom)
    thrust = T_nom * k  (+ D9 if lit)
    a  = (thrust - 0.5*rho*A*Cd*vz*|vz|) / m - 9.81
    vz += a*dt ;  h += vz*dt ;  t += dt
return vz                                         // the touchdown speed it predicts
```

Note the **`PLAN_HOLD = 0.30 s`**: the candidate level is held only for 0.3 s and the
projection then assumes **full clamp** for the rest of the burn. That is what makes one
knob enough. The honest question at any instant is *"how much do I waste right now,
given that I can still use everything later"*; a family that assumed the level was held
to burnout cannot express "coast now, brake later" and burns too much too early.

**The startup gate.** The clamp is **held wide open from ignition until the motor
reaches 30 % of its peak tabulated thrust**, whatever the planner asks for. Two reasons,
both physical rather than numerical: a clamp already sitting in the flow when the grain
lights takes the whole startup spike for nothing, and there is no impulse worth diverting
while the motor is still coming up. The gate is driven by the *table* value, not the
dispersed one, so a scatter draw cannot rattle it open and shut, and it **latches** - it
never re-opens, so tail-off, where the thrust falls back through 30 % on the way down, is
left to the planner. The clamp actuator also starts the flight at full open rather than
at `k_min`, so it is already in that position when the motor lights.

**Solving it.** The predicted touchdown speed is **not monotone** in the clamp level -
too little thrust crashes, enough lands, and **too much stops the vehicle in mid-air
with a spent grain and drops it from there**. A plain bisection is therefore invalid; it
happily converges onto the over-braking branch. Instead:

1. scan 10 levels from `k_min` to `k_max`, evaluating the projection at each;
2. take the **first** crossing from below and bisect inside that bracket (10 steps);
3. if nothing reaches the target, ternary-search the **peak** and use that - the
   gentlest arrival available.

Taking the lowest level that meets the target is also the fuel-optimal choice and leaves
the most room for the replan a tenth of a second later.

**Cost:** about 20 projections x ~250 steps x ~15 flops = **under 100 kflop per solve**,
ten times a second. An RP2350 with its FPU does that in a fraction of a millisecond.

**Two step sizes, on purpose.** In flight the projection integrates at 20 ms, which is
what the flight computer can afford and is therefore part of the modelled avionics -
it costs the plan about 0.1 m/s of pessimism, which the 10 Hz replan absorbs. The
PRE-FLIGHT search that picks the ignition altitude runs on a PC, once per entry state,
and integrates at 10 ms inside / 5 ms outside, because its answer is fed to a hard
feasibility threshold where 0.1 m/s of integration error is not absorbed by anything -
see *a 4000-flight cell can still be nonsense* above.

**The terminal law** - the last few metres, and a *narrow* gate:

```
gate:  h < 3 m  AND  vz > -3 m/s  AND  T_nom > 1.6 * m * 9.81
vz_ref = -clamp( sqrt(2 * 8.0 * h), 0.8, 2.5 )        // slow down as the pad approaches
a_cmd  = min( 9.81 + 3.0 * (vz_ref - vz), 70 )
k      = clamp( m * a_cmd / T_nom, k_min, k_max )
```

The gate is the important part. A terminal law that engages on altitude alone takes over
while the vehicle is still doing 15 m/s and flies it into the ground with propellant
left; one that engages when the motor can no longer support the profile eases to 1 m/s
at 3 m, burns out up there and drops the rest. **Both failures were measured in this
simulation.** And the plant must fly exactly the law the projection assumes - when they
disagreed, burnout-before-touchdown was 30 % and success 45 %; making them the same law
took those to 1 % and 63 %.

### 9. When to light the D9

The booster is a one-way door: it cannot be throttled, stopped or relit. So the rule is
conservative and it is checked at every planner tick, once the ignition command has been
sent:

```
if (D9 available) and (not yet lit) and (best achievable projected touchdown < -1.5 m/s):
        light it
```

"Best achievable" is exactly the number the clamp solver already returns - the peak of
its search. In other words: **light the D9 the moment the plan says the main motor
cannot close this landing even at full thrust.** If that never happens, it is never
lit. In the default campaign it is lit on 100 % of flights, which says more about how
marginal the main motor is than about the rule.

The D9 is canted 15 deg through the CG: it makes no torque, but 26 % of its thrust goes
sideways and only 97 % of its impulse goes up. The flight computer knows it lit the
booster and knows which way the airframe points, so that side force is fed forward into
the guidance law as a known input rather than discovered later as a drift.

### 10. Every number in one place

| what | value | where |
|---|---|---|
| control loop | 200 Hz | all servo channels |
| clamp planner | 10 Hz | forward simulation |
| ignition delay assumed | 0.30 s worst case | ignition-altitude pad |
| altitude margin | 1.0 m assumed LOW, dropped at lidar acquisition | every guidance decision |
| lidar acquires | 7 m | altitude becomes exact, as a step |
| tilt cone | `1.5 deg/m * h + 4 deg`, capped 20 deg | guidance |
| plan target touchdown | -0.5 m/s | clamp planner |
| plan hold | 0.30 s, then full clamp | clamp planner |
| terminal gate | `h<3 m`, `vz>-3 m/s`, `T>1.6*m*g` | terminal law |
| terminal profile | `vz_ref = -clamp(sqrt(16*h), 0.8, 2.5)`, `Kp = 3.0`, cap 70 m/s2 | terminal law |
| D9 trigger | projected touchdown worse than -1.5 m/s | booster rule |
| TVC bandwidth / damping | **5.93 rad/s / 0.72**, schedule `(T/100N)^0.33` | fitted |
| fin bandwidth / damping | **6.54 rad/s / 1.59**, schedule `(q/700Pa)^0.02` | fitted |
| roll damper | **5.44 rad/s**, max 2 deg of fin | fitted |
| nozzle | +/-5 deg (+/-10 deg servo, 2:1), 500 deg/s, 0.15 deg step | actuator |
| fins | +/-15 deg, 50 ms end-to-end (600 deg/s) | actuator |
| fin control cut-off | below 8 m/s airspeed | authority gate |
| fins in free fall | hold vertical from release | phase logic |
| attitude integral | 2 /s, clamp 0.05 rad s, nozzle only | attitude loop |
| fin angle of attack | never past stall - 1.5 deg (22 deg stall assumed) | fin mixer |
| planner thrust margin | plans on 97 % of the estimated thrust | clamp planner |
| clamp | 0.10-1.00, 12.84 /s slew | actuator |

The fitted gains live in `tvc_gains.json` and are re-fitted by `--tune`; if you change
the vehicle, re-fit them before you trust them.

### 11. Notes for the firmware

* **Compute on the ground:** the ignition-altitude table (section 3) and the gain fit.
  Store both as constants.
* **Compute in flight:** the guidance direction, both attitude loops, the fin mixer
  (all 200 Hz, all a few hundred flops) and the clamp planner (10 Hz, under 100 kflop).
  Nothing here needs a matrix inversion, a trig table beyond `sin/cos/asin/atan2`, or
  dynamic memory.
* **Keep the motor curve as a lookup table** of thrust and cumulative impulse against
  time; the mass at any instant is `dry + propellant * (1 - impulse_so_far/total)`.
  The clamp does **not** slow the grain - that is the single most important property of
  this propulsion system and it is what makes burn duration a hard deadline.
* **Detect thrust onset from the accelerometer**, not from the igniter command. The
  0-300 ms delay is the dominant uncertainty and everything downstream is timed from
  the real onset.
* **Sanity-clamp everything** that divides: `t_go`, `1/T`, `1/q`, the axial airspeed in
  the crossflow term. Every one of them blows up somewhere in a real flight.
* **What this simulation models only as simple error processes**: sensor errors (an
  attitude and a velocity error that wander, gyro bias and noise, accelerometer noise,
  a fixed transport delay) rather than a real estimator; wind as a power-law mean plus
  turbulence. **Not modelled at all**: ground effect, the exhaust plume's effect on the
  fins, and any failure of the motor to follow its curve beyond the +/-15 % scatter. The reference project's
  measurements say the derivative term is where noise hurts first - take rates from the
  gyro, never by differentiating an attitude estimate.

## Running it

```
python3 tvc_sim.py                       # the default campaign + figures
python3 tvc_sim.py --runs 10 --h-step 20 --vx-step 3.5   # quick look
python3 tvc_sim.py --tune                # fit the gains first, then fly them
python3 tvc_sim.py --no-gains            # ignore tvc_gains.json, use the defaults
python3 tvc_sim.py --motor short         # the 269 N / 1.55 s motor
python3 tvc_sim.py --boosters 1          # with one D9 (not the Daidalos vehicle)
python3 tvc_sim.py --no-fins             # gimbal only, roll uncontrolled
python3 tvc_sim.py --fin-deflect 20 --fin-travel 0.05 --fin-brake always
python3 tvc_sim.py --save run.npz        # ... and redraw later with --load run.npz
python3 tvc_sim.py --verify              # model invariants
```

`--verify` checks what an aggregate success rate cannot show: the gimbal basis stays
orthonormal (7e-15), the dynamic inversion round-trips (1e-15), the inherited roll
survives the whole flight untouched **with the fins disabled** - nothing else in the
model makes a torque about the body axis - and with them enabled the same spin is
nulled to well under 1 deg/s by touchdown.

### Speed

The campaign spreads its cells over worker processes - the flights are independent and
the ignition search is solved once per cell, so a whole cell is the right unit of work.
Measured here on 4 cores: **34.3 s serial against 6.4 s parallel**, and the results are
bit-identical (the seeds belong to the cell, not to the order the results come back
in). On a 6-core laptop like a Vostro 7500 a 5400-flight campaign is a couple of
minutes rather than a quarter of an hour. `--tune-workers` and the campaign's own
worker count default to one per core.

The flight kernel (`fly`, the planner projections, the fin aerodynamics) is compiled
with **numba** when it is installed - about 14 ms per trajectory, so a 5400-flight
campaign takes ~12 minutes on four cores' worth of one core. Without numba the same
code runs as plain Python, roughly 40x slower, which is the difference between a
coffee and a weekend. The 3-D tab of the GUI uses exactly the same compiled kernel and
says at the top which of the two it got; if it is red, `pip install numba`.

The first call spends a few seconds compiling - that is normal, and the cache makes
later runs in the same environment start immediately.

The 1-D modes need no numba: their optimiser simulates the whole population at once as
numpy arrays.

`matplotlib` is needed for the figures. Everything is in `requirements.txt`.

**If the figures fail with `No module named matplotlib.backends.registry`** the
matplotlib install is half-upgraded - new `.py` files over an old install. Clean it
out rather than reinstalling over the top:

```
pip uninstall -y matplotlib
pip uninstall -y matplotlib          # twice: old copies hide behind each other
pip install --no-cache-dir matplotlib
```

A figure failure never costs a campaign: the numbers are printed either way, the exact
reason is repeated at the point of failure (not only in the traceback further up), and
`--save results.npz` lets the pictures be redrawn later with `--load results.npz`. The
GUI also checks matplotlib at start-up and says so on the page rather than at the end
of a fifteen-minute run.

---

## Usage

```
python3 landsim.py                                  # default 150 m case
python3 landsim.py --drop-alt 200 --max-touchdown 3
python3 landsim.py --coarse-step 5 --gen 200 --pop 80 --tol 0.1   # higher quality
```

Requires only `numpy`.

## Export for the flight software (Daidalos)

`landsim_export.py` turns a vehicle description into the numbers the flight computer
needs on board, computed by the same model the campaigns fly - it holds no vehicle
number of its own.

```
python landsim_export.py --vehicle vehicle.json --out band.json [--gains] [--motor-table]
```

`vehicle.json` takes `mass_gross_kg`, `mass_prop_kg`, `cd_body`, `diameter_m`,
`thrust_scale`, `fin_enable` (0/1), `fin_brake` (0/1), an optional `motor_curve`
`[[t, N], ...]`, the fin geometry (`fin_area_m2`, `fin_arm_m`, `fin_cl_alpha`,
`fin_stall_deg`) and `inertia` `{"transverse", "roll"}` in kg m^2 at the gross mass.
Everything is optional (`{}` is the default rocket; `vehicle.example.json` spells it
out), any other `TvcConfig` field can be given by its own name, and a key that is
neither is an error rather than a silent default.

`band.json` is versioned (`"schema": 1`):

| key | meaning |
|---|---|
| `vz0`, `dvz`, `n` | grid of descent speeds, \|vz\| = vz0 + i*dvz (default 4, 2, 32 -> 4 ... 66 m/s) |
| `hmin[]`, `hmax[]` | band of altitudes [m] at which the motor may start producing thrust and still land, i.e. `project_rh(h, -\|vz\|) >= FEASIBLE_VZ`; edges bisected to 0.1 m and reported on the feasible side; `hmax <= 0` = no feasible band at that speed |
| `delay_pad_s` | igniter delay the guidance pads for: command the ignition that much fall ahead |
| `fin_cd_zero`, `fin_cd_brake` | whole-vehicle Cd with the fins neutral / splayed as airbrakes (equal when the brake or the fins are off) |
| `landsim_git` | commit the numbers came from (`landsim_dirty` flags uncommitted changes) |
| `gains` (`--gains`) | `wn_tvc`, `zeta_tvc`, `wn_fin`, `zeta_fin`, `roll_gain`, `sched_tvc`, `sched_fin`, `att_ki`, re-fitted for this mass and inertia; `gains_fit` is the fit's report |
| `motor_table` (`--motor-table`) | `[[t, N], ...]` after `thrust_scale` |

`--gains` runs the tuner of `tvc_sim.py` (`--gains-budget`, `--gains-runs`,
`--gains-cells`; the default budget of 60 candidates is roughly a quarter of an hour on four cores - the shipped fit of 120 took 28 min) and then
picks `att_ki` on the same campaign. The band does not depend on the gains.

The stable names are `project_rh`, `find_ignition` and `FEASIBLE_VZ` in `tvc_sim.py`:
their signatures do not change (`find_ignition_full` is the same call that also
returns the top edge of the band). `python -m pytest test_landsim_export.py` checks
that `band.json` for the default rocket agrees with `find_ignition` to within 1 m
(it is within 0.1 m), and that every vehicle number reaches the model.

## A new nominal thrust curve

```
python motor_curve.py check   new.csv                     # read it, change nothing
python motor_curve.py install new.csv --propellant 0.281  # .csv .txt .eng .rse .json
python tvc_sim.py --tune                                  # refit the gains for it
python motor_curve.py show | remove
```

`install` trims the curve to the thrust onset, thins it to at most 32 points without
changing its total impulse and writes `motors/nominal.json`. While that file exists it is
the landing motor of **every** tool here - campaigns, GUI, `landsim_api.py`,
`landsim_export.py` - and of the flight tables Daidalos_Landing_Rocket_Code generates
(`tools/update_motor.py` there does the rocket's side in one command). Commit it.

If the new motor weighs differently, change the gross mass too.

## Importing a rocket from OpenRocket

`orkimport.py` reads an `.ork` file and fills the vehicle page in: **Import an
OpenRocket .ork ...** on the Vehicle page, or from the command line:

```
python3 orkimport.py myrocket.ork
```

It walks the component tree and takes the airframe length and the largest body
diameter, the aft-most fin set (count, root and tip chord, span, sweep and position),
and a mass estimate component by component.

Two things are worth knowing, and the import says both out loud:

* **OpenRocket does not store the masses it shows you.** It recomputes them from
  geometry and material density every time the file is opened, so this module does the
  same arithmetic - shells for tubes and nose cones, plates for fins, stated mass for
  mass components. Anything you have *overridden* in OpenRocket is taken exactly.
  The import prints the breakdown so you can see what it is made of.
* **Motor masses are not in the file at all**, and the landing vehicle is not the
  rocket that left the pad: it launched on a motor that has since burned. The import
  asks for two numbers - the propellant of that spent motor (subtracted; its casing
  stays on board) and the total mass of the motor hardware (added) - and reports the
  arithmetic it did.

MMOI is then estimated as a slender rod of the imported length and mass, which is a
starting point and not a CAD number; the fin arm is taken from the fin position
relative to mid-body. Check every field before flying it.

## GUI

Five pages:

* **Vehicle** - the rocket itself: motor, airframe, inertia and arms, both actuators,
  the clamp range, the D9 mounting and the fins. Both simulations read this page, so
  the vehicle is described once and the other two pages only describe the flight.
  The page scrolls, and every field explains itself on hover.
* **1-D ignition window** - the scenario and the throttle-profile search.
* **3-D / TVC Monte Carlo** - the entry grid, the dispersions, the controller gains and
  the tuner, with a large simulation log: it prints the full run header (every vehicle
  and controller number that went in), live progress with elapsed time and an ETA, and
  the complete report at the end - the same text the command line prints.
* **Flight viewer** - one flight, drawn. A 3-D view with the vehicle where it actually
  is and pointing where it actually points, its thrust vector, its ground track and the
  pad; beside it the altitude and descent rate, the thrust and clamp, and the attitude
  and both sets of actuators, with a cursor that follows the animation. Play it at a
  quarter speed to watch the fins swap from airbrake to steering at ignition.

  **Playback is on the wall clock**: 1.0x really is real time. The frame is picked from
  how much time has actually passed, so a machine that cannot keep up drops frames
  rather than playing the flight in slow motion. Getting there needed the drawing to be
  cheap as well: everything static is drawn once per flight and each frame **blits** a
  cached background and repaints only the six artists that move - the flown path, its
  ground shadow, the vehicle, the flame, the readout and the three time cursors. That
  is 190 ms per frame down to about 20 ms, i.e. 5 fps up to 45.

  **1:1 axes** (ticked by default) gives the 3-D box a true aspect ratio, so one metre
  is the same length on x, y and altitude - the box comes out tall and narrow because
  the flight is: 160 m of fall against 25 m of drift. The two horizontal axes always
  share one scale and one symmetric range whatever the setting; unticking the box only
  stretches the altitude axis to fill the panel.
* **Campaign charts** - the five campaign figures drawn live from the run in memory
  (or from a saved `.npz`), with the matplotlib toolbar for zooming and saving.

Figures land in a **timestamped folder per run** (`figures/run_<date>_<motor>_<n>flights/`)
so campaigns do not overwrite each other, with a copy of the latest set refreshed at
the top of `figures/`.


```
python3 gui.py
```

Everything runs in a background thread with a Stop button and a live log. The 1-D page
shows the two resulting ignition altitudes with the speed at ignition, the touchdown
speed and the throttle / thrust profile for each; the 3-D page shows the gate table,
the conditional gate table and the whole report.

Tkinter ships with the standard Python installers on Windows and macOS; on Debian/
Ubuntu install it with `sudo apt install python3-tk`.
