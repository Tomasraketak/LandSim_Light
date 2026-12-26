"""
LandSim Light, driven by another program.

The Tk front end (gui.py) and the Daidalos diagnostic console both run the
simulations through this module, so the two can never disagree about a field,
a default or how a field becomes a TvcConfig. Everything a front end needs is
here:

  * the field tables      - every numeric input, grouped, with label / default /
                            unit / hint (gui.py imports them from here);
  * the choices           - motor, fin modes, the few switches;
  * the builders          - values dict -> TvcConfig / 1-D Config;
  * a command line        - for a front end in another process (or another
                            language), with a protocol simple enough to read
                            off a pipe:

      python landsim_api.py describe
          JSON on stdout: groups, fields, choices, modes, version.

      python landsim_api.py run SPEC.json
          SPEC = {"mode": "campaign" | "single" | "tune" | "window1d" | "ascent" |
                          "twd" | "verify" | "info",
                  "values":  {"mass": "2.85", ...},    # strings, as typed; missing
                                                       # = the default
                  "choices": {"motor": "long", "fins": true, ...},
                  "out_dir": "where result.json and the figures go",
                  "stop_file": "optional; the run stops when it appears"}

          stdout is the human log, line by line. Two kinds of line are for the
          front end:
              @@PROGRESS <done> <total>
              @@RESULT <path to result.json>
          result.json: {"api": 1, "mode", "ok", "cancelled", "error", "headline",
                        "figures": [png paths], plus what the mode returns
                        ("summary", "gains", "out", "fields", "npz", ...)}

The API number below changes only when the protocol does - a front end checks it.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import subprocess
import sys
import time
import traceback

API_VERSION = 1

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import landsim                                            # noqa: E402
import tvc_sim                                            # noqa: E402
from landsim import Config, Motor                         # noqa: E402

# The defaults below come FROM the model wherever the model has the number. They used to be
# typed in here, went stale (gimbal arm 0.50 against 0.70 m, the gains of an older fit), and
# the GUI and the ground station's simulation tab flew a different rocket than the firmware.
_GAINS = (tvc_sim.load_gains(os.path.join(HERE, "tvc_gains.json"))
          or (tvc_sim.WN_DEFAULT, tvc_sim.ZETA_DEFAULT, tvc_sim.WN_FIN_DEFAULT,
              tvc_sim.ZETA_FIN_DEFAULT, tvc_sim.FIN_ROLL_GAIN, 0.0, 0.0))
_G = {k: f"{x:.6g}" for k, x in zip(("wn", "zeta", "wn_fin", "zeta_fin", "roll_gain",
                                     "sched_tvc", "sched_fin"), _GAINS)}

# --------------------------------------------------------------------------- #
#  Field tables.  (label, key, default, unit, hint)
# --------------------------------------------------------------------------- #
AIRFRAME_FIELDS = [
    ("Gross mass",        "mass",         "2.85",  "kg",    "incl. propellant"),
    ("Propellant mass",   "propellant",   f"{landsim.PROPELLANT_MASS:g}", "kg",    "consumed during the burn"),
    ("Diameter",          "diameter",     "105",   "mm",    "reference diameter"),
    ("Reference area",    "area",         "",      "cm2",   "empty = from the diameter (1-D only)"),
    ("Cd (axial)",        "cd",           "0.35",  "-",     "drag coefficient"),
    ("Air density",       "rho",          "1.225", "kg/m3", "sea level = 1.225"),
]

INERTIA_FIELDS = [
    ("MMOI transverse",   "mmoi",         "0.466", "kg m2", "pitch/yaw, at the gross mass"),
    ("MMOI roll",         "mmoi_r",       "0.0039", "kg m2", "about the long axis"),
    ("Gimbal arm",        "lgimb",        f"{tvc_sim.L_GIMBAL:g}",  "m",     "CG -> nozzle pivot"),
    ("Body lift arm",     "lcp",          "-0.60", "m",     "CG -> body normal-force centre, + aft (- = towards the leading end)"),
    ("Body CN_alpha",     "cna",          "2.0",   "1/rad", "normal-force slope"),
]

ACTUATOR_FIELDS = [
    ("Servo travel",      "srvmax",       "10",    "deg +/-", "TVC servo limit"),
    ("Servo ratio",       "srvratio",     "2.0",   "srv/nozzle", "linkage"),
    ("Servo speed",       "srvspd",       "500",   "deg/s", ""),
    ("Servo accel",       "srvacc",       "2000",  "deg/s2", ""),
    ("Servo step",        "srvq",         "0.15",  "deg",   "command quantisation"),
    ("Clamp min",         "throttle_min", "0.10",  "-",     "0.10 = flaps spoil 90 %"),
    ("Clamp max",         "kmax",         "1.00",  "-",     ""),
    ("Clamp speed",       "thrspd",       "12.84", "1/s",   "clamp travel per second"),
    ("Clamp accel",       "thracc",       "257",   "1/s2",  ""),
]

MOTOR_FIELDS = [
    ("Thrust multiplier", "thrust_mult",  "1.0",   "x",     "scales the whole table"),
    ("D9 boosters",       "boosters",     "0",     "-",     "0 = none (Daidalos flies without)"),
    ("D9 cant",           "b_cant",       "15",    "deg",   "aimed through the CG"),
    ("D9 mount azimuth",  "b_azim",       "0",     "deg",   "body-fixed"),
    ("D9 window (1-D)",   "booster_window", "",    "s",     "empty = burn + 4 s"),
]

FIN_FIELDS = [
    ("Fin count",         "fin_count",    "4",     "-",     ""),
    ("Max deflection",    "fin_deflect",  "15",    "deg +/-", ""),
    ("Travel time",       "fin_travel",   "0.1",  "s",     "end stop to end stop "
                                                    "(BMS-117WV+ derated)"),
    ("Arm from CG",       "fin_arm",      "0.50",  "m",     "aft"),
    ("Root chord",        "fin_root",     "120",   "mm",    ""),
    ("Tip chord",         "fin_tip",      "63",    "mm",    ""),
    ("Span (height)",     "fin_span",     "70",    "mm",    ""),
]

SCENARIO_1D_FIELDS = [
    ("Drop altitude",     "drop_alt",     "150",   "m",     "where the free fall starts"),
    ("Initial velocity",  "v0",           "0",     "m/s",   "+ up, 0 = from rest"),
    ("Soft-landing limit", "limit",       "3.0",   "m/s",   "max touchdown speed of the 1-D search"),
    ("Search from",       "search_min",   "1",     "m",     "lowest ignition altitude"),
    ("Search to",         "search_max",   "",      "m",     "empty = drop altitude"),
    ("Throttle phase",    "phase",        "0.1",   "s",     "one throttle step"),
    ("Time step",         "dt",           "0.002", "s",     "integration step"),
    ("Scan step",         "coarse_step",  "5",     "m",     "altitude scan"),
    ("Edge tolerance",    "tol",          "0.25",  "m",     "bisection precision"),
    ("Population",        "pop",          "64",    "-",     "optimiser population"),
    ("Generations",       "gen",          "120",   "-",     "optimiser generations"),
]

CAMPAIGN_FIELDS = [
    ("Flights per cell",  "runs",         "40",    "-",     ""),
    ("Release from",      "h_lo",         "140",   "m",     ""),
    ("Release to",        "h_hi",         "180",   "m",     ""),
    ("Release step",      "h_step",       "5",     "m",     ""),
    ("|vx| max",          "vx_max",       "7",     "m/s",   ""),
    ("vx step",           "vx_step",      "1",     "m/s",   ""),
    ("Igniter delay",     "ign_delay",    "0.3",   "s",     "U(0, x) from command"),
    ("Delay pad",         "delay_pad",    "",      "s",     "what guidance plans "
                                                   "for; empty = delay + 0.1 s"),
    ("Thrust scatter",    "scatter",      "0.15",  "+/- frac", "instantaneous"),
    ("Scatter window",    "tau",          "0.7",   "s",     "correlation time"),
    ("Roll rate max",     "roll",         "90",    "deg/s", "U(0, x), either sign"),
    ("Altitude bias",     "alt_bias",     "1.0",   "+/- m", "how wrong the altitude "
                                                   "is before the lidar sees ground"),
    ("Lidar acquires at", "lidar_acq",    "7.0",   "m",     "the bias is corrected "
                                                   "here; 0 = never"),
    ("Lidar blend",       "lidar_blend",  "0.0",   "s",     "ease the correction in; "
                                                   "0 = step, which is what hardware does"),
    ("Altitude margin",   "alt_pad",      "1.0",   "m",     "how much LOWER than the "
                                                   "altimeter the guidance assumes it may be"),
    ("Figure directory",  "figdir",       "figures", "",    "each run gets a subfolder"),
]

# What the landing gear will survive. These decide pass/fail and nothing else - the
# controller never sees them (the gain tuner uses the fixed limits to scale margins).
GATE_FIELDS = [
    ("Nothing breaks in", "leg_survival", f"{tvc_sim.LEG_SURVIVAL:g}", "%",
                                                   "of simulated touchdowns; 0 = the fixed limits below decide"),
    ("Vertical limit",    "gate_vz",      "4.0",   "m/s",   "touchdown |vz|"),
    ("Horizontal limit",  "gate_vh",      "0.5",   "m/s",   "touchdown |vh| - a scrape tips it over"),
    ("Tilt limit",        "gate_tilt",    "4.0",   "deg",   "off vertical at touchdown"),
    ("Rate limit",        "gate_rate",    "30",    "deg/s", "transverse rate (roll is not gated)"),
]

GAIN_FIELDS = [
    ("TVC bandwidth",     "wn",           _G["wn"], "rad/s", "motor lit"),
    ("TVC damping",       "zeta",         _G["zeta"], "-",     ""),
    ("TVC schedule",      "sched_tvc",    _G["sched_tvc"], "exp",   "on (T / 100 N)"),
    ("Fin bandwidth",     "wn_fin",       _G["wn_fin"], "rad/s", "motor unlit"),
    ("Fin damping",       "zeta_fin",     _G["zeta_fin"], "-",     ""),
    ("Fin schedule",      "sched_fin",    _G["sched_fin"], "exp",   "on (q / 700 Pa)"),
    ("Roll damper",       "roll_gain",    _G["roll_gain"], "rad/s", ""),
    ("Tilt cone at pad",  "tilt_min",     "1.5",   "deg",   "keep it WELL under the tilt gate"),
    ("Tilt cone slope",   "tilt_slope",   "1.5",   "deg/m", "how fast the cone opens with altitude"),
    ("Tilt cone cap",     "tilt_cap",     "20",    "deg",   "the widest it ever gets"),
    ("Tune candidates",   "tune_budget",  "60",    "sets",  ""),
    ("Tune runs/cell",    "tune_runs",    "12",    "flights", ""),
    ("Tune workers",      "tune_workers", "0",     "-",     "0 = one per core"),
]

# Environment, sensors and hardware imperfections - generated from the simulation's
# own list, so the two can never disagree about names or defaults.
def _exact(x: float) -> str:
    """Short when that is exact, every digit when it is not (1/7 must stay 1/7)."""
    short = f"{x:g}"
    return short if float(short) == float(x) else repr(float(x))


ENV_FIELDS = [(lab, attr, _exact(getattr(tvc_sim.TvcConfig, attr)), unit, note)
              for lab, attr, unit, note in tvc_sim.ENV_FIELDS]

# Inputs only the API's extra modes read (the Tk GUI has its own widgets for them).
SINGLE_FIELDS = [
    ("Release altitude",  "single_h",     "",      "m",     "empty = middle of the entry grid"),
    ("Horizontal speed",  "single_vx",    "",      "m/s",   "empty = |vx| max"),
    ("Seed",              "single_seed",  "",      "-",     "empty = the campaign's first seed"),
]
ASCENT_FIELDS = [
    ("Ascent throttle",   "ascent_throttle", "1.0", "-",    "clamp setting from the ground, (0, 1]"),
]
TWD_FIELDS = [
    ("Servo bandwidth",   "twd_an_servo_wn",   "60",  "rad/s", "TVC servo as a 2nd-order system (measure it)"),
    ("Servo damping",     "twd_an_servo_zeta", "0.6", "-",     ""),
    ("Bode at thrust",    "twd_an_thrust",     "12",  "N",     "the open-loop plot"),
]

ALL_FIELDS = (AIRFRAME_FIELDS + INERTIA_FIELDS + ACTUATOR_FIELDS + MOTOR_FIELDS
              + FIN_FIELDS + SCENARIO_1D_FIELDS + CAMPAIGN_FIELDS + GATE_FIELDS
              + GAIN_FIELDS + ENV_FIELDS)
API_FIELDS = ALL_FIELDS + SINGLE_FIELDS + ASCENT_FIELDS + TWD_FIELDS

GROUPS = [
    ("motor",     "Landing motor",                        MOTOR_FIELDS),
    ("airframe",  "Airframe",                             AIRFRAME_FIELDS),
    ("inertia",   "Inertia and arms",                     INERTIA_FIELDS),
    ("actuators", "Actuators",                            ACTUATOR_FIELDS),
    ("fins",      "Fin control",                          FIN_FIELDS),
    ("campaign",  "Campaign and dispersions",             CAMPAIGN_FIELDS),
    ("gates",     "Touchdown gates",                      GATE_FIELDS),
    ("gains",     "Controller gains",                     GAIN_FIELDS),
    ("env",       "Environment, sensors and hardware imperfections (0 = off)", ENV_FIELDS),
    ("single",    "Single flight",                        SINGLE_FIELDS),
    ("scenario1d", "1-D scenario and search",             SCENARIO_1D_FIELDS),
    ("ascent",    "Apogee from the ground",               ASCENT_FIELDS),
    ("twd",       "Swinging-motor stability analysis",    TWD_FIELDS),
]

# (key, label, kind, default, values)
CHOICES = [
    ("motor",       "Landing motor",            "enum", landsim.DEFAULT_MOTOR,
     sorted(landsim.MOTOR_TABLES)),
    ("fins",        "Fins active",              "bool", True, None),
    ("fin_brake",   "Airbrake",                 "enum", "auto", ["auto", "always", "off"]),
    ("fin_aero",    "Fin aerodynamics",         "enum", "cfd", ["cfd", "analytic"]),
    ("fin_freefall", "Fins in the free fall",   "enum", "vertical",
     ["vertical", "trim", "passive", "asleep"]),
    ("fin_drift",   "Aerodynamic drift nulling", "bool", False, None),
    ("wind_known",  "Computer knows the mean wind", "bool", False, None),
    ("twd_comp",    "Swinging-motor momentum feedback", "bool", False, None),
]

# mode id, label, the groups it reads
MODES = [
    ("campaign", "Monte Carlo campaign",
     ["motor", "airframe", "inertia", "actuators", "fins", "campaign", "gates", "gains", "env"]),
    ("single", "Single flight + figure",
     ["motor", "airframe", "inertia", "actuators", "fins", "campaign", "gates", "gains", "env",
      "single"]),
    ("tune", "Tune the controller gains",
     ["motor", "airframe", "inertia", "actuators", "fins", "campaign", "gates", "gains", "env"]),
    ("window1d", "1-D ignition window", ["motor", "airframe", "actuators", "scenario1d"]),
    ("ascent", "Apogee from the ground", ["motor", "airframe", "actuators", "scenario1d", "ascent"]),
    ("twd", "Swinging-motor stability (linear)",
     ["motor", "airframe", "inertia", "gains", "env", "twd"]),
    ("verify", "Self-check of the physics", []),
    ("info", "Vehicle check (motor, fins)", ["motor", "airframe", "inertia", "fins"]),
]

HIDDEN = ["figdir"]          # the API writes its figures into out_dir


class CircularConfig(Config):
    """1-D config that allows the reference area to be overridden directly."""

    area_override: float | None = None

    @property
    def area(self) -> float:
        if getattr(self, "area_override", None):
            return self.area_override
        return math.pi * (self.diameter / 2.0) ** 2


# --------------------------------------------------------------------------- #
#  values -> configs
# --------------------------------------------------------------------------- #
def defaults() -> dict:
    return {key: default for _l, key, default, _u, _h in API_FIELDS}


def choice_defaults() -> dict:
    return {key: default for key, _l, _k, default, _v in CHOICES}


class Values:
    """Typed reads of the string values a front end holds."""

    def __init__(self, values: dict | None = None, choices: dict | None = None):
        self.v = defaults()
        self.v.update({k: ("" if x is None else str(x)) for k, x in (values or {}).items()})
        self.c = choice_defaults()
        self.c.update(choices or {})

    def text(self, key) -> str:
        return self.v.get(key, "").strip()

    def num(self, key, default=None) -> float:
        txt = self.text(key).replace(",", ".")
        if txt == "":
            if default is not None:
                return default
            raise ValueError(f"'{key}' is empty")
        try:
            return float(txt)
        except ValueError:
            raise ValueError(f"'{key}' is not a number: {txt!r}") from None

    def flag(self, key) -> bool:
        x = self.c.get(key)
        if isinstance(x, str):
            return x.strip().lower() in ("1", "true", "yes", "on")
        return bool(x)


def motor_from(v: Values) -> Motor:
    return Motor(str(v.c["motor"]), propellant_mass=v.num("propellant", landsim.PROPELLANT_MASS),
                 thrust_multiplier=v.num("thrust_mult", 1.0))


def config_1d_from(v: Values) -> CircularConfig:
    """The 1-D config: vehicle plus the 1-D scenario."""
    cfg = CircularConfig(
        drop_altitude=v.num("drop_alt"),
        gross_mass=v.num("mass"),
        diameter=v.num("diameter") / 1000.0,
        cd=v.num("cd"),
        rho=v.num("rho"),
        initial_velocity=v.num("v0", 0.0),
        max_touchdown_speed=v.num("limit"),
        throttle_min=v.num("throttle_min"),
        phase_length=v.num("phase"),
        dt=v.num("dt"),
        n_boosters=max(0, int(v.num("boosters", 0))),
        booster_window=(v.num("booster_window") if v.text("booster_window") else None),
        motor=motor_from(v),
    )
    cfg.area_override = (v.num("area") / 1e4 if v.text("area") else None)
    if cfg.gross_mass <= cfg.motor.propellant_mass:
        raise ValueError("gross mass must be larger than the propellant mass")
    return cfg


def window_params_from(v: Values) -> dict:
    return dict(coarse_step=v.num("coarse_step"), tol=v.num("tol"),
                pop_size=int(v.num("pop")), generations=int(v.num("gen")),
                search_min=v.num("search_min", 1.0),
                search_max=(v.num("search_max") if v.text("search_max") else None))


def tvc_config_from(v: Values) -> "tvc_sim.TvcConfig":
    n = v.num
    return tvc_sim.TvcConfig(
        motor=str(v.c["motor"]),
        gross_mass=n("mass"), propellant=n("propellant"),
        diameter=n("diameter") / 1000.0, cd=n("cd"),
        thrust_mult=n("thrust_mult", 1.0),
        mmoi_transverse=n("mmoi"), mmoi_roll=n("mmoi_r"),
        l_gimbal=n("lgimb"), l_cp=n("lcp"), cn_alpha=n("cna"),
        servo_max=n("srvmax"), servo_ratio=n("srvratio"),
        servo_speed=n("srvspd"), servo_accel=n("srvacc"),
        servo_quant=n("srvq"), throttle_speed=n("thrspd"),
        throttle_accel=n("thracc"),
        k_min=n("throttle_min"), k_max=n("kmax"),
        n_boosters=int(n("boosters", 0)),
        booster_cant=n("b_cant"), booster_azimuth=n("b_azim"),
        h_lo=n("h_lo"), h_hi=n("h_hi"), h_step=n("h_step"),
        vx_max=n("vx_max"), vx_step=n("vx_step"), runs=int(n("runs")),
        ign_delay_max=n("ign_delay"),
        delay_pad=(n("delay_pad") if v.text("delay_pad")
                   else tvc_sim.default_delay_pad(n("ign_delay"))),
        thrust_scatter=n("scatter"), thrust_tau=n("tau"), roll_max=n("roll"),
        alt_bias_max=n("alt_bias"), lidar_acq=n("lidar_acq"),
        lidar_blend=n("lidar_blend"), alt_pad=n("alt_pad"),
        leg_survival=n("leg_survival"),
        gate_vz=n("gate_vz"), gate_vh=n("gate_vh"), gate_tilt=n("gate_tilt"),
        gate_omega=n("gate_rate"),
        tilt_min=n("tilt_min"), tilt_slope=n("tilt_slope"),
        tilt_cap=n("tilt_cap"),
        wn=n("wn"), zeta=n("zeta"), wn_fin=n("wn_fin"), zeta_fin=n("zeta_fin"),
        roll_gain=n("roll_gain"), sched_tvc=n("sched_tvc"),
        sched_fin=n("sched_fin"),
        fins=v.flag("fins"), fin_count=int(n("fin_count")),
        fin_root=n("fin_root") / 1000.0, fin_tip=n("fin_tip") / 1000.0,
        fin_span=n("fin_span") / 1000.0, fin_arm=n("fin_arm"),
        fin_max_deflect=n("fin_deflect"), fin_travel_time=n("fin_travel"),
        fin_brake=str(v.c["fin_brake"]), fin_aero=str(v.c["fin_aero"]),
        fin_drift_null=v.flag("fin_drift"),
        fin_freefall=str(v.c["fin_freefall"]), wind_known=v.flag("wind_known"),
        twd_comp=v.flag("twd_comp"),
        **{attr: n(attr) for _l, attr, _d, _u, _n in ENV_FIELDS})


# --------------------------------------------------------------------------- #
#  describe
# --------------------------------------------------------------------------- #
def git_version() -> dict:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True,
                             text=True, timeout=5).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=HERE,
                                    capture_output=True, text=True, timeout=5).stdout.strip())
        return {"git": sha, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"git": "", "dirty": False}


def describe() -> dict:
    try:
        import matplotlib                                 # noqa: F401
        mpl = True
    except Exception:                                     # noqa: BLE001
        mpl = False
    return {
        "api": API_VERSION,
        **git_version(),
        "numba": bool(tvc_sim.HAVE_NUMBA),
        "matplotlib": mpl,
        "groups": [{"id": gid, "title": title,
                    "fields": [{"key": k, "label": lab, "default": d, "unit": u, "hint": h}
                               for lab, k, d, u, h in fields if k not in HIDDEN]}
                   for gid, title, fields in GROUPS],
        "choices": [{"key": k, "label": lab, "kind": kind, "default": d, "values": vals}
                    for k, lab, kind, d, vals in CHOICES],
        "modes": [{"id": mid, "label": lab, "groups": groups} for mid, lab, groups in MODES],
        "gain_names": list(tvc_sim.GAIN_NAMES),
    }


# --------------------------------------------------------------------------- #
#  run
# --------------------------------------------------------------------------- #
def say(line=""):
    print(line, flush=True)


def _floats(d: dict) -> dict:
    out = {}
    for k, x in d.items():
        if isinstance(x, (bool, int, float)) and not isinstance(x, bool):
            out[k] = float(x)
        elif hasattr(x, "item") and getattr(x, "ndim", 1) == 0:
            out[k] = float(x.item())
    return out


def _report(fn, *args) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn(*args)
    return buf.getvalue()


def run_campaign_mode(v, res, out_dir, should_stop):
    cfg = tvc_config_from(v)
    hg, vg = cfg.entry_grid()
    total = len(hg) * len(vg)
    say(f"MONTE CARLO CAMPAIGN  {time.strftime('%Y-%m-%d %H:%M:%S')}")
    say(f"  {len(hg)} x {len(vg)} cells x {cfg.runs} flights = {total * cfg.runs}")
    say(f"  numba {'active' if tvc_sim.HAVE_NUMBA else 'NOT installed - ~40x slower'}")

    def progress(line):
        say(line)
        try:
            say(f"@@PROGRESS {int(line.split('/')[0].strip())} {total}")
        except (ValueError, IndexError):
            pass

    camp = tvc_sim.run_campaign(cfg, on_progress=progress, should_stop=should_stop)
    s = tvc_sim.summarise(camp)
    say(_report(tvc_sim.print_report, camp))
    res["summary"] = _floats(s)
    res["flights"] = int(camp["out"][:, :, :, 0].size)
    res["headline"] = (f"Success {s['success']:.1f} % on {res['flights']} flights   "
                       f"(|vz| {s['gate_vz']:.1f} %, |vh| {s['gate_vh']:.1f} %, "
                       f"tilt {s['gate_tilt']:.1f} %, rate {s['gate_om']:.1f} %)")
    res["npz"] = tvc_sim.save_campaign(camp, os.path.join(out_dir, "campaign.npz"))
    try:
        res["figures"] = tvc_sim.make_figures(camp, out_dir, subfolder=False)
    except Exception as exc:                              # noqa: BLE001
        say(f"FIGURES FAILED (the numbers are fine): {type(exc).__name__}: {exc}")


def run_single_mode(v, res, out_dir, _stop):
    cfg = tvc_config_from(v)
    h0 = v.num("single_h") if v.text("single_h") else 0.5 * (cfg.h_lo + cfg.h_hi)
    vx0 = v.num("single_vx") if v.text("single_vx") else cfg.vx_max
    seed = int(v.num("single_seed")) if v.text("single_seed") else int(cfg.seed0)
    out, tel = tvc_sim.fly_one(cfg, seed, h0, vx0, n_tel=4000)
    ok = out[0] > 0.5
    say(f"single flight, release {h0:.0f} m, vx {vx0:+.1f} m/s, seed {seed}")
    say(f"  {'LANDED' if ok else 'FAILED'}: touchdown {out[1]:.2f} m/s down, "
        f"{out[2]:.2f} m/s across, tilt {out[3]:.1f} deg, transverse rate "
        f"{out[4]:.1f} deg/s, roll {out[15]:.1f} deg/s")
    say(f"  ignition commanded {out[5]:.1f} m, lit {out[6]:.1f} m after "
        f"{out[7] * 1000:.0f} ms; D9 "
        f"{'lit at %.2f s' % out[9] if out[8] > 0.5 else 'unused'}; "
        f"burnout before touchdown: {'yes' if out[10] > 0.5 else 'no'}")
    say(f"  mean clamp {out[12]:.2f}, clamp waste {out[11]:.1f} m/s, steering dV "
        f"{out[16]:.2f} m/s, max tilt in the burn {out[13]:.1f} deg, flight time "
        f"{out[14]:.2f} s")
    res["out"] = [float(x) for x in out]
    res["headline"] = (f"{'LANDED' if ok else 'FAILED'}: {out[1]:.2f} m/s down, "
                       f"{out[2]:.2f} m/s across, tilt {out[3]:.1f} deg")
    try:
        import numpy as np
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        camp = {"h_grid": np.array([h0]), "vx_grid": np.array([vx0]),
                "seeds": np.array([seed]), "out": out.reshape(1, 1, 1, -1), "cfg": cfg}
        fig = plt.figure(figsize=(11.5, 10.0), dpi=120)
        tvc_sim.draw_figure("single flight", fig, camp, single=(out, tel))
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        p = os.path.join(out_dir, "single_flight.png")
        fig.savefig(p, facecolor=fig.get_facecolor())
        plt.close(fig)
        res["figures"] = [p]
    except Exception as exc:                              # noqa: BLE001
        say(f"FIGURE FAILED: {type(exc).__name__}: {exc}")


def run_tune_mode(v, res, out_dir, should_stop):
    cfg = tvc_config_from(v)
    say(f"GAIN TUNING  {time.strftime('%Y-%m-%d %H:%M:%S')}")
    g, rep = tvc_sim.tune_gains(cfg, budget=int(v.num("tune_budget")),
                                runs=int(v.num("tune_runs")),
                                workers=int(v.num("tune_workers", 0)) or None,
                                on_progress=say, should_stop=should_stop)
    tvc_sim.save_gains(g, rep, os.path.join(out_dir, "tvc_gains.json"))
    res["gains"] = {k: float(x) for k, x in zip(tvc_sim.GAIN_NAMES, g)}
    res["report"] = {k: x for k, x in rep.items() if isinstance(x, (int, float, str))}
    res["headline"] = (f"gains tuned: {rep['success'] * 100:.1f} % on the tuning grid "
                       f"(cost {rep['cost']:.4f})")
    say(res["headline"])
    say("  " + ", ".join(f"{k} {x:.3f}" for k, x in res["gains"].items()))


def run_window_mode(v, res, _out, should_stop):
    cfg = config_1d_from(v)
    m = cfg.motor
    say(f"motor '{m.name}', x{m.thrust_multiplier:g}, burn {m.burn_time:.3f} s, peak "
        f"{m.peak_thrust:.1f} N, impulse {m.total_impulse:.1f} Ns, {cfg.n_boosters} D9")
    win = landsim.find_window(cfg, verbose=False, on_progress=say, should_stop=should_stop,
                              **window_params_from(v))
    if win is None:
        res["headline"] = (f"No ignition altitude in the searched range lands below "
                           f"{cfg.max_touchdown_speed:g} m/s.")
        say(res["headline"])
        return
    (lo_alt, lo), (hi_alt, hi) = win["low"], win["high"]
    res["window"] = {"low": lo_alt, "high": hi_alt,
                     "t_low": lo["fall_time"], "t_high": hi["fall_time"],
                     "v_low": lo["entry_speed"], "v_high": hi["entry_speed"],
                     "td_low": lo["touchdown_speed"], "td_high": hi["touchdown_speed"]}
    res["headline"] = (f"Soft landing possible for ignition {lo_alt:.2f} ... {hi_alt:.2f} m "
                       f"(window {hi_alt - lo_alt:.2f} m, {lo['fall_time'] - hi['fall_time']:.3f} s)")
    say(res["headline"])
    for name, alt, r in (("LOWEST", lo_alt, lo), ("HIGHEST", hi_alt, hi)):
        say(f"\n{name} ignition {alt:.2f} m: {r['fall_time']:.3f} s after release, "
            f"{r['entry_speed']:.2f} m/s at ignition, touchdown {r['touchdown_speed']:.2f} m/s")
        prof = r["profile"]
        say(f"  throttle per {cfg.phase_length * 1000:.0f} ms phase:")
        for i in range(0, len(prof), 10):
            say(f"    t={i * cfg.phase_length:5.2f}s : "
                + " ".join(f"{x:.2f}" for x in prof[i:i + 10]))


def run_ascent_mode(v, res, _out, _stop):
    cfg = config_1d_from(v)
    thr = v.num("ascent_throttle", 1.0)
    if not 0.0 < thr <= 1.0:
        raise ValueError("ascent throttle must be in (0, 1]")
    a = landsim.ascent(cfg, throttle=thr)
    if a["liftoff_time"] is None:
        res["headline"] = "The rocket never lifts off (thrust stays below the weight)."
    else:
        res["headline"] = (f"Apogee from the ground {a['apogee']:.1f} m (burnout "
                           f"{a['burnout_altitude']:.1f} m, max speed {a['max_speed']:.1f} m/s)")
        res["ascent"] = {k: float(x) for k, x in a.items() if isinstance(x, (int, float))}
    say(res["headline"])


def run_twd_mode(v, res, out_dir, _stop):
    import twd_analysis
    common = ["--mass", v.text("mass"), "--prop", v.text("propellant"),
              "--mmoi", v.text("mmoi"), "--l-gimbal", v.text("lgimb"),
              "--s-full", v.text("gim_s_full"), "--s-empty", v.text("gim_s_empty"),
              "--j-full", v.text("gim_j_full"), "--j-empty", v.text("gim_j_empty"),
              "--wn", v.text("wn"), "--zeta", v.text("zeta"), "--sched", v.text("sched_tvc"),
              "--ki", v.text("att_ki"), "--lag", v.text("ctrl_lag"),
              "--servo-wn", v.text("twd_an_servo_wn"),
              "--servo-zeta", v.text("twd_an_servo_zeta"),
              "--k-model", v.text("twd_k_model"), "--twd-lag", v.text("twd_lag"),
              "--servo-model", v.text("twd_servo_wn"),
              "--wf-ratio", v.text("twd_wf_ratio"), "--wf-max", v.text("twd_wf_max")]
    for i in range(1, len(common), 2):
        common[i] = common[i].replace(",", ".")
    argv0 = sys.argv
    try:
        sys.argv = ["twd_analysis.py", "margins"] + common
        text = _report(twd_analysis.main)
        say(text)
        res["unstable"] = text.count("| UNSTABLE")     # table cells only
        cwd = os.getcwd()
        os.chdir(out_dir)
        try:
            sys.argv = ["twd_analysis.py", "plot", "--thrust",
                        v.text("twd_an_thrust").replace(",", ".") or "12"] + common
            say(_report(twd_analysis.main))
        finally:
            os.chdir(cwd)
    finally:
        sys.argv = argv0
    figs = os.path.join(out_dir, "figures")
    if os.path.isdir(figs):
        res["figures"] = [os.path.join(figs, f) for f in sorted(os.listdir(figs))
                          if f.endswith(".png")]
    res["headline"] = ("stable in every case shown" if res["unstable"] == 0 else
                       f"{res['unstable']} UNSTABLE case(s) - read the table")


def run_verify_mode(_v, res, _out, _stop):
    text = _report(tvc_sim.verify)
    say(text)
    res["headline"] = "verify: OK" if "-> OK" in text else "verify: FAILED - read the log"
    res["ok"] = "-> OK" in text


def run_info_mode(v, res, _out, _stop):
    m = motor_from(v)
    cfg = tvc_config_from(v)
    f = cfg.fin_set()
    mass, d = v.num("mass"), v.num("diameter") / 1000.0
    res["motor"] = (f"burn {m.burn_time:.3f} s, peak {m.peak_thrust:.1f} N, impulse "
                    f"{m.total_impulse:.1f} Ns, peak T/W {m.peak_thrust / (mass * 9.80665):.2f}")
    res["fins"] = f.describe() if f.enabled else "no fins - roll uncontrolled, no airbrake"
    res["mmoi_rod"] = {"mmoi": mass * 1.40 ** 2 / 12.0, "mmoi_r": mass * 0.5 * (d / 2.0) ** 2}
    res["headline"] = "motor: " + res["motor"]
    say("motor : " + res["motor"])
    say("fins  : " + res["fins"])
    say(f"MMOI of a 1.40 m rod: {res['mmoi_rod']['mmoi']:.4f} kg m2 transverse, "
        f"{res['mmoi_rod']['mmoi_r']:.5f} roll")


RUNNERS = {"campaign": run_campaign_mode, "single": run_single_mode, "tune": run_tune_mode,
           "window1d": run_window_mode, "ascent": run_ascent_mode, "twd": run_twd_mode,
           "verify": run_verify_mode, "info": run_info_mode}


def run(spec: dict) -> dict:
    """Run one spec. Never raises: the outcome is in the returned dict."""
    mode = spec.get("mode", "")
    out_dir = os.path.abspath(spec.get("out_dir") or os.path.join(HERE, "figures", "api"))
    os.makedirs(out_dir, exist_ok=True)
    stop_file = spec.get("stop_file")

    def should_stop():
        return bool(stop_file) and os.path.exists(stop_file)

    res = {"api": API_VERSION, "mode": mode, "ok": True, "cancelled": False, "error": "",
           "headline": "", "figures": [], "out_dir": out_dir, **git_version()}
    t0 = time.time()
    try:
        if mode not in RUNNERS:
            raise ValueError(f"unknown mode {mode!r}; one of {', '.join(RUNNERS)}")
        RUNNERS[mode](Values(spec.get("values"), spec.get("choices")), res, out_dir,
                      should_stop)
    except landsim.Cancelled:
        res.update(ok=False, cancelled=True, headline="cancelled")
        say("cancelled")
    except Exception as exc:                              # noqa: BLE001
        say(traceback.format_exc())
        res.update(ok=False, error=f"{type(exc).__name__}: {exc}",
                   headline=f"error: {type(exc).__name__}: {exc}")
    res["elapsed_s"] = time.time() - t0
    with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    return res


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", line_buffering=True)
        except (AttributeError, ValueError):
            pass
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] == "describe":
        print(json.dumps(describe(), indent=1))
        return 0
    if argv[0] == "run" and len(argv) == 2:
        with open(argv[1], encoding="utf-8") as fh:
            spec = json.load(fh)
        res = run(spec)
        say(f"@@RESULT {os.path.join(res['out_dir'], 'result.json')}")
        return 0 if (res["ok"] or res["cancelled"]) else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
