"""Installing a new nominal thrust curve for the landing motor.

    python motor_curve.py show                         which motor every tool uses now
    python motor_curve.py check   NEW.csv              read it, print it, change nothing
    python motor_curve.py install NEW.csv --propellant 0.281 [--name "static fire 3"]
    python motor_curve.py remove                       back to the built-in "long" motor

`install` cleans the curve and writes `motors/nominal.json`. While that file exists it
IS the landing motor: `landsim.DEFAULT_MOTOR` becomes "nominal" for the campaigns, the
GUI, `landsim_api.py`, `landsim_export.py` and the firmware's table generator. Commit the
file, so that everybody flies the same motor. Nothing else has to be edited here; the
rocket's side is `tools/update_motor.py` in Daidalos_Landing_Rocket_Code.

Files it reads: .csv/.txt (time and thrust, any separator, header or not, decimal comma
or point, more columns with --time-col/--thrust-col), RASP .eng, RockSim .rse, and .json
(`[[t, N], ...]` or `{"curve": [...]}`).

What the cleaning does, and why:
  * time runs from THRUST ONSET (first sample above --onset of the peak), because the
    igniter delay is a separate number in the simulation and in the firmware;
  * the tail is cut below --tail of the peak; negative thrust (load-cell drift) is 0;
  * at most --points rows remain (the flight computer walks the table 100x per plan),
    picked where the curve bends, then scaled by a few tenths of a percent so that the
    TOTAL IMPULSE is exactly that of the file - the impulse is what lands the rocket.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NOMINAL = os.path.join(HERE, "motors", "nominal.json")

ONSET = 0.02          # of the peak: where the burn starts
TAIL = 0.02           # of the peak: where it ends
MAX_POINTS = 32


# --------------------------------------------------------------------------- #
#  reading
# --------------------------------------------------------------------------- #
def _num(txt):
    return float(txt.strip().replace(",", "."))


def _rows_from_text(text, time_col=0, thrust_col=1):
    """Rows of a delimited table. The separator is found, not asked for; a comma is a
    decimal comma when the lines also carry a semicolon, a tab or blanks between numbers."""
    lines = [ln for ln in text.splitlines()
             if ln.strip() and not ln.lstrip().startswith(("#", "//", "%"))]
    if not lines:
        raise ValueError("the file holds no data")
    head = "\n".join(lines[:50])
    if ";" in head:
        cells = list(csv.reader(io.StringIO("\n".join(lines)), delimiter=";"))
    elif "\t" in head:
        cells = list(csv.reader(io.StringIO("\n".join(lines)), delimiter="\t"))
    elif re.search(r"\d[ ]+[-+.\d]", head):
        cells = [ln.split() for ln in lines]
    else:
        cells = list(csv.reader(io.StringIO("\n".join(lines))))

    header = None
    for c in cells:
        try:
            [_num(x) for x in c if x.strip()]
        except ValueError:
            header = [x.strip().lower() for x in c]
            continue
        break

    def col(which):
        if isinstance(which, int):
            return which
        if re.fullmatch(r"\d+", which):
            return int(which)
        if header and which.lower() in header:
            return header.index(which.lower())
        raise ValueError(f"no column '{which}' (header: {header})")

    ti, fi = col(time_col), col(thrust_col)
    out = []
    for c in cells:
        try:
            out.append((_num(c[ti]), _num(c[fi])))
        except (ValueError, IndexError):
            if out:
                raise ValueError(f"cannot read the row {c}") from None
    # a header that says ms or kN / kgf means it
    if header and len(header) > max(ti, fi):
        if re.search(r"\bms\b|_ms|\(ms|\[ms", header[ti]):
            out = [(t / 1000.0, f) for t, f in out]
        if re.search(r"\bkn\b|_kn|\(kn|\[kn", header[fi]):
            out = [(t, f * 1000.0) for t, f in out]
        elif re.search(r"kgf|\bkg\b|_kg|\(kg|\[kg", header[fi]):
            out = [(t, f * 9.80665) for t, f in out]
    return out, None


def _rows_from_eng(text):
    rows, prop = [], None
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith(";"):
            continue
        parts = ln.split()
        if prop is None:
            # name  diameter  length  delays  propellant [kg]  total [kg]  maker
            if len(parts) < 6:
                raise ValueError("the .eng header line is not a RASP header")
            prop = _num(parts[4])
            continue
        if len(parts) < 2:
            break
        rows.append((_num(parts[0]), _num(parts[1])))
    if rows and rows[0][0] > 0.0:
        rows.insert(0, (0.0, 0.0))              # RASP leaves the zero out
    return rows, prop


def _rows_from_rse(text):
    root = ET.fromstring(text)
    eng = root if root.tag == "engine" else root.find(".//engine")
    if eng is None:
        raise ValueError("no <engine> in the .rse file")
    rows = [(_num(d.get("t")), _num(d.get("f"))) for d in eng.iter("eng-data")]
    prop = eng.get("propWt")
    return rows, (_num(prop) / 1000.0 if prop else None)


def read_curve(path, time_col=0, thrust_col=1):
    """(rows, propellant or None) as the file has them."""
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        text = fh.read()
    ext = os.path.splitext(path)[1].lower()
    if ext == ".eng":
        return _rows_from_eng(text)
    if ext == ".rse":
        return _rows_from_rse(text)
    if ext == ".json":
        d = json.loads(text)
        if isinstance(d, dict):
            return ([(float(t), float(f)) for t, f in d["curve"]],
                    d.get("propellant_mass_kg"))
        return [(float(t), float(f)) for t, f in d], None
    return _rows_from_text(text, time_col, thrust_col)


# --------------------------------------------------------------------------- #
#  cleaning
# --------------------------------------------------------------------------- #
def impulse(rows):
    a = np.asarray(rows, float)
    return float(np.sum(0.5 * (a[1:, 1] + a[:-1, 1]) * np.diff(a[:, 0])))


def _simplify(t, f, n_max):
    """Keep the points the straight lines between their neighbours miss the most."""
    keep = {0, len(t) - 1, int(np.argmax(f))}
    peak = f.max()
    while len(keep) < min(n_max, len(t)):
        idx = sorted(keep)
        err = np.abs(np.interp(t, t[idx], f[idx]) - f)
        i = int(np.argmax(err))
        if err[i] < 1e-3 * peak:
            break
        keep.add(i)
    idx = sorted(keep)
    return t[idx], f[idx]


def clean(rows, onset=ONSET, tail=TAIL, n_max=MAX_POINTS):
    """The curve the simulation and the flight tables use. Raises on nonsense."""
    a = np.asarray(rows, float)
    if a.ndim != 2 or a.shape[0] < 4:
        raise ValueError("a thrust curve needs at least four rows")
    if not np.all(np.isfinite(a)):
        raise ValueError("the curve holds a value that is not a number")
    t, f = a[:, 0], np.maximum(a[:, 1], 0.0)
    if np.any(np.diff(t) < 0.0):
        raise ValueError("time must not run backwards")
    t = t.copy()
    for i in range(1, len(t)):                       # a step: two rows at one time
        if t[i] <= t[i - 1]:
            t[i] = t[i - 1] + 1e-6
    peak = f.max()
    if peak <= 0.0:
        raise ValueError("the curve has no thrust")
    on = np.nonzero(f >= onset * peak)[0]
    i0 = on[0]
    off = np.nonzero(f >= tail * peak)[0]
    i1 = off[-1]
    t, f = t[i0:i1 + 1] - t[i0], f[i0:i1 + 1]
    if t[-1] < 0.05:
        raise ValueError("the burn is shorter than 50 ms - is the time column in seconds?")
    if t[-1] > 60.0:
        raise ValueError("the burn is longer than 60 s - is the time column in milliseconds?")
    want = impulse(list(zip(t, f)))
    ts, fs = _simplify(t, f, max(6, n_max - 2))
    fs = fs * (want / impulse(list(zip(ts, fs))))
    # thrust starts and ends with a step, like the built-in tables
    out = [(0.0, 0.0)] + [(float(x), float(y)) for x, y in zip(ts, fs)]
    out.append((float(ts[-1]) + 1e-6, 0.0))
    return [[round(x, 6), round(y, 4)] for x, y in out]


# --------------------------------------------------------------------------- #
#  the installed motor
# --------------------------------------------------------------------------- #
def load_nominal(path=NOMINAL):
    """The installed motor {name, propellant_mass_kg, curve}, or None.

    LANDSIM_BUILTIN_MOTOR=1 ignores it (the tests pin numbers of the built-in one).
    """
    if os.environ.get("LANDSIM_BUILTIN_MOTOR") == "1" or not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    if not d.get("curve") or not float(d.get("propellant_mass_kg", 0.0)) > 0.0:
        raise ValueError(f"{path}: needs 'curve' and 'propellant_mass_kg'")
    return d


def summary(rows, prop=None):
    a = np.asarray(rows, float)
    i = impulse(rows)
    s = (f"peak {a[:, 1].max():.1f} N at {a[int(np.argmax(a[:, 1])), 0]:.2f} s, "
         f"burn {a[-1, 0]:.2f} s, impulse {i:.1f} N.s, {len(rows)} points")
    if prop:
        s += f", propellant {prop * 1000:.0f} g, Isp {i / prop / 9.80665:.0f} s"
    return s


def warnings(rows, prop, gross=2.85):
    out = []
    a = np.asarray(rows, float)
    i = impulse(rows)
    if prop:
        isp = i / prop / 9.80665
        if not 60.0 < isp < 260.0:
            out.append(f"Isp {isp:.0f} s is not a solid motor's: check the units of the "
                       f"thrust and of the propellant mass")
    if a[:, 1].max() < 2.0 * gross * 9.80665:
        out.append(f"the peak is under twice the weight of a {gross} kg rocket: "
                   "there may be no altitude it can land from")
    if i < 1.15 * gross * 9.80665 * a[-1, 0]:
        out.append("the impulse barely covers gravity over the burn: "
                   "the ignition band will be empty or very narrow")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("show", "check", "install", "remove"))
    ap.add_argument("file", nargs="?")
    ap.add_argument("--propellant", type=float, help="consumed propellant [kg]")
    ap.add_argument("--name", help="what to call it (default: the file name)")
    ap.add_argument("--time-col", default="0", help="column number from 0, or its header")
    ap.add_argument("--thrust-col", default="1", help="column number from 0, or its header")
    ap.add_argument("--onset", type=float, default=ONSET, help="fraction of the peak")
    ap.add_argument("--tail", type=float, default=TAIL, help="fraction of the peak")
    ap.add_argument("--points", type=int, default=MAX_POINTS)
    args = ap.parse_args(argv)

    import landsim
    if args.action == "show":
        m = landsim.Motor(landsim.DEFAULT_MOTOR)
        d = load_nominal()
        print(f"landing motor: {landsim.DEFAULT_MOTOR}"
              + (f" ({d['name']}, from {d.get('source', '?')})" if d else " (built in)"))
        print("  " + summary(list(zip(m.t, m.f)), m.propellant_mass))
        return 0
    if args.action == "remove":
        if os.path.exists(NOMINAL):
            os.remove(NOMINAL)
            print("removed motors/nominal.json - back to the built-in 'long' motor")
        else:
            print("no nominal motor is installed")
        return 0
    if not args.file:
        ap.error("which file?")
    try:
        rows, prop = read_curve(args.file, args.time_col, args.thrust_col)
        curve = clean(rows, args.onset, args.tail, args.points)
    except (ValueError, KeyError, OSError, ET.ParseError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    prop = args.propellant if args.propellant is not None else prop
    old = landsim.Motor(landsim.DEFAULT_MOTOR)
    print(f"now: {summary(list(zip(old.t, old.f)), old.propellant_mass)}")
    print(f"new: {summary(curve, prop)}")
    for w in warnings(curve, prop):
        print("  ! " + w)
    if args.action == "check":
        return 0
    if not prop or not prop > 0.0:
        print("ERROR: this file does not say how much propellant burns - give --propellant [kg]",
              file=sys.stderr)
        return 2
    os.makedirs(os.path.dirname(NOMINAL), exist_ok=True)
    with open(NOMINAL, "w", encoding="utf-8") as fh:
        json.dump({"name": args.name or os.path.splitext(os.path.basename(args.file))[0],
                   "source": os.path.basename(args.file),
                   "propellant_mass_kg": prop, "curve": curve}, fh, indent=1)
        fh.write("\n")
    print(f"wrote {NOMINAL}")
    print("next: python tvc_sim.py --tune   (refit the gains), then tools/update_motor.py "
          "in Daidalos_Landing_Rocket_Code")
    return 0


if __name__ == "__main__":
    sys.exit(main())
