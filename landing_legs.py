"""
What the landing legs survive: the touchdown criterion of LandSim Light.

A touchdown counts as a landing when nothing on the rocket breaks in at least 90 % of
the simulated touchdowns with the same vertical speed, horizontal speed, tilt and
transverse rate. "Nothing breaks" means no printed part, rod or joint screw goes over
its strength, the landing motor does not hit the ground and the rocket stays standing.

The probability comes from a separate touchdown simulation (legs, springs, latches,
flexible body, meadow) of the parts that are to be printed. A quadratic logistic
regression was fitted to its results; the coefficients, the vehicle and the assumptions
are in landing_legs.json. Part strengths and soil are estimates (about +/-30 %).

    survival(vz, vh, tilt, rate)   probability that nothing breaks, 0..1 (arrays welcome)
    limit("vz", 0.9, vh=0.3)       the largest vertical speed that still passes
"""
from __future__ import annotations

import functools
import json
import os

import numpy as np

AXES = ("vz", "tilt", "vh", "rate")      # the order used in landing_legs.json
SURVIVAL_DEFAULT = 90.0                  # %, the pass mark

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "landing_legs.json"),
          encoding="utf-8") as _fh:
    MODEL = json.load(_fh)

_LO = np.array([MODEL["domain"][a][0] for a in AXES])
_HI = np.array([MODEL["domain"][a][1] for a in AXES])
_LIN = np.array(MODEL["linear"])
_QUAD = np.array(MODEL["quadratic"])     # upper triangle, [i][j] multiplies x_i * x_j


def survival(vz=0.0, vh=0.0, tilt=0.0, rate=0.0):
    """Probability (0..1) that nothing breaks. Speeds in m/s, tilt in deg, rate in deg/s.

    Signs do not matter. Softer than the simulated range counts as its soft edge;
    harder than the range is 0, because nobody has simulated it.
    """
    x = np.stack(np.broadcast_arrays(*(np.abs(np.asarray(a, dtype=float))
                                       for a in (vz, tilt, vh, rate))), axis=-1)
    inside = np.all(x <= _HI, axis=-1)            # NaN compares False -> not survived
    u = np.clip(np.nan_to_num(x, nan=0.0, posinf=0.0), _LO, _HI) / _HI
    z = MODEL["intercept"] + u @ _LIN + np.einsum("...i,ij,...j->...", u, _QUAD, u)
    p = np.where(inside, 1.0 / (1.0 + np.exp(z)), 0.0)    # z is the log-odds of breaking
    return float(p) if p.ndim == 0 else p


def limit(axis, level=SURVIVAL_DEFAULT / 100.0, **others):
    """Largest value of one axis that still survives at `level`, the others held fixed."""
    hi = float(_HI[AXES.index(axis)])
    grid = np.linspace(0.0, hi, 2001)
    ok = survival(**{**others, axis: grid}) >= level
    if ok.all():
        return hi
    return float(grid[max(int(np.argmin(ok)) - 1, 0)])


@functools.lru_cache(maxsize=None)
def axis_limits(level=SURVIVAL_DEFAULT / 100.0):
    """(vz, vh, tilt, rate): beyond any of these a touchdown fails whatever the rest is.

    Each is the largest value that still passes with the most favourable other three, so
    passing all four is necessary but not sufficient.
    """
    out = {}
    for k, a in enumerate(AXES):
        grid = [np.linspace(0.0, hi, 201 if j == k else 7) for j, hi in enumerate(_HI)]
        ok = survival(**dict(zip(AXES, np.meshgrid(*grid, indexing="ij")))) >= level
        passes = ok.any(axis=tuple(j for j in range(len(AXES)) if j != k))
        out[a] = float(grid[k][passes].max()) if passes.any() else 0.0
    return out["vz"], out["vh"], out["tilt"], out["rate"]
