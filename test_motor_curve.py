"""Tests of motor_curve.py: reading, cleaning and installing a new nominal curve."""
import json
import math
import os
import shutil
import subprocess
import sys

import pytest

import landsim
import landsim_api
import motor_curve as mc
import tvc_sim

HERE = os.path.dirname(os.path.abspath(__file__))


def fire(n=2000, lead=0.7, burn=2.2, peak=130.0):
    """A static-fire record: 0.7 s of nothing, a burn, drift below zero afterwards."""
    rows = []
    for i in range(n):
        t = i * 4.0 / n
        x = (t - lead) / burn
        f = peak * math.sin(math.pi * x) ** 0.5 if 0.0 < x < 1.0 else -0.2
        rows.append((t, f))
    return rows


def test_clean_keeps_the_impulse_and_starts_at_onset():
    rows = fire()
    want = mc.impulse([(t, max(f, 0.0)) for t, f in rows])
    c = mc.clean(rows)
    assert len(c) <= mc.MAX_POINTS and c[0] == [0.0, 0.0] and c[-1][1] == 0.0
    assert abs(mc.impulse(c) / want - 1.0) < 0.003
    assert abs(c[-1][0] - 2.2) < 0.05                      # the 0.7 s of waiting is gone
    m = landsim.Motor.from_curve(c)
    assert abs(m.peak_thrust / 130.0 - 1.0) < 0.03


@pytest.mark.parametrize("text", [
    "time,thrust\n" + "\n".join(f"{t:.4f},{f:.3f}" for t, f in fire(200)),
    "Time [ms];Thrust [N]\n" + "\n".join(f"{t * 1000:.1f};{f:.3f}".replace(".", ",")
                                         for t, f in fire(200)),
    "# stand 3\n" + "\n".join(f"{t:.4f}\t{f:.3f}" for t, f in fire(200)),
    "\n".join(f"{t:.4f} {f:.3f}" for t, f in fire(200)),
], ids=("header", "ms-semicolon-comma", "tabs", "blanks"))
def test_every_table_format_gives_the_same_motor(tmp_path, text):
    p = tmp_path / "c.csv"
    p.write_text(text, encoding="utf-8")
    rows, _ = mc.read_curve(str(p))
    assert abs(mc.impulse(mc.clean(rows)) / mc.impulse(mc.clean(fire(200))) - 1.0) < 0.002


def test_eng_and_rse(tmp_path):
    p = tmp_path / "m.eng"
    p.write_text("; comment\nX1 54 200 0 0.28 0.6 ME\n0.1 100\n1.0 120\n2.0 0\n")
    rows, prop = mc.read_curve(str(p))
    assert prop == 0.28 and rows[0] == (0.0, 0.0) and len(rows) == 4
    p = tmp_path / "m.rse"
    p.write_text('<engine-database><engine-list><engine propWt="281.">'
                 '<data><eng-data f="0." t="0."/><eng-data f="99" t="0.1"/></data>'
                 '</engine></engine-list></engine-database>')
    rows, prop = mc.read_curve(str(p))
    assert abs(prop - 0.281) < 1e-9 and rows[1] == (0.1, 99.0)


def test_nonsense_is_refused():
    for rows in ([(0, 1), (1, 1)], [(0, 0)] * 5, [(0, 1), (2, 1), (1, 1), (3, 0)],
                 [(0, 1), (1, float("nan")), (2, 1), (3, 0)],
                 [(1000.0 * t, f) for t, f in fire(200)]):
        with pytest.raises(ValueError):
            mc.clean(rows)


def test_installed_motor_reaches_every_tool(tmp_path):
    for f in os.listdir(HERE):
        if f.endswith((".py", ".json")):
            shutil.copy(os.path.join(HERE, f), tmp_path)
    (tmp_path / "fire.csv").write_text("\n".join(f"{t},{f}" for t, f in fire()))
    env = {k: v for k, v in os.environ.items() if k != "LANDSIM_BUILTIN_MOTOR"}

    def py(*a):
        r = subprocess.run([sys.executable, *a], cwd=tmp_path, env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        return r.stdout
    r = subprocess.run([sys.executable, "motor_curve.py", "install", "fire.csv"], cwd=tmp_path,
                       env=env, capture_output=True, text=True)
    assert r.returncode == 2 and "--propellant" in r.stderr
    py("motor_curve.py", "install", "fire.csv", "--propellant", "0.25")
    out = json.loads(py("-c", """
import json, landsim, tvc_sim, landsim_api as a, landsim_export as e
c = [tvc_sim.TvcConfig(), a.tvc_config_from(a.Values()), e.config_from_vehicle({})]
print(json.dumps([[x.motor, x.tables()[0].total_impulse, x.propellant] for x in c]
                 + [["nominal", landsim.Config().motor.total_impulse, 0.25]]))"""))
    want = mc.impulse(mc.clean(fire()))
    for motor, imp, prop in out:
        assert motor == "nominal" and abs(imp - want) < 0.01 and prop == 0.25
    py("motor_curve.py", "remove")
    assert "built in" in py("motor_curve.py", "show")


def test_api_defaults_are_the_models():
    """The GUI's typed-in defaults once drifted from the model (gimbal arm, gains)."""
    c = landsim_api.tvc_config_from(landsim_api.Values())
    m = tvc_sim.TvcConfig(n_boosters=0).with_gains(tvc_sim.load_gains(
        os.path.join(HERE, "tvc_gains.json")))
    for k in ("l_gimbal", "l_cp", "cn_alpha", "gross_mass", "propellant", "cd", "wn", "zeta",
              "wn_fin", "zeta_fin", "roll_gain", "sched_tvc", "sched_fin", "servo_speed",
              "servo_accel", "fin_arm", "mmoi_transverse", "mmoi_roll"):
        assert getattr(c, k) == pytest.approx(getattr(m, k), rel=0.01), k
