"""Tests of landsim_api.py - the interface other front ends (the Daidalos
diagnostic console) run the simulations through.

    python -m pytest test_landsim_api.py
"""
import json
import os
import subprocess
import sys

import landsim_api as api
import tvc_sim

HERE = os.path.dirname(os.path.abspath(__file__))


def test_describe_lists_every_field_once():
    d = api.describe()
    assert d["api"] == api.API_VERSION
    keys = [f["key"] for g in d["groups"] for f in g["fields"]]
    assert len(keys) == len(set(keys)), "a field is in two groups"
    for _l, key, _d, _u, _h in api.API_FIELDS:
        assert key in keys or key in api.HIDDEN, key
    groups = {g["id"] for g in d["groups"]}
    for m in d["modes"]:
        assert m["id"] in api.RUNNERS
        assert set(m["groups"]) <= groups, m["id"]
    for c in d["choices"]:
        assert c["kind"] in ("bool", "enum")


def test_defaults_build_the_default_config():
    cfg = api.tvc_config_from(api.Values())
    assert cfg.gross_mass == 2.85 and cfg.motor == "long" and cfg.fins
    # every environment field reaches the config unchanged
    for _l, attr, _u, _n in tvc_sim.ENV_FIELDS:
        assert getattr(cfg, attr) == getattr(tvc_sim.TvcConfig, attr), attr


def test_values_are_read_like_a_person_types_them():
    v = api.Values({"mass": " 3,1 ", "gim_s_full": "0.02"},
                   {"fins": "false", "twd_comp": "1", "motor": "short"})
    cfg = api.tvc_config_from(v)
    assert cfg.gross_mass == 3.1 and cfg.gim_s_full == 0.02
    assert not cfg.fins and cfg.twd_comp and cfg.motor == "short"
    try:
        api.tvc_config_from(api.Values({"mass": "abc"}))
    except ValueError as exc:
        assert "mass" in str(exc)
    else:
        raise AssertionError("a bad number must name its field")


def test_run_info_and_bad_mode(tmp_path):
    r = api.run({"mode": "info", "out_dir": str(tmp_path / "i")})
    assert r["ok"] and "impulse" in r["motor"]
    assert json.load(open(tmp_path / "i" / "result.json"))["mode"] == "info"
    r = api.run({"mode": "nonsense", "out_dir": str(tmp_path / "x")})
    assert not r["ok"] and "unknown mode" in r["error"]


def test_command_line_protocol(tmp_path):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"mode": "single", "out_dir": str(tmp_path / "s")}))
    p = subprocess.run([sys.executable, os.path.join(HERE, "landsim_api.py"), "run", str(spec)],
                       capture_output=True, text=True, cwd=HERE, timeout=600)
    assert p.returncode == 0, p.stdout + p.stderr
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("@@RESULT ")][-1]
    r = json.load(open(line.split(" ", 1)[1]))
    assert r["ok"] and r["headline"] and len(r["out"]) == tvc_sim.N_OUT
