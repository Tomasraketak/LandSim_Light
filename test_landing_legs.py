"""Tests of landing_legs.py and of the touchdown criterion built on it.

    python -m pytest test_landing_legs.py
"""
import numpy as np
import pytest

import landing_legs as legs
import landsim_api as api
import tvc_sim
from tvc_sim import TvcConfig, score_flight


def flight(vz, vh=0.0, tilt=0.0, rate=0.0):
    out = np.zeros(tvc_sim.N_OUT)
    out[1:5] = vz, vh, tilt, rate
    return out


def landed(cfg, *touchdown):
    return score_flight(cfg, flight(*touchdown))[0] == 1.0


def test_faster_descent_never_passes_more_easily():
    vz = np.linspace(0.0, 4.0, 201)
    for tilt in (0.0, 4.0, 8.0, 12.0):
        for vh in (0.0, 0.5, 1.5):
            for rate in (0.0, 60.0):
                ok = legs.survival(vz, vh, tilt, rate) >= 0.9
                assert not np.any(ok[1:] & ~ok[:-1]), (tilt, vh, rate)


def test_tilt_and_drift_cost_vertical_speed():
    """A dead level touchdown puts the motor on the ground a little earlier, so a few
    degrees of tilt may gain about 0.2 m/s; past that, tilt and drift only cost."""
    def v(vh, tilt):
        return legs.limit("vz", 0.9, vh=vh, tilt=tilt)
    assert v(0.0, 4.0) - v(0.0, 0.0) < 0.25
    for vh in (0.0, 0.5, 1.0):
        lim = [v(vh, t) for t in (4.0, 6.0, 8.0, 10.0, 12.0)]
        assert lim == sorted(lim, reverse=True), vh
    for tilt in (2.0, 6.0, 12.0):
        lim = [v(vh, tilt) for vh in (0.5, 1.0, 1.5)]
        assert lim == sorted(lim, reverse=True), tilt


def test_outside_the_simulated_range_is_a_failure():
    hi = {a: legs.MODEL["domain"][a][1] for a in legs.AXES}
    assert legs.survival(0.1) > 0.99
    assert legs.survival(hi["vz"] + 0.01) == 0.0
    assert legs.survival(1.0, tilt=hi["tilt"] + 0.1) == 0.0
    assert legs.survival(1.0, vh=hi["vh"] + 0.1) == 0.0
    assert legs.survival(float("nan")) == 0.0
    assert legs.survival(float("inf")) == 0.0


def test_scalar_and_array_agree_and_signs_do_not_matter():
    a = legs.survival(np.array([1.0, 2.8]), 0.4, 3.0, 10.0)
    assert a.shape == (2,)
    assert a[1] == pytest.approx(legs.survival(-2.8, -0.4, 3.0, -10.0))


def test_limit_sits_on_the_pass_mark():
    v = legs.limit("vz", 0.9, vh=0.4, tilt=4.0)
    assert legs.survival(v, 0.4, 4.0) >= 0.9 > legs.survival(v + 0.01, 0.4, 4.0)


def test_axis_limits_contain_every_landing():
    rng = np.random.default_rng(1)
    vz, tilt, vh, rate = (rng.random((4, 20000)).T * [4.0, 12.0, 1.5, 60.0]).T
    ok = legs.survival(vz, vh, tilt, rate) >= 0.9
    lim = legs.axis_limits(0.9)
    for x, hi in zip((vz, vh, tilt, rate), lim):
        assert x[ok].max() <= hi * 1.03          # to the coarseness of the search


def test_default_criterion_is_the_legs_at_90_percent():
    cfg = TvcConfig()
    assert cfg.leg_survival == 90.0
    assert api.tvc_config_from(api.Values()).leg_survival == 90.0
    v = legs.limit("vz", 0.9, vh=0.3, tilt=2.0, rate=5.0)
    assert landed(cfg, v - 0.05, 0.3, 2.0, 5.0)
    assert not landed(cfg, v + 0.05, 0.3, 2.0, 5.0)
    # the same speed does not pass with a lot of tilt and drift
    assert not landed(cfg, v - 0.05, 1.4, 11.0, 5.0)
    # a stricter mark asks for a softer touchdown
    assert not landed(TvcConfig(leg_survival=99.0), v - 0.05, 0.3, 2.0, 5.0)


def test_zero_brings_the_fixed_gates_back():
    cfg = api.tvc_config_from(api.Values({"leg_survival": "0"}))
    assert landed(cfg, 3.9, 0.4, 3.9, 29.0)
    assert not landed(cfg, 1.0, 0.6, 1.0, 1.0)
    camp = {"cfg": cfg}
    assert tvc_sim.cfg_gates(camp) == (4.0, 0.5, 4.0, 30.0)


def test_typing_a_fixed_gate_on_the_command_line_uses_the_gates():
    from types import SimpleNamespace as N
    none = dict(gate_vz=None, gate_vh=None, gate_tilt=None, gate_rate=None)
    f = tvc_sim.touchdown_criterion
    assert f(N(leg_survival=None, **none)) == {"leg_survival": 90.0}
    assert f(N(leg_survival=None, **{**none, "gate_vz": 3.0})) == {
        "leg_survival": 0.0, "gate_vz": 3.0}
    assert f(N(leg_survival=95.0, **{**none, "gate_vz": 3.0}))["leg_survival"] == 95.0


def test_old_campaigns_keep_the_gates_they_were_flown_under(tmp_path):
    cfg = TvcConfig(leg_survival=0.0)
    camp = {"cfg": cfg, "out": np.zeros((1, 1, 1, tvc_sim.N_OUT)), "h_grid": [150.0],
            "vx_grid": [0.0], "seeds": [1]}
    new = tvc_sim.save_campaign(camp, str(tmp_path / "new.npz"))
    assert tvc_sim.load_campaign(new)["cfg"].leg_survival == 0.0
    old = str(tmp_path / "old.npz")
    np.savez(old, out=camp["out"], h_grid=[150.0], vx_grid=[0.0], seeds=[1],
             cfg=np.array([repr(TvcConfig()).replace("leg_survival=90.0, ", "")],
                          dtype=object))
    assert tvc_sim.load_campaign(old)["cfg"].leg_survival == 0.0
