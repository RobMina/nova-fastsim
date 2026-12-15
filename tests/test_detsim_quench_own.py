"""Settings.quench_own_dedx (study MU2f): pieces quench with their own dE/dx, the mean shower at minimum ionisation."""

from dataclasses import replace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

ds = pytest.importorskip("novafastsim_detsim")
from novafastsim_detsim import config, deposits, sim  # noqa: E402

GEOM = ds.Geometry(n_planes=128, n_cells=96)
D0 = ds.Detector(GEOM)
OFF = ds.Detector(GEOM, replace(D0.settings, n_stoch=192, stoch_as_shower=True))
ON = ds.Detector(GEOM, replace(OFF.settings, quench_own_dedx=True))
BASE = ds.default_params(GEOM)
T_KIN = np.hypot(2000.0, 0.51099895) - 0.51099895
KEY = jax.random.PRNGKey(5)


def params(over=None, dtype="float64"):
    p = ds.to_device(BASE, dtype)
    p.update({k: jnp.asarray(v, p["x0"].dtype) for k, v in (over or {}).items()})
    return p


def electron(dtype=jnp.float64):
    return ds.make([11], [[1.0, 0.7, 30.0]], [[0.0, 0.0, 2000.0]], dtype=dtype)


def birks(p, dedx):
    opt = config.optics(p)
    return 1.0 / (1.0 + float(opt.birks_kb) * dedx / 10.0 + float(opt.birks_kc) * (dedx / 10.0) ** 2)


def mip(p):
    return float(p["rho_scint"] * p["stoch_dedx"] / p["rho_stop"])


def test_off_by_default():
    assert D0.settings.quench_own_dedx is False


def test_pieces_are_piece_kind_only_with_the_switch():
    p, tabs = params({"stoch_frac": 1.0}), sim.tables(jnp.float64)
    for det, kind in ((OFF, deposits.SHOWER), (ON, deposits.PIECE)):
        seg = deposits.sampled_from_particles(det, p, tabs, electron(), KEY)
        live = np.asarray(seg.mask) & (np.asarray(seg.edep) > 0)
        assert live.sum() > 10 and set(np.unique(np.asarray(seg.kind)[live])) == {kind}


def test_deposits_unchanged_and_pieces_keep_the_shower_inert_stopping():
    p = params({"stoch_frac": 0.8, "shower_inert_scale": 1.3})
    a = sim.sampled_deposits(OFF, p, electron(), KEY)
    b = sim.sampled_deposits(ON, p, electron(), KEY)
    np.testing.assert_allclose(np.asarray(b.edep), np.asarray(a.edep), rtol=1e-12, atol=1e-12)
    assert float(b.diag["e_inert"]) == pytest.approx(float(a.diag["e_inert"]), rel=1e-12)
    ea, eb = sim.expected(OFF, p, electron()), sim.expected(ON, p, electron())
    np.testing.assert_allclose(np.asarray(eb.edep), np.asarray(ea.edep), rtol=1e-12, atol=1e-12)


def test_mean_shower_quenches_at_minimum_ionisation_and_ignores_shower_dedx():
    for sd in (2.3, 6.0):
        p = params({"shower_dedx": sd})
        e = sim.expected(ON, p, electron())
        assert float(e.evis.sum() / e.edep.sum()) == pytest.approx(birks(p, mip(p)), rel=1e-9)
        e_off = sim.expected(OFF, p, electron())
        assert float(e_off.evis.sum() / e_off.edep.sum()) == pytest.approx(birks(p, sd), rel=1e-9)


def test_pieces_quench_with_their_own_dedx():
    p = params({"stoch_frac": 1.0, "shower_dedx": 9.0})
    r = sim.sampled_deposits(ON, p, electron(), KEY)
    ratio = float(r.evis.sum() / r.edep.sum())
    assert abs(ratio - birks(p, 9.0)) > 0.02                       # not shower_dedx
    assert ratio == pytest.approx(birks(p, mip(p)), abs=0.01)      # near minimum ionisation


def test_energy_closes():
    r = sim.sampled_deposits(ON, params({"stoch_frac": 0.8, "shower_inert_scale": 1.3}), electron(), KEY)
    d = {k: float(v) for k, v in r.diag.items()}
    assert d["e_total"] == pytest.approx(T_KIN, rel=1e-9)
    assert d["e_scint"] + d["e_inert"] + d["e_absorber"] + d["e_outside"] == pytest.approx(T_KIN, rel=1e-6)


def test_gradients_finite():
    names = ("shower_inert_scale", "stoch_len", "stoch_frac", "optics.birks_kb")
    p = params({"stoch_frac": 0.8})

    def f(x):
        q = dict(p)
        q.update(dict(zip(names, x)))
        return jnp.sum(sim.sampled_deposits(ON, q, electron(), KEY).evis)

    g = np.asarray(jax.grad(f)(jnp.asarray([float(p[n]) for n in names])))
    assert np.all(np.isfinite(g)) and g[3] < 0


def test_float32():
    p = params({"stoch_frac": 0.8}, "float32")
    e = sim.expected(ON, p, electron(jnp.float32))
    assert e.evis.dtype == jnp.float32
    assert float(e.evis.sum() / e.edep.sum()) == pytest.approx(birks(p, mip(p)), rel=1e-5)
    r = sim.sampled_deposits(ON, p, electron(jnp.float32), KEY)
    d = {k: float(v) for k, v in r.diag.items()}
    assert d["e_scint"] + d["e_inert"] + d["e_absorber"] + d["e_outside"] == pytest.approx(T_KIN, rel=1e-4)
