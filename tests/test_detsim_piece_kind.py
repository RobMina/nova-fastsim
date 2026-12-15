"""Settings.stoch_as_shower (study MU2e): stochastic pieces stop and quench as shower particles."""

from dataclasses import replace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

ds = pytest.importorskip("novafastsim_detsim")
from novafastsim_detsim import config, deposits, sim  # noqa: E402

GEOM = ds.Geometry(n_planes=128, n_cells=96)
OFF = ds.Detector(GEOM, replace(ds.Detector(GEOM).settings, n_stoch=192))
ON = ds.Detector(GEOM, replace(OFF.settings, stoch_as_shower=True))
BASE = ds.default_params(GEOM)
T_KIN = np.hypot(2000.0, 0.51099895) - 0.51099895
KEY = jax.random.PRNGKey(5)


def params(over=None, dtype="float64"):
    p = ds.to_device(BASE, dtype)
    p.update({k: jnp.asarray(v, p["x0"].dtype) for k, v in (over or {}).items()})
    return p


def electron(dtype=jnp.float64):
    return ds.make([11], [[1.0, 0.7, 30.0]], [[0.0, 0.0, 2000.0]], dtype=dtype)


def diag(det, p, dtype=jnp.float64):
    r = sim.sampled_deposits(det, p, electron(dtype), KEY)
    return r, {k: float(v) for k, v in r.diag.items()}


def test_off_by_default():
    assert ds.Detector(GEOM).settings.stoch_as_shower is False


def test_pieces_are_shower_kind_only_with_the_switch():
    p = params({"stoch_frac": 1.0})
    tabs = sim.tables(jnp.float64)
    for det, kind in ((OFF, deposits.TRACK), (ON, deposits.SHOWER)):
        seg = deposits.sampled_from_particles(det, p, tabs, electron(), KEY)
        live = np.asarray(seg.mask) & (np.asarray(seg.edep) > 0)
        assert live.sum() > 10
        assert set(np.unique(np.asarray(seg.kind)[live])) == {kind}


def test_same_deposits_when_the_shower_scale_is_one():
    p = params({"stoch_frac": 0.8, "shower_inert_scale": 1.0})
    r0, d0 = diag(OFF, p)
    r1, d1 = diag(ON, p)
    np.testing.assert_allclose(np.asarray(r1.edep), np.asarray(r0.edep), rtol=1e-12, atol=1e-12)
    assert d1["e_inert"] == pytest.approx(d0["e_inert"], rel=1e-12)


def test_energy_closes_with_the_switch():
    _, d = diag(ON, params({"stoch_frac": 0.8, "shower_inert_scale": 1.4}))
    assert d["e_total"] == pytest.approx(T_KIN, rel=1e-9)
    assert d["e_scint"] + d["e_inert"] + d["e_absorber"] + d["e_outside"] == pytest.approx(T_KIN, rel=1e-6)


def test_scintillator_share_follows_the_shower_inert_scale():
    lo, hi = {"stoch_frac": 1.0, "shower_inert_scale": 1.0}, {"stoch_frac": 1.0, "shower_inert_scale": 1.5}
    assert diag(OFF, params(hi))[1]["e_scint"] == pytest.approx(diag(OFF, params(lo))[1]["e_scint"], rel=1e-12)
    assert diag(ON, params(hi))[1]["e_scint"] < 0.97 * diag(ON, params(lo))[1]["e_scint"]


@pytest.mark.parametrize("sd", [2.3, 4.5])
def test_visible_energy_follows_shower_dedx(sd):
    p = params({"stoch_frac": 1.0, "shower_dedx": sd})
    opt = config.optics(p)
    q = 1.0 / (1.0 + float(opt.birks_kb) * sd / 10.0 + float(opt.birks_kc) * (sd / 10.0) ** 2)
    r, _ = diag(ON, p)
    assert float(r.evis.sum() / r.edep.sum()) == pytest.approx(q, rel=1e-9)
    r_off, _ = diag(OFF, p)
    r_off2, _ = diag(OFF, params({"stoch_frac": 1.0, "shower_dedx": sd + 1.0}))
    assert float(r_off.evis.sum()) == pytest.approx(float(r_off2.evis.sum()), rel=1e-12)   # pieces ignore it


def test_gradients_finite_with_the_switch():
    names = ("shower_inert_scale", "shower_dedx", "stoch_len", "stoch_frac")
    p = params({"stoch_frac": 0.8})

    def f(x):
        q = dict(p)
        q.update(dict(zip(names, x)))
        r = sim.sampled_deposits(ON, q, electron(), KEY)
        return jnp.sum(r.evis) + jnp.sum(r.pe) * 1e-3

    g = np.asarray(jax.grad(f)(jnp.asarray([float(p[n]) for n in names])))
    assert np.all(np.isfinite(g))
    assert g[0] < 0 and g[1] < 0           # more inert stopping and more quenching: less visible energy


def test_float32_closes_and_quenches_at_shower_dedx():
    # float32 and float64 draw different random numbers from one key, so the check is within float32
    p = params({"stoch_frac": 1.0, "shower_inert_scale": 1.3, "shower_dedx": 2.3}, "float32")
    opt = config.optics(p)
    q = 1.0 / (1.0 + float(opt.birks_kb) * 0.23 + float(opt.birks_kc) * 0.23 ** 2)
    r, d = diag(ON, p, jnp.float32)
    assert r.evis.dtype == jnp.float32
    assert d["e_scint"] + d["e_inert"] + d["e_absorber"] + d["e_outside"] == pytest.approx(T_KIN, rel=1e-4)
    assert float(r.evis.sum() / r.edep.sum()) == pytest.approx(q, rel=1e-5)
