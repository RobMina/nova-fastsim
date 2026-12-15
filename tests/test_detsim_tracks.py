"""Stepped tracks (Settings.track_stoch): straggling, Highland scattering over the accumulated path, muon decay at
rest, and the expected path's mean Michel deposit."""

from dataclasses import replace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

ds = pytest.importorskip("novafastsim_detsim")
testing = pytest.importorskip("hepsimlib.testing")
from novafastsim_detsim import config, deposits, reco, sim  # noqa: E402

GEOM = ds.Geometry(n_planes=128, n_cells=96)
DET0 = ds.Detector(GEOM)
DET = ds.Detector(GEOM, replace(DET0.settings, track_stoch=True))
BASE = ds.default_params(GEOM)
M_MU = 105.6583755


def params(dtype="float64", over=None):
    p = ds.to_device(BASE, dtype)
    p.update({k: jnp.asarray(v, p["x0"].dtype) for k, v in (over or {}).items()})
    return p


def muon(T, pdg=-13, vtx=(1.0, 0.5, 30.0), dtype=jnp.float64):
    p = np.sqrt((T + M_MU) ** 2 - M_MU ** 2)
    return ds.make([pdg], [list(vtx)], [[0.0, 0.0, p]], dtype=dtype)


def draws(det, p, ev, n, seed=0):
    keys = jax.random.split(jax.random.PRNGKey(seed), n)
    return jax.vmap(lambda k: sim.sampled_deposits(det, p, ev, k))(keys)


def test_off_by_default_and_electrons_unchanged():
    assert DET0.settings.track_stoch is False
    e = ds.make([11], [[1.0, 0.5, 30.0]], [[0.0, 0.0, 1500.0]], dtype=jnp.float64)
    a, b = sim.expected(DET0, params(), e), sim.expected(DET, params(), e)
    np.testing.assert_allclose(np.asarray(b.edep), np.asarray(a.edep), rtol=1e-12, atol=1e-12)


def test_stopping_mu_plus_gains_a_michel_and_closes_energy():
    T = 400.0                                                       # stops well inside
    r = draws(DET, params(), muon(T), 48)
    extra = np.asarray(r.diag["e_total"]) - T
    assert np.all(extra > 0.0) and np.all(extra < deposits.MICHEL_EMAX + 1.0)
    assert extra.mean() == pytest.approx(deposits.MICHEL_MEAN, rel=0.15)
    tot = np.asarray(r.diag["e_scint"] + r.diag["e_inert"] + r.diag["e_absorber"] + r.diag["e_outside"])
    np.testing.assert_allclose(tot, np.asarray(r.diag["e_total"]), rtol=1e-6)
    e = sim.expected(DET, params(), muon(T))
    assert float(e.diag["e_total"]) - T == pytest.approx(deposits.MICHEL_MEAN, rel=1e-6)


def test_mu_minus_capture_fraction():
    r = draws(DET, params(over={"mu_capture_mix": 0.5}), muon(400.0, pdg=13), 120, seed=3)
    decayed = np.asarray(r.diag["e_total"]) - 400.0 > 1.0
    assert decayed.mean() == pytest.approx(0.5, abs=0.15)


def test_straggling_keeps_the_mean_loss_and_spreads_it():
    T = 3000.0                                                      # passes through
    r = draws(DET, params(over={"track_ms_scale": 0.0}), muon(T), 48, seed=5)
    e = sim.expected(DET0, params(), muon(T))
    s = np.asarray(r.diag["e_scint"])
    assert s.mean() == pytest.approx(float(e.diag["e_scint"]), rel=0.03)
    assert s.std() > 0.005 * s.mean()
    r0 = draws(DET, params(over={"track_ms_scale": 0.0, "track_xi_scale": 0.0}), muon(T), 4, seed=5)
    # a step takes the material of its midpoint, so the last partial step at the envelope's exit counts in full
    np.testing.assert_allclose(np.asarray(r0.diag["e_scint"]), float(e.diag["e_scint"]), rtol=5e-3)


def test_scattering_follows_highland_over_the_path():
    T, L = 5000.0, 400.0
    p = params(over={"track_xi_scale": 0.0})
    ev = muon(T, vtx=(0.0, 0.0, 10.0))
    keys = jax.random.split(jax.random.PRNGKey(11), 200)
    k = int(L / DET.settings.track_step)
    xs = jax.vmap(lambda kk: deposits.stepped_tracks(DET, p, sim.tables(jnp.float64), ev, kk)[0].p1[0, k - 1, 0])(keys)
    t = L / float(p["x0"])
    pmom = np.sqrt((T + M_MU) ** 2 - M_MU ** 2) - 0.5 * 2.0 * float(p["rho_stop"]) * L    # momentum near mid-path
    theta = 13.6 / pmom * np.sqrt(t) * (1.0 + 0.038 * np.log(t))
    assert np.std(np.asarray(xs)) == pytest.approx(theta * L / np.sqrt(3.0), rel=0.2)


def test_gradient_wrt_track_parameters_at_fixed_key():
    keys = ["track_xi_scale", "track_ms_scale", "rho_stop"]
    g = ds.Geometry(n_planes=48, n_cells=40)
    det = ds.Detector(g, replace(ds.Detector(g).settings, track_stoch=True))
    base = ds.default_params(g)
    key = jax.random.PRNGKey(2)

    def f(theta):
        p = ds.to_device(base, "float64")
        p.update({k: theta[i] for i, k in enumerate(keys)})
        q = reco.readout_charge(sim.sampled_deposits(det, p, muon(1500.0, vtx=(2.0, -3.0, 20.0)), key))
        return reco.visible_energy(det, p, q)

    testing.assert_gradient(f, jnp.array([1.0, 1.0, float(base["rho_stop"])]), rel_step=1e-7, rtol=1e-4)



def test_gradient_wrt_x0_is_finite_when_steps_leave_the_material():
    # a 1.5 GeV muon crosses the short detector, so its last steps have no material (zero path in X0): the Highland
    # angle's sqrt must not send a NaN back into x0 through those steps
    g = ds.Geometry(n_planes=48, n_cells=40)
    det = ds.Detector(g, replace(ds.Detector(g).settings, track_stoch=True))
    base = ds.default_params(g)
    key = jax.random.PRNGKey(2)

    def f(x0):
        p = ds.to_device(base, "float64")
        p["x0"] = x0
        q = reco.readout_charge(sim.sampled_deposits(det, p, muon(1500.0, vtx=(2.0, -3.0, 20.0)), key))
        return reco.visible_energy(det, p, q)

    assert np.isfinite(float(jax.grad(f)(jnp.asarray(float(base["x0"])))))

def test_float32_draw():
    r = sim.sampled_deposits(DET, params("float32"), muon(400.0, dtype=jnp.float32), jax.random.PRNGKey(1))
    assert r.edep.dtype == jnp.float32
    d = {k: float(v) for k, v in r.diag.items()}
    assert d["e_scint"] + d["e_inert"] + d["e_absorber"] + d["e_outside"] == pytest.approx(d["e_total"], rel=1e-4)
