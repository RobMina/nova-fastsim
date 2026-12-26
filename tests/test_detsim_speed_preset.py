"""Speed presets (``config.SPEED_PRESETS``): per-sample capacities and the scan unroll. Every capacity fails closed,
so a preset gives the response, the hits and the gradients of the plain settings, or its diagnostics report what it
dropped (an electron's shower under the muon preset)."""

from dataclasses import replace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

ds = pytest.importorskip("novafastsim_detsim")
from novafastsim_detsim import config, sim  # noqa: E402

GEOM = ds.Geometry(n_planes=64, n_cells=48)
MU2 = ds.Detector(GEOM, replace(ds.Settings(), track_stoch=True, subcritical_tracks=True, shower_containment=0.01,
                                shower_r_cap=3.5, n_delta=8, n_brem=3, secondary_steps=24, secondary_step=2.0,
                                n_stoch=64, n_shower_photons=64, stoch_as_shower=True, quench_own_dedx=True))
BASE = ds.default_params(GEOM)
ME, MMU = 0.51099895, 105.6583755
FIELDS = ("edep", "evis", "pe", "time", "adc", "p_hit")
OVERFLOWS = ("capacity_overflow", "channel_overflow", "photon_overflow", "shower_overflow")


@pytest.fixture(autouse=True, scope="module")
def _free_executables():
    yield
    jax.clear_caches()


def params(dtype):
    p = ds.to_device(BASE, dtype)
    p["stoch_gamma_frac"] = jnp.asarray(0.1, p["x0"].dtype)
    return p


def mom(T, m):
    return np.sqrt((T + m) ** 2 - m ** 2)


def muons(dtype):
    """A 600 MeV through-going mu+ and a 120 MeV mu- that stops (a Michel electron or a capture)."""
    a, b = mom(600.0, MMU), mom(120.0, MMU)
    return ds.make([-13, 13], [[-10.0, 8.0, 25.0], [4.0, -6.0, 60.0]], [[0.3 * a, 0.0, a], [0.0, 0.1 * b, b]],
                   dtype=dtype)


def electron(dtype, T=800.0):
    pe = mom(T, ME)
    return ds.make([11], [[3.0, -5.0, 40.0]], [[0.1 * pe, 0.05 * pe, pe]], dtype=dtype)


def assert_same(got, ref, rtol):
    for f in FIELDS:
        a, b = np.asarray(getattr(got, f)), np.asarray(getattr(ref, f))
        np.testing.assert_allclose(a, b, rtol=rtol, atol=1e-3 * rtol * max(float(np.abs(b).max()), 1e-30))


def overflow(r):
    return {k: int(r.diag[k]) for k in OVERFLOWS if k in r.diag}


def test_presets_are_settings():
    names = {f for f in ds.Settings.__dataclass_fields__}
    assert set(config.SPEED_HIT_CAPACITY) == set(config.SPEED_PRESETS)
    for name, values in config.SPEED_PRESETS.items():
        assert set(values) <= names
        det = ds.speed_preset(MU2, name)
        assert all(getattr(det.settings, k) == v for k, v in values.items())
        assert det.geometry == MU2.geometry and det.settings.n_delta == MU2.settings.n_delta   # the rest unchanged
    with pytest.raises(ValueError, match="unknown speed preset"):
        ds.speed_preset(MU2, "pion")


@pytest.mark.parametrize("dtype,rtol", [(jnp.float64, 1e-9), (jnp.float32, 2e-3)])   # two jits: fusion round-off
def test_muon_preset_keeps_the_muons(dtype, rtol):
    p, ev, key = params(dtype), muons(dtype), jax.random.PRNGKey(7)
    ref = sim.sampled_deposits(MU2, p, ev, key)
    got = sim.sampled_deposits(ds.speed_preset(MU2, "muon"), p, ev, key)
    assert overflow(got) == {k: 0 for k in OVERFLOWS}
    assert float(got.diag["e_shower_dropped"]) == 0.0 and float(got.diag["e_photon_dropped"]) == 0.0
    assert float(ref.edep.sum()) > 50.0
    assert_same(got, ref, rtol)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_muon_preset_keeps_the_read_out(dtype):
    p, ev, key = params(dtype), muons(dtype), jax.random.PRNGKey(7)
    _, h0 = sim.sampled(MU2, p, ev, key)
    r, h = sim.sampled(ds.speed_preset(MU2, "muon"), p, ev, key)
    assert overflow(r) == {k: 0 for k in OVERFLOWS}
    sp = sim.sparse_hits(h, ds.SPEED_HIT_CAPACITY["muon"])
    assert int(sp.overflow) == 0
    a, b = np.asarray(h.hit).astype(bool), np.asarray(h0.hit).astype(bool)
    assert b.any() and int((a != b).sum()) <= (0 if dtype == jnp.float64 else 1)   # float32: a threshold at round-off


def test_muon_preset_reports_an_electron_shower():
    p, ev, key = params(jnp.float64), electron(jnp.float64), jax.random.PRNGKey(7)
    r = sim.sampled_deposits(ds.speed_preset(MU2, "muon"), p, ev, key)
    assert int(r.diag["shower_overflow"]) == 1
    np.testing.assert_allclose(float(r.diag["e_shower_dropped"]), 800.0, rtol=0.01)


@pytest.mark.parametrize("dtype,rtol", [(jnp.float64, 1e-9), (jnp.float32, 2e-3)])
def test_electron_preset_keeps_the_electron(dtype, rtol):
    small = ds.Detector(GEOM, replace(MU2.settings, n_long=16))    # a shower within the electron segment capacity
    p, ev, key = params(dtype), electron(dtype, 300.0), jax.random.PRNGKey(7)
    ref = sim.sampled_deposits(small, p, ev, key)
    got = sim.sampled_deposits(ds.speed_preset(small, "electron"), p, ev, key)
    assert overflow(got) == {k: 0 for k in ("capacity_overflow", "channel_overflow")}
    assert float(ref.edep.sum()) > 50.0
    assert_same(got, ref, rtol)


def test_muon_preset_keeps_the_gradients():
    p, ev, key = params(jnp.float64), muons(jnp.float64), jax.random.PRNGKey(7)
    names = ("optics.yield_per_mev", "track_xi_scale", "track_ms_scale")

    def f(theta, det):
        q = dict(p)
        q.update({n: theta[i] for i, n in enumerate(names)})
        return jnp.sum(sim.sampled_deposits(det, q, ev, key).pe)

    theta = jnp.stack([p[n] for n in names])
    g0 = jax.jit(jax.grad(lambda t: f(t, MU2)))(theta)
    g1 = jax.jit(jax.grad(lambda t: f(t, ds.speed_preset(MU2, "muon"))))(theta)
    assert np.all(np.asarray(g0[:2]) != 0.0)
    np.testing.assert_allclose(np.asarray(g1), np.asarray(g0), rtol=1e-9, atol=1e-12 * float(np.abs(g0).max()))
