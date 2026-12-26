"""Exact, fail-closed shapes for muon samples: ``Settings.primary_brem = False`` (no brem slots on primary tracks;
primary electron tracks are reported) and ``Settings.brem_photon_capacity`` (only the live brem photons are converted
and stepped, with the random numbers of all their slots). A muon event gives the response, hits and gradients of the
plain settings; what they would change is reported, never hidden."""

from dataclasses import replace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

ds = pytest.importorskip("novafastsim_detsim")
from novafastsim_detsim import deposits, sim  # noqa: E402

GEOM = ds.Geometry(n_planes=64, n_cells=48)
MU2 = ds.Detector(GEOM, replace(ds.Settings(), track_stoch=True, subcritical_tracks=True, shower_containment=0.01,
                                shower_r_cap=3.5, n_delta=8, n_brem=3, secondary_steps=24, secondary_step=2.0,
                                n_stoch=64, n_shower_photons=64, stoch_as_shower=True, quench_own_dedx=True))
BASE = ds.default_params(GEOM)
ME, MMU = 0.51099895, 105.6583755
FIELDS = ("edep", "evis", "pe", "time", "adc", "p_hit")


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
    a, b = mom(600.0, MMU), mom(120.0, MMU)
    return ds.make([-13, 13], [[-10.0, 8.0, 25.0], [4.0, -6.0, 60.0]], [[0.3 * a, 0.0, a], [0.0, 0.1 * b, b]],
                   dtype=dtype)


def with_electron(dtype, T=40.0):
    """The muons and a sub-critical electron (a track that emits brem photons)."""
    mu, pe = muons(dtype), mom(T, ME)
    e = ds.make([11], [[2.0, 3.0, 45.0]], [[0.0, 0.0, pe]], dtype=dtype)
    return ds.Particles(*(jnp.concatenate([a, b]) for a, b in zip(mu, e)))


def shaped(**kw):
    return ds.Detector(GEOM, replace(MU2.settings, **kw))


def assert_same(got, ref, rtol):
    for f in FIELDS:
        a, b = np.asarray(getattr(got, f)), np.asarray(getattr(ref, f))
        np.testing.assert_allclose(a, b, rtol=rtol, atol=1e-3 * rtol * max(float(np.abs(b).max()), 1e-30))


def brem_photons(dtype):
    """Six brem-like photons, four of them live."""
    k = np.array([3.0, 8.0, 0.0, 15.0, 0.0, 30.0])
    mask = np.array([True, True, False, True, False, True])
    v = [[1.0 * i, -2.0, 30.0 + 5.0 * i] for i in range(6)]
    m = [[0.1 * x, 0.0, x] for x in k]
    return ds.make([22] * 6, v, m, mask=mask, dtype=dtype), np.flatnonzero(mask)


@pytest.mark.parametrize("dtype,rtol", [(jnp.float64, 1e-9), (jnp.float32, 2e-3)])   # two jits: fusion round-off
def test_muons_need_no_primary_brem(dtype, rtol):
    p, ev, key = params(dtype), muons(dtype), jax.random.PRNGKey(7)
    ref = sim.sampled_deposits(MU2, p, ev, key)
    for det in (shaped(primary_brem=False), shaped(primary_brem=False, brem_photon_capacity=16)):
        got = sim.sampled_deposits(det, p, ev, key)
        assert int(got.diag["brem_overflow"]) == 0
        assert int(got.diag.get("brem_photon_overflow", 0)) == 0
        assert_same(got, ref, rtol)
    assert float(ref.edep.sum()) > 50.0


def test_primary_electron_tracks_are_reported():
    p, ev, key = params(jnp.float64), with_electron(jnp.float64), jax.random.PRNGKey(7)
    assert bool(deposits._track_use(MU2, p, ev)[2])                       # the electron is a track
    r = sim.sampled_deposits(shaped(primary_brem=False), p, ev, key)
    assert int(r.diag["brem_overflow"]) == 1


@pytest.mark.parametrize("dtype,rtol", [(jnp.float64, 1e-12), (jnp.float32, 1e-5)])
def test_kept_brem_photons_give_the_same_segments(dtype, rtol):
    p, tabs, key = params(dtype), sim.tables(dtype), jax.random.PRNGKey(11)
    ph, live = brem_photons(dtype)
    ref = deposits._brem_photon_segments(MU2, p, tabs, ph, key, 24, 2.0)
    for cap, kept in ((5, live), (2, live[:2])):
        diag = {"brem_photon_overflow": jnp.zeros((), jnp.int32), "e_brem_photon_dropped": jnp.zeros((), dtype)}
        got = deposits._brem_photon_segments(shaped(brem_photon_capacity=cap), p, tabs, ph, key, 24, 2.0, diag)
        n = len(kept)
        assert int(diag["brem_photon_overflow"]) == len(live) - n
        _, k = deposits._unit(ph.momentum)
        np.testing.assert_allclose(float(diag["e_brem_photon_dropped"]), float(np.asarray(k)[live[n:]].sum()),
                                   rtol=1e-6)
        for a, b in zip(got, ref):
            a, b = np.asarray(a), np.asarray(b)
            if a.dtype.kind in "biu":
                np.testing.assert_array_equal(a[:n], b[kept])
            else:
                np.testing.assert_allclose(a[:n], b[kept], rtol=rtol, atol=rtol * max(float(np.abs(b).max()), 1.0))
        assert not np.asarray(got.mask)[n:].any() and not np.asarray(got.edep)[n:].any()
    assert float(np.asarray(ref.edep).sum()) > 0.0


@pytest.mark.parametrize("dtype,rtol", [(jnp.float64, 1e-9), (jnp.float32, 2e-3)])
def test_brem_photon_capacity_keeps_the_response(dtype, rtol):
    p, ev, key = params(dtype), with_electron(dtype), jax.random.PRNGKey(7)
    ref = sim.sampled_deposits(MU2, p, ev, key)
    got = sim.sampled_deposits(shaped(brem_photon_capacity=24), p, ev, key)
    assert int(got.diag["brem_photon_overflow"]) == 0 and float(got.diag["e_brem_photon_dropped"]) == 0.0
    assert_same(got, ref, rtol)
    one = sim.sampled_deposits(shaped(brem_photon_capacity=1), p, ev, key)        # the event has live brem photons
    assert int(one.diag["brem_photon_overflow"]) > 0 and float(one.diag["e_brem_photon_dropped"]) > 0.0


def test_the_read_out_and_gradients_are_kept():
    p, ev, key = params(jnp.float64), muons(jnp.float64), jax.random.PRNGKey(7)
    det = shaped(primary_brem=False, brem_photon_capacity=16)
    _, h0 = sim.sampled(MU2, p, ev, key)
    r, h = sim.sampled(det, p, ev, key)
    assert int(r.diag["brem_overflow"]) == 0
    np.testing.assert_array_equal(np.asarray(h.hit), np.asarray(h0.hit))
    names = ("optics.yield_per_mev", "track_xi_scale", "track_ms_scale")

    def f(theta, d):
        q = dict(p)
        q.update({n: theta[i] for i, n in enumerate(names)})
        return jnp.sum(sim.sampled_deposits(d, q, ev, key).pe)

    theta = jnp.stack([p[n] for n in names])
    g0 = jax.jit(jax.grad(lambda t: f(t, MU2)))(theta)
    g1 = jax.jit(jax.grad(lambda t: f(t, det)))(theta)
    assert np.all(np.asarray(g0[:2]) != 0.0)
    np.testing.assert_allclose(np.asarray(g1), np.asarray(g0), rtol=1e-9, atol=1e-12 * float(np.abs(g0).max()))


@pytest.mark.parametrize("bad", [-1, True, 2.5])
def test_bad_brem_photon_capacity_is_refused(bad):
    with pytest.raises(ValueError, match="brem_photon_capacity"):
        sim.sampled_deposits(shaped(brem_photon_capacity=bad), params(jnp.float64), muons(jnp.float64),
                             jax.random.PRNGKey(7))


@pytest.mark.parametrize("bad", [None, "False"])   # not 0 or 1: equal to a bool, they would reuse its cached trace
def test_bad_primary_brem_is_refused(bad):
    with pytest.raises(ValueError, match="primary_brem"):
        sim.sampled_deposits(shaped(primary_brem=bad), params(jnp.float64), muons(jnp.float64), jax.random.PRNGKey(7))


def test_shapes_without_diagnostics_are_refused():
    p, ev, tabs, key = params(jnp.float64), muons(jnp.float64), sim.tables(jnp.float64), jax.random.PRNGKey(7)
    with pytest.raises(ValueError, match="primary_brem"):
        deposits.sampled_blocks(shaped(primary_brem=False), p, tabs, ev, key)
    ph, _ = brem_photons(jnp.float64)
    with pytest.raises(ValueError, match="brem_photon_capacity needs a diagnostics dict"):
        deposits._brem_photon_segments(shaped(brem_photon_capacity=2), p, tabs, ph, key, 24, 2.0)
