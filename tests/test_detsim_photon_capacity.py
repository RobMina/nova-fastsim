"""The opt-in shower-photon capacity (``Settings.photon_capacity``): only the live shower photons of a call are
searched for a conversion and stepped, with the random numbers of all its slots, so the kept photons give the segments,
the response and the gradients they give without the capacity; live photons beyond it are reported, never hidden."""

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


def event(dtype):
    pe = np.sqrt((800.0 + ME) ** 2 - ME ** 2)
    pm = np.sqrt((600.0 + MMU) ** 2 - MMU ** 2)
    return ds.make([11, -13], [[3.0, -5.0, 40.0], [-10.0, 8.0, 25.0]], [[0.1 * pe, 0.05 * pe, pe], [0.3 * pm, 0.0, pm]],
                   dtype=dtype)


def capped(cap, **kw):
    return ds.Detector(GEOM, replace(MU2.settings, photon_capacity=cap, **kw))


def photons(dtype):
    """The shower photons of the test event: the electron's live slots, the muon's dead ones."""
    p, ev = params(dtype), event(dtype)
    prof = deposits.shower_profile(MU2, p, ev)
    ph, _ = deposits.shower_photons(MU2, p, ev, prof, jax.random.PRNGKey(3))
    live = np.flatnonzero(np.asarray(ph.mask).reshape(-1))
    assert 0 < live.size <= ph.pdg.size // 2
    return p, ph, live


def new_diag(dtype):
    return {"photon_overflow": jnp.zeros((), jnp.int32), "e_photon_dropped": jnp.zeros((), dtype)}


def assert_rows_match(got, ref, rows, n, rtol):
    """The first ``n`` rows of ``got`` are rows ``rows`` of ``ref``; the rest of ``got`` carries nothing."""
    for a, b in zip(got, ref):
        a, b = np.asarray(a), np.asarray(b)
        if a.dtype.kind in "biu":
            np.testing.assert_array_equal(a[:n], b[rows])
        else:
            np.testing.assert_allclose(a[:n], b[rows], rtol=rtol, atol=rtol * max(float(np.abs(b).max()), 1.0))
    assert not np.asarray(got.mask)[n:].any() and not np.asarray(got.edep)[n:].any()


@pytest.mark.parametrize("dtype,rtol", [(jnp.float64, 1e-12), (jnp.float32, 1e-5)])
def test_kept_photons_give_the_same_segments(dtype, rtol):
    p, ph, live = photons(dtype)
    tabs, key = sim.tables(dtype), jax.random.PRNGKey(11)
    ref = deposits._shower_photon_segments(MU2, p, tabs, ph, key)
    M, cap = ph.pdg.size, live.size + 3
    assert ref.edep.shape[0] == M
    diag = new_diag(dtype)
    got = deposits._shower_photon_segments(capped(cap), p, tabs, ph, key, diag)
    assert got.edep.shape[0] == cap < M
    assert int(diag["photon_overflow"]) == 0 and float(diag["e_photon_dropped"]) == 0.0
    assert float(jnp.sum(jnp.where(ref.mask, ref.edep, 0.0))) > 0.0
    assert_rows_match(got, ref, live, live.size, rtol)
    dead = np.setdiff1d(np.arange(M), live)                               # the dead slots carry nothing without it
    assert not np.asarray(ref.edep)[dead].any()


def test_photons_beyond_the_capacity_are_reported():
    p, ph, live = photons(jnp.float64)
    tabs, key = sim.tables(jnp.float64), jax.random.PRNGKey(11)
    ref = deposits._shower_photon_segments(MU2, p, tabs, ph, key)
    cap = live.size // 2
    diag = new_diag(jnp.float64)
    got = deposits._shower_photon_segments(capped(cap), p, tabs, ph, key, diag)
    assert int(diag["photon_overflow"]) == live.size - cap
    k = np.linalg.norm(np.asarray(ph.momentum).reshape(-1, 3), axis=1)[live]
    np.testing.assert_allclose(float(diag["e_photon_dropped"]), k[cap:].sum(), rtol=1e-12)
    assert_rows_match(got, ref, live[:cap], cap, 1e-12)                   # the first live photons are kept


@pytest.mark.parametrize("dtype,rtol", [(jnp.float64, 1e-9), (jnp.float32, 2e-3)])   # two jits: fusion round-off
def test_capacity_keeps_the_response(dtype, rtol):
    p, ev, key = params(dtype), event(dtype), jax.random.PRNGKey(7)
    ref = sim.sampled_deposits(MU2, p, ev, key)
    assert "photon_overflow" not in ref.diag
    got = sim.sampled_deposits(capped(96), p, ev, key)                    # below the 128 and 256 slots of the calls
    assert int(got.diag["photon_overflow"]) == 0 and float(got.diag["e_photon_dropped"]) == 0.0
    for f in FIELDS:
        a, b = np.asarray(getattr(got, f)), np.asarray(getattr(ref, f))
        np.testing.assert_allclose(a, b, rtol=rtol, atol=1e-3 * rtol * np.abs(b).max())
    assert float(ref.edep.sum()) > 100.0
    every = sim.sampled_deposits(capped(10 ** 6), p, ev, key)             # above every call: no compaction
    assert int(every.diag["photon_overflow"]) == 0
    for f in FIELDS:
        np.testing.assert_array_equal(np.asarray(getattr(every, f)), np.asarray(getattr(ref, f)))
    seg = deposits.sampled_from_particles(MU2, p, sim.tables(dtype), ev, key)
    n = int(jnp.sum(seg.mask & (seg.edep != 0)))
    rows = ds.Detector(GEOM, replace(MU2.settings, segment_capacity=n + 64))
    both = sim.sampled_deposits(capped(96, segment_capacity=n + 64), p, ev, key)
    alone = sim.sampled_deposits(rows, p, ev, key)
    assert int(both.diag["capacity_overflow"]) == 0 and int(both.diag["photon_overflow"]) == 0
    for f in FIELDS:
        a, b = np.asarray(getattr(both, f)), np.asarray(getattr(alone, f))
        np.testing.assert_allclose(a, b, rtol=rtol, atol=1e-3 * rtol * np.abs(b).max())


def test_overflow_reaches_the_batch_diagnostics():
    p, ev = params(jnp.float64), event(jnp.float64)
    evs = ds.Particles(*(jnp.stack([x, x]) for x in ev))
    r = jax.jit(lambda q, e, k: sim.sampled_deposits_batch(capped(1), q, e, k))(p, evs, jax.random.PRNGKey(5))
    over, lost = np.asarray(r.diag["photon_overflow"]), np.asarray(r.diag["e_photon_dropped"])
    assert over.shape == (2,) and (over > 0).all() and (lost > 0).all()


def test_capacity_keeps_the_gradients():
    p, ev, key = params(jnp.float64), event(jnp.float64), jax.random.PRNGKey(7)
    p["stoch_gamma_frac"] = jnp.asarray(0.02, jnp.float64)   # a budget below the slots' energies: not saturated
    names = ("optics.yield_per_mev", "stoch_gamma_frac", "track_xi_scale")

    def f(theta, det):
        q = dict(p)
        q.update({n: theta[i] for i, n in enumerate(names)})
        return jnp.sum(sim.sampled_deposits(det, q, ev, key).pe)

    theta = jnp.stack([p[n] for n in names])
    g0 = jax.jit(jax.grad(lambda t: f(t, MU2)))(theta)
    g1 = jax.jit(jax.grad(lambda t: f(t, capped(96))))(theta)
    assert np.all(np.asarray(g0) != 0.0)
    np.testing.assert_allclose(np.asarray(g1), np.asarray(g0), rtol=1e-9)


@pytest.mark.parametrize("bad", [-1, True, 2.5])
def test_bad_capacity_is_refused(bad):
    with pytest.raises(ValueError, match="photon_capacity"):
        deposits._photon_capacity(capped(bad).settings)
    if bad is True:              # equal to capped(1) as a static jit argument, so a cached trace would not re-check
        return
    p, ev = params(jnp.float64), event(jnp.float64)
    with pytest.raises(ValueError, match="photon_capacity"):
        sim.sampled_deposits(capped(bad), p, ev, jax.random.PRNGKey(7))


def test_capacity_without_diagnostics_is_refused():
    p, ev = params(jnp.float64), event(jnp.float64)
    with pytest.raises(ValueError, match="photon_capacity needs a diagnostics dict"):
        deposits.sampled_blocks(capped(96), p, sim.tables(jnp.float64), ev, jax.random.PRNGKey(7))
    ph = ds.make([11], [[0.0, 0.0, 40.0]], [[0.0, 0.0, 30.0]], dtype=jnp.float64)
    z = deposits._step_draws(jax.random.PRNGKey(1), 4, 1, jnp.float64)
    with pytest.raises(ValueError, match="pre-drawn normals"):
        deposits._step(MU2, p, sim.tables(jnp.float64), ph, jax.random.PRNGKey(1), n=4, brem=True, draws=z)
