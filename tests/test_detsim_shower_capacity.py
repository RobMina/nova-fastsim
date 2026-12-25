"""The opt-in shower capacities (``Settings.primary_shower_capacity``, ``secondary_shower_capacity``): a shower call
gives a sampled shower only to its first showering particles, with the random numbers they get without the capacity,
so the kept showers give the segments, the response and the gradients they give without it; showering particles beyond
it are reported, never hidden."""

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


def event(dtype):
    """An 800 MeV electron (showers) and a 600 MeV muon (does not)."""
    pe, pm = mom(800.0, ME), mom(600.0, MMU)
    return ds.make([11, -13], [[3.0, -5.0, 40.0], [-10.0, 8.0, 25.0]], [[0.1 * pe, 0.05 * pe, pe], [0.3 * pm, 0.0, pm]],
                   dtype=dtype)


def mixed(dtype):
    """Five particles, of which the second (800 MeV electron) and the fourth (300 MeV photon) shower."""
    pm, pe, ps = mom(600.0, MMU), mom(800.0, ME), mom(2.0, ME)
    return ds.make([13, 11, -13, 22, 11],
                   [[0.0, 0.0, 30.0], [3.0, -5.0, 40.0], [-10.0, 8.0, 25.0], [5.0, 5.0, 60.0], [1.0, 2.0, 50.0]],
                   [[0.0, 0.1 * pm, pm], [0.1 * pe, 0.05 * pe, pe], [0.3 * pm, 0.0, pm], [0.0, 30.0, 300.0],
                    [0.0, 0.0, ps]], dtype=dtype)


def kinetic(p, i, m):
    """The kinetic energy of particle ``i`` of ``p`` with mass ``m`` (MeV)."""
    q = float(np.linalg.norm(np.asarray(p.momentum)[i]))
    return float(np.sqrt(q * q + m * m) - m)


def capped(primary=-1, secondary=-1, **kw):
    return ds.Detector(GEOM, replace(MU2.settings, primary_shower_capacity=primary,
                                     secondary_shower_capacity=secondary, **kw))


def new_diag(dtype):
    return {"shower_overflow": jnp.zeros((), jnp.int32), "e_shower_dropped": jnp.zeros((), dtype),
            "photon_overflow": jnp.zeros((), jnp.int32), "e_photon_dropped": jnp.zeros((), dtype)}


def per_particle(seg, n):
    """The fields of ``seg`` with the particle (shower) as the leading axis."""
    return [np.asarray(x).reshape((n, -1, 3) if i < 2 else (n, -1)) for i, x in enumerate(seg)]


@pytest.mark.parametrize("which", ["primary", "secondary"])
@pytest.mark.parametrize("dtype,rtol", [(jnp.float64, 1e-12), (jnp.float32, 1e-5)])
def test_kept_showers_give_the_same_segments(which, dtype, rtol):
    p, pa, key, tabs = params(dtype), mixed(dtype), jax.random.PRNGKey(9), sim.tables(dtype)
    live = np.flatnonzero(np.asarray(deposits._shower_use(MU2, p, pa)))
    assert live.tolist() == [1, 3]
    N = pa.pdg.shape[0]
    ref = deposits._sampled_shower_parts(MU2, p, pa, key, tabs, None, which)
    kw = {which: 2}
    diag = new_diag(dtype)
    got = deposits._sampled_shower_parts(capped(**kw), p, pa, key, tabs, diag, which)
    assert int(diag["shower_overflow"]) == 0 and float(diag["e_shower_dropped"]) == 0.0
    assert len(got) == len(ref) == 3
    for (g, Lg), (r, Lr) in zip(got, ref):
        assert Lg == Lr
        gp, rp = per_particle(g, 2), per_particle(r, N)
        for a, b in zip(gp, rp):
            if a.dtype.kind in "biu":
                np.testing.assert_array_equal(a, b[live])
            else:
                np.testing.assert_allclose(a, b[live], rtol=rtol, atol=rtol * max(float(np.abs(b).max()), 1.0))
        dead = np.setdiff1d(np.arange(N), live)                           # the dead showers carry nothing without it
        assert not rp[2][dead].any() and not rp[6][dead].any()
        assert rp[2][live].sum() > 0.0


def test_showers_beyond_the_capacity_are_reported():
    p, pa, key, tabs = params(jnp.float64), mixed(jnp.float64), jax.random.PRNGKey(9), sim.tables(jnp.float64)
    ref = deposits._sampled_shower_parts(MU2, p, pa, key, tabs)
    diag = new_diag(jnp.float64)
    got = deposits._sampled_shower_parts(capped(1), p, pa, key, tabs, diag)
    k_gamma = float(np.hypot(30.0, 300.0))
    assert int(diag["shower_overflow"]) == 1
    np.testing.assert_allclose(float(diag["e_shower_dropped"]), k_gamma, rtol=1e-12)   # the photon, the second shower
    for (g, _), (r, _) in zip(got, ref):                                  # the first shower is kept
        for a, b in zip(per_particle(g, 1), per_particle(r, 5)):
            if a.dtype.kind in "biu":
                np.testing.assert_array_equal(a, b[[1]])
            else:
                np.testing.assert_allclose(a, b[[1]], rtol=1e-12, atol=1e-12 * max(float(np.abs(b).max()), 1.0))
    diag = new_diag(jnp.float64)
    assert deposits._sampled_shower_parts(capped(0), p, pa, key, tabs, diag) == []
    assert int(diag["shower_overflow"]) == 2
    np.testing.assert_allclose(float(diag["e_shower_dropped"]), kinetic(pa, 1, ME) + k_gamma, rtol=1e-12)


@pytest.mark.parametrize("dtype,rtol", [(jnp.float64, 1e-9), (jnp.float32, 2e-3)])   # two jits: fusion round-off
def test_capacity_keeps_the_response(dtype, rtol):
    p, ev, key = params(dtype), event(dtype), jax.random.PRNGKey(7)
    ref = sim.sampled_deposits(MU2, p, ev, key)
    assert "shower_overflow" not in ref.diag
    assert float(ref.edep.sum()) > 100.0

    def same(got, base, exact=False):
        for f in FIELDS:
            a, b = np.asarray(getattr(got, f)), np.asarray(getattr(base, f))
            if exact:
                np.testing.assert_array_equal(a, b)
            else:
                np.testing.assert_allclose(a, b, rtol=rtol, atol=1e-3 * rtol * np.abs(b).max())

    got = sim.sampled_deposits(capped(1), p, ev, key)                     # the electron's shower; the muon has none
    assert int(got.diag["shower_overflow"]) == 0 and float(got.diag["e_shower_dropped"]) == 0.0
    same(got, ref)
    every = sim.sampled_deposits(capped(2, 10 ** 6), p, ev, key)         # not below any call: no compaction
    assert int(every.diag["shower_overflow"]) == 0
    same(every, ref, exact=True)
    sec = sim.sampled_deposits(capped(-1, 0), p, ev, key)                # no secondary here reaches E_c
    assert int(sec.diag["shower_overflow"]) == 0
    same(sec, ref)
    seg = deposits.sampled_from_particles(MU2, p, sim.tables(dtype), ev, key)
    n = int(jnp.sum(seg.mask & (seg.edep != 0)))
    # photon capacity 4, below the 64 slots of the one kept shower: the same live photons as with it alone
    alone = sim.sampled_deposits(capped(-1, photon_capacity=4, segment_capacity=n + 64), p, ev, key)
    both = sim.sampled_deposits(capped(1, photon_capacity=4, segment_capacity=n + 64), p, ev, key)
    assert int(both.diag["capacity_overflow"]) == 0 and int(both.diag["shower_overflow"]) == 0
    assert int(alone.diag["photon_overflow"]) > 0
    assert int(both.diag["photon_overflow"]) == int(alone.diag["photon_overflow"])
    np.testing.assert_allclose(float(both.diag["e_photon_dropped"]), float(alone.diag["e_photon_dropped"]), rtol=rtol)
    same(both, alone)


@pytest.mark.parametrize("dtype,rtol", [(jnp.float64, 1e-12), (jnp.float32, 1e-5)])
def test_kept_showers_and_photon_capacity(dtype, rtol):
    """Both capacities in one call: the showers in rows 1 and 3 of five, and photon capacity below their slots."""
    p, pa, key, tabs = params(dtype), mixed(dtype), jax.random.PRNGKey(9), sim.tables(dtype)
    d0, d1 = new_diag(dtype), new_diag(dtype)
    ref = deposits._sampled_shower_parts(capped(-1, photon_capacity=8), p, pa, key, tabs, d0)
    got = deposits._sampled_shower_parts(capped(2, photon_capacity=8), p, pa, key, tabs, d1)
    assert int(d0["photon_overflow"]) > 0 and int(d1["photon_overflow"]) == int(d0["photon_overflow"])
    assert int(d1["shower_overflow"]) == 0
    a, b = got[2][0], ref[2][0]                                           # the 8 kept photons' segments
    assert a.edep.shape == b.edep.shape and float(jnp.sum(jnp.where(b.mask, b.edep, 0.0))) > 0.0
    for x, y in zip(a, b):
        x, y = np.asarray(x), np.asarray(y)
        if x.dtype.kind in "biu":
            np.testing.assert_array_equal(x, y)
        else:
            np.testing.assert_allclose(x, y, rtol=rtol, atol=rtol * max(float(np.abs(y).max()), 1.0))


def low_ec(dtype):
    """Parameters with E_c at 5 MeV, so that delta rays and Michel electrons shower."""
    p = params(dtype)
    p["ec"] = jnp.asarray(5.0, p["x0"].dtype)
    return p


def test_secondary_capacity_acts_on_the_secondaries_calls():
    """With E_c lowered, secondaries shower: the secondary capacity drops them and the primary one does not; at the
    number of showering secondaries nothing is dropped and the response is unchanged. Both draw paths: with delta rays
    (the secondaries' call) and without them (the Michel call of a stopping muon)."""
    p, key = low_ec(jnp.float64), jax.random.PRNGKey(7)
    pm = mom(600.0, MMU)
    mu = ds.make([-13], [[-10.0, 8.0, 25.0]], [[0.3 * pm, 0.0, pm]], dtype=jnp.float64)
    stop = ds.make([-13], [[0.0, 0.0, 25.0]], [[0.0, 0.0, mom(120.0, MMU)]], dtype=jnp.float64)
    no_delta = dict(n_delta=0, n_brem=0)
    for ev, kw in ((mu, {}), (stop, no_delta)):
        ref = sim.sampled_deposits(ds.Detector(GEOM, replace(MU2.settings, **kw)), p, ev, key)
        sec = sim.sampled_deposits(capped(-1, 0, **kw), p, ev, key)
        n_sec = int(sec.diag["shower_overflow"])
        assert n_sec > 0 and float(sec.diag["e_shower_dropped"]) > 0.0
        prim = sim.sampled_deposits(capped(0, -1, **kw), p, ev, key)      # the muon does not shower
        assert int(prim.diag["shower_overflow"]) == 0
        kept = sim.sampled_deposits(capped(-1, n_sec, **kw), p, ev, key)
        assert int(kept.diag["shower_overflow"]) == 0
        for f in FIELDS:
            np.testing.assert_allclose(np.asarray(getattr(kept, f)), np.asarray(getattr(ref, f)), rtol=1e-9,
                                       atol=1e-12 * np.abs(np.asarray(getattr(ref, f))).max())


def test_a_muon_needs_no_primary_shower():
    p, key = params(jnp.float64), jax.random.PRNGKey(7)
    pm = mom(600.0, MMU)
    mu = ds.make([-13], [[-10.0, 8.0, 25.0]], [[0.3 * pm, 0.0, pm]], dtype=jnp.float64)
    ref = sim.sampled_deposits(MU2, p, mu, key)
    got = sim.sampled_deposits(capped(0), p, mu, key)
    assert int(got.diag["shower_overflow"]) == 0 and float(got.diag["e_shower_dropped"]) == 0.0
    assert float(ref.edep.sum()) > 10.0
    for f in FIELDS:
        np.testing.assert_allclose(np.asarray(getattr(got, f)), np.asarray(getattr(ref, f)), rtol=1e-9,
                                   atol=1e-12 * np.abs(np.asarray(getattr(ref, f))).max())


def test_overflow_reaches_the_batch_diagnostics():
    p, ev = params(jnp.float64), event(jnp.float64)
    evs = ds.Particles(*(jnp.stack([x, x]) for x in ev))
    r = jax.jit(lambda q, e, k: sim.sampled_deposits_batch(capped(0), q, e, k))(p, evs, jax.random.PRNGKey(5))
    over, lost = np.asarray(r.diag["shower_overflow"]), np.asarray(r.diag["e_shower_dropped"])
    assert over.shape == (2,) and (over == 1).all()
    np.testing.assert_allclose(lost, kinetic(ev, 0, ME), rtol=1e-12)


def test_capacity_keeps_the_gradients():
    p, ev, key = params(jnp.float64), event(jnp.float64), jax.random.PRNGKey(7)
    p["stoch_gamma_frac"] = jnp.asarray(0.02, jnp.float64)   # a budget below the slots' energies: not saturated
    names = ("optics.yield_per_mev", "stoch_gamma_frac", "stoch_frac", "track_xi_scale")

    def f(theta, det):
        q = dict(p)
        q.update({n: theta[i] for i, n in enumerate(names)})
        return jnp.sum(sim.sampled_deposits(det, q, ev, key).pe)

    theta = jnp.stack([p[n] for n in names])
    g0 = jax.jit(jax.grad(lambda t: f(t, MU2)))(theta)
    g1 = jax.jit(jax.grad(lambda t: f(t, capped(1))))(theta)
    assert np.all(np.asarray(g0) != 0.0)
    np.testing.assert_allclose(np.asarray(g1), np.asarray(g0), rtol=1e-9)


@pytest.mark.parametrize("which", ["primary", "secondary"])
@pytest.mark.parametrize("bad", [-2, True, 2.5])
def test_bad_capacity_is_refused(which, bad):
    det = capped(**{which: bad})
    with pytest.raises(ValueError, match=f"{which}_shower_capacity"):
        deposits._shower_capacity(det.settings, which)
    if bad is True:              # equal to capped(1) as a static jit argument, so a cached trace would not re-check
        return
    p, ev = params(jnp.float64), event(jnp.float64)
    with pytest.raises(ValueError, match="shower_capacity"):
        sim.sampled_deposits(det, p, ev, jax.random.PRNGKey(7))


def test_capacity_without_diagnostics_is_refused():
    p, ev = params(jnp.float64), event(jnp.float64)
    with pytest.raises(ValueError, match="primary_shower_capacity needs a diagnostics dict"):
        deposits.sampled_blocks(capped(1), p, sim.tables(jnp.float64), ev, jax.random.PRNGKey(7))
