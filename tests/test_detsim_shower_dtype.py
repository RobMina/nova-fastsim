"""Mixed precision (``Settings.shower_dtype = "float32"``): in a float64 run the sampled showers are those of a float32
run (computed in float32 from the inputs cast to it) and come back in float64; everything else in the run, the
capacity accounting included, stays float64 and unchanged. No effect in a float32 run."""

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
MIX = ds.Detector(GEOM, replace(MU2.settings, shower_dtype="float32"))
BASE = ds.default_params(GEOM)
ME, MMU = 0.51099895, 105.6583755
FIELDS = ("edep", "evis", "pe", "time", "adc", "p_hit")
F32, F64 = jnp.float32, jnp.float64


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


def new_diag(dtype):
    return {"shower_overflow": jnp.zeros((), jnp.int32), "e_shower_dropped": jnp.zeros((), dtype),
            "photon_overflow": jnp.zeros((), jnp.int32), "e_photon_dropped": jnp.zeros((), dtype)}


def assert_float32_showers(got, ref32):
    """``got`` (from the float64 run) holds the float32 run's shower parts ``ref32``, in float64."""
    assert len(got) == len(ref32) > 0
    for (g, Lg), (r, Lr) in zip(got, ref32):
        assert Lg == Lr
        for a, b in zip(g, r):
            a, b = np.asarray(a), np.asarray(b)
            if b.dtype.kind == "f":
                assert b.dtype == np.float32 and a.dtype == np.float64
                np.testing.assert_array_equal(a, b.astype(np.float64))
            else:
                np.testing.assert_array_equal(a, b)


def test_float32_showers_in_a_float64_run():
    p, pa, key, tabs = params(F64), mixed(F64), jax.random.PRNGKey(9), sim.tables(F64)
    ref32 = deposits._sampled_shower_parts(MU2, deposits._cast(p, F32), deposits._cast(pa, F32), key, sim.tables(F32))
    got = deposits._sampled_shower_parts(MIX, p, pa, key, tabs)
    assert_float32_showers(got, ref32)
    assert float(sum(np.asarray(s.edep).sum() for s, _ in got)) > 100.0
    ref64 = deposits._sampled_shower_parts(MU2, p, pa, key, tabs)
    assert not np.array_equal(np.asarray(got[1][0].edep), np.asarray(ref64[1][0].edep))   # float32 draws


def test_capacities_keep_their_float64_accounting():
    p, pa, key, tabs = params(F64), mixed(F64), jax.random.PRNGKey(9), sim.tables(F64)
    mix1 = ds.Detector(GEOM, replace(MIX.settings, primary_shower_capacity=1, photon_capacity=8))
    ref1 = ds.Detector(GEOM, replace(MU2.settings, primary_shower_capacity=1, photon_capacity=8))
    diag, d32 = new_diag(F64), new_diag(F32)
    got = deposits._sampled_shower_parts(mix1, p, pa, key, tabs, diag)
    ref32 = deposits._sampled_shower_parts(ref1, deposits._cast(p, F32), deposits._cast(pa, F32), key,
                                           sim.tables(F32), d32)
    assert_float32_showers(got, ref32)
    assert all(diag[k].dtype == jnp.float64 for k in ("e_shower_dropped", "e_photon_dropped"))
    assert int(diag["shower_overflow"]) == 1 and int(diag["photon_overflow"]) == int(d32["photon_overflow"])
    np.testing.assert_allclose(float(diag["e_shower_dropped"]), float(np.hypot(30.0, 300.0)), rtol=1e-12)   # float64
    np.testing.assert_allclose(float(diag["e_photon_dropped"]), float(d32["e_photon_dropped"]), rtol=1e-6)


def test_only_the_showers_change(monkeypatch):
    shower_ids = []
    inner = deposits._sampled_shower_parts

    def tagged(*a, **kw):
        out = inner(*a, **kw)
        shower_ids.extend(id(s) for s, _ in out)
        return out

    monkeypatch.setattr(deposits, "_sampled_shower_parts", tagged)
    p, ev, key, tabs = params(F64), event(F64), jax.random.PRNGKey(7), sim.tables(F64)
    diag = new_diag(F64)
    ref = deposits._sampled_parts(MU2, p, tabs, ev, key)
    is_shower = [id(s) in shower_ids for s, _ in ref]
    shower_ids.clear()
    got = deposits._sampled_parts(MIX, p, tabs, ev, key, diag)
    assert [id(s) in shower_ids for s, _ in got] == is_shower and any(is_shower) and not all(is_shower)
    for (g, Lg), (r, Lr), sh in zip(got, ref, is_shower):
        assert Lg == Lr
        for a, b in zip(g, r):
            assert a.dtype == b.dtype                                       # float64 throughout
            if not sh:
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))   # tracks, secondaries: unchanged


def test_the_chain_stays_float64():
    p, ev, key = params(F64), event(F64), jax.random.PRNGKey(7)
    ref = sim.sampled(MU2, p, ev, key)[0]                                  # the same keys: only the showers differ
    r, h = jax.jit(lambda q, e, k: sim.sampled(MIX, q, e, k))(p, ev, key)
    for f in FIELDS:
        a = np.asarray(getattr(r, f))
        assert a.dtype == np.asarray(getattr(ref, f)).dtype and np.isfinite(a).all()
    assert np.asarray(h.pe).dtype == np.float64 and np.asarray(h.hit).any()
    e, e0 = float(r.edep.sum()), float(ref.edep.sum())
    assert 0.7 < e / e0 < 1.4                                             # the same model, other shower draws


def test_no_effect_in_a_float32_run():
    p, ev, key = params(F32), event(F32), jax.random.PRNGKey(7)
    ref = sim.sampled_deposits(MU2, p, ev, key)
    got = sim.sampled_deposits(MIX, p, ev, key)
    for f in FIELDS:
        np.testing.assert_array_equal(np.asarray(getattr(got, f)), np.asarray(getattr(ref, f)))


def test_gradients_are_float64():
    p, ev, key = params(F64), event(F64), jax.random.PRNGKey(7)
    p["stoch_gamma_frac"] = jnp.asarray(0.02, F64)
    names = ("optics.yield_per_mev", "stoch_gamma_frac", "stoch_frac", "track_xi_scale")

    def f(theta, det):
        q = dict(p)
        q.update({n: theta[i] for i, n in enumerate(names)})
        return jnp.sum(sim.sampled_deposits(det, q, ev, key).pe)

    theta = jnp.stack([p[n] for n in names])
    g = jax.jit(jax.grad(lambda t: f(t, MIX)))(theta)
    g0 = jax.jit(jax.grad(lambda t: f(t, MU2)))(theta)
    assert g.dtype == jnp.float64 and np.isfinite(np.asarray(g)).all() and np.all(np.asarray(g) != 0.0)
    np.testing.assert_allclose(float(g[0]), float(g0[0]), rtol=0.3)       # the light yield scales every deposit


def test_showering_is_decided_in_float64():
    """An electron just below the critical energy in float64 (a track there) is not given a float32 shower, though
    in float32 it is at the critical energy."""
    p, pa, key, tabs = params(F64), mixed(F64), jax.random.PRNGKey(9), sim.tables(F64)
    _, pmag = deposits._unit(pa.momentum)
    T = np.asarray(jnp.sqrt(pmag * pmag + ME * ME) - ME)[1]
    p["ec"] = jnp.asarray(np.nextafter(T, np.inf), F64)
    p32, pa32 = deposits._cast(p, F32), deposits._cast(pa, F32)
    assert not bool(deposits._shower_use(MU2, p, pa)[1]) and bool(deposits._shower_use(MU2, p32, pa32)[1])
    shower = [float(np.asarray(s.edep).reshape(5, -1)[1].sum())
              for s, _ in deposits._sampled_shower_parts(MU2, p32, pa32, key, sim.tables(F32))]
    assert sum(shower) > 100.0                                              # the float32 run showers it
    for s, _ in deposits._sampled_shower_parts(MIX, p, pa, key, tabs):
        e = np.asarray(s.edep).reshape(5, -1)
        assert not e[1].any()                                               # the float64 run does not
    assert sum(float(np.asarray(s.edep).reshape(5, -1)[3].sum())
               for s, _ in deposits._sampled_shower_parts(MIX, p, pa, key, tabs)) > 10.0   # the photon still does


@pytest.mark.parametrize("bad", ["float16", "float64", "f32"])
def test_bad_shower_dtype_is_refused(bad):
    det = ds.Detector(GEOM, replace(MU2.settings, shower_dtype=bad))
    with pytest.raises(ValueError, match="shower_dtype"):
        sim.sampled_deposits(det, params(F64), event(F64), jax.random.PRNGKey(7))
    none = ds.Detector(GEOM, replace(det.settings, primary_shower_capacity=0, secondary_shower_capacity=0))
    with pytest.raises(ValueError, match="shower_dtype"):                    # also when no shower is computed
        sim.sampled_deposits(none, params(F64), event(F64), jax.random.PRNGKey(7))
