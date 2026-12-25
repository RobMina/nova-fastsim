"""The chain under JAX's ``rbg`` random-number generator (keys of four words, not two): the sampled deposits, the
per-event keys and full chain the throughput harness runs and the gradients work in both float types. The streams
differ from the default generator's, so the events are other draws of the same model, not the same events (and under
``vmap`` JAX draws a batch's bits from its first key, so an event's draws depend on its batch)."""

import importlib.util
import json
from pathlib import Path

from dataclasses import replace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

ds = pytest.importorskip("novafastsim_detsim")
from novafastsim_detsim import sim  # noqa: E402

GEOM = ds.Geometry(n_planes=64, n_cells=48)
MU2 = ds.Detector(GEOM, replace(ds.Settings(), track_stoch=True, subcritical_tracks=True, shower_containment=0.01,
                                shower_r_cap=3.5, n_delta=8, n_brem=3, secondary_steps=24, secondary_step=2.0,
                                n_stoch=64, n_shower_photons=64, stoch_as_shower=True, quench_own_dedx=True,
                                photon_capacity=96, segment_capacity=4096))
BASE = ds.default_params(GEOM)
ME, MMU = 0.51099895, 105.6583755
FIELDS = ("edep", "evis", "pe", "time", "adc", "p_hit")
DTYPES = [jnp.float64, jnp.float32]


def _use(impl):
    jax.clear_caches()           # the generator is not part of JAX's jit cache key: no trace may outlive a switch
    jax.config.update("jax_default_prng_impl", impl)


@pytest.fixture
def rbg():
    before = jax.config.jax_default_prng_impl
    _use("rbg")
    yield
    _use(before)


def params(dtype):
    p = ds.to_device(BASE, dtype)
    p["stoch_gamma_frac"] = jnp.asarray(0.1, p["x0"].dtype)
    return p


def event(dtype):
    pe = np.sqrt((800.0 + ME) ** 2 - ME ** 2)
    pm = np.sqrt((600.0 + MMU) ** 2 - MMU ** 2)
    return ds.make([11, -13], [[3.0, -5.0, 40.0], [-10.0, 8.0, 25.0]], [[0.1 * pe, 0.05 * pe, pe], [0.3 * pm, 0.0, pm]],
                   dtype=dtype)


def deposits(dtype, seed=7):
    r = sim.sampled_deposits(MU2, params(dtype), event(dtype), jax.random.PRNGKey(seed))
    assert int(r.diag["photon_overflow"]) == 0 and int(r.diag["capacity_overflow"]) == 0
    return r


@pytest.mark.parametrize("dtype", DTYPES)
def test_rbg_runs_the_sampled_chain(dtype):
    before = jax.config.jax_default_prng_impl
    try:
        _use("threefry2x32")
        ref = deposits(dtype)
        _use("rbg")
        assert jax.random.PRNGKey(7).shape == (4,)
        got, again = deposits(dtype), deposits(dtype)
    finally:
        _use(before)
    for f in FIELDS:
        a = np.asarray(getattr(got, f))
        assert np.isfinite(a).all()
        np.testing.assert_array_equal(a, np.asarray(getattr(again, f)))   # a key gives the same event
    e, e0 = float(got.edep.sum()), float(ref.edep.sum())
    assert e > 100.0 and 0.5 < e / e0 < 2.0                                 # the same model, drawn again
    assert not np.array_equal(np.asarray(got.edep), np.asarray(ref.edep))  # other streams


@pytest.mark.parametrize("dtype", DTYPES)
def test_rbg_batch_with_per_event_keys(rbg, dtype):
    p, ev = params(dtype), event(dtype)
    evs = ds.Particles(*(jnp.stack([x, x, x]) for x in ev))
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(7), i))(jnp.arange(3))   # the harness's keys
    assert keys.shape == (3, 4)
    r, h = jax.jit(jax.vmap(lambda e, k: sim.sampled(MU2, p, e, k)))(evs, keys)   # the full chain, hits included
    e = np.asarray(r.edep).reshape(3, -1).sum(axis=1)
    assert np.isfinite(e).all() and (e > 100.0).all()
    assert len(set(e.tolist())) == 3                     # each event its own row of draws (not of its own key)
    assert int(np.asarray(r.diag["photon_overflow"]).sum()) == 0
    assert np.isfinite(np.asarray(h.pe)).all() and np.asarray(h.hit).any()


@pytest.mark.parametrize("dtype", DTYPES)
def test_rbg_gradients(rbg, dtype):
    p, ev = params(dtype), event(dtype)
    p["stoch_gamma_frac"] = jnp.asarray(0.02, p["x0"].dtype)
    keys = [jax.random.PRNGKey(s) for s in (7, 8, 9)]         # a draw without a stochastic photon has no such slope
    names = ("optics.yield_per_mev", "stoch_gamma_frac", "track_xi_scale")

    def f(theta):
        q = dict(p)
        q.update({n: theta[i] for i, n in enumerate(names)})
        return sum(jnp.sum(sim.sampled_deposits(MU2, q, ev, k).pe) for k in keys)

    g = np.asarray(jax.jit(jax.grad(f))(jnp.stack([p[n] for n in names])))
    assert np.isfinite(g).all() and np.all(g != 0.0)


def test_readout_key():
    """The read-out's photoelectron counts need a threefry2x32 key: the key itself by default, else one made from it."""
    before = jax.config.jax_default_prng_impl
    try:
        _use("threefry2x32")
        k, t = jax.random.PRNGKey(3), jax.random.key(3)
        assert sim.readout_key(k) is k and sim.readout_key(t) is t           # the default: unchanged
        _use("rbg")
        k = jax.random.PRNGKey(3)
        r = sim.readout_key(k)
        assert "threefry2x32" in str(jax.random.key_impl(r))
        np.testing.assert_array_equal(np.asarray(jax.random.key_data(r)), np.asarray(k)[:2])
        typed = sim.readout_key(jax.random.key(3, impl="rbg"))
        assert "threefry2x32" in str(jax.random.key_impl(typed))
        n = jax.random.poisson(jax.random.split(r)[0], jnp.full(4, 5.0))
        assert np.isfinite(np.asarray(n)).all()
    finally:
        _use(before)


def test_compare_refuses_other_generators(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "detsim_throughput", Path(__file__).resolve().parents[1] / "benchmarks" / "perf" / "detsim_throughput.py")
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    files = []
    for gen in ("threefry2x32", "rbg"):
        f = tmp_path / f"{gen}.npz"
        np.savez(f, **{f"float64/{k}": np.ones(4) for k in harness.SUMMARY_KEYS}, meta=json.dumps({"prng": gen}))
        files.append(str(f))
    with pytest.raises(SystemExit, match="different random-number generators"):
        harness.main(["compare", *files])
    assert harness.main(["compare", files[1], files[1]]) in (0, None)
    for b in (16, 32):                                   # rbg: another check-out batch is another draw
        f = tmp_path / f"rbg_b{b}.npz"
        np.savez(f, **{f"float64/{k}": np.ones(4) for k in harness.SUMMARY_KEYS},
                 meta=json.dumps({"prng": "rbg", "check_batch": b, "device_kind": "cpu"}))
        files.append(str(f))
    with pytest.raises(SystemExit, match="check_batch"):
        harness.main(["compare", files[2], files[3]])
