"""Sparse hits: the read-out channels compacted on the device, and the throughput harness's batches in flight."""

import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

pytest.importorskip("novafastsim_detsim")
from novafastsim_detsim import sim  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "perf"))
import detsim_throughput as T  # noqa: E402

P, C = 12, 9


def hits(rng, n_events=5, frac=0.1, dtype=np.float64):
    hit = rng.random((n_events, P, C)) < frac
    pe = rng.gamma(2.0, 20.0, (n_events, P, C)).astype(dtype)          # charge on every channel, read out or not
    adc = (pe * 3.0).astype(dtype)
    t = rng.uniform(0, 500, (n_events, P, C)).astype(dtype)
    return sim.Hits(jnp.asarray(pe), jnp.asarray(adc), jnp.asarray(t), jnp.asarray(hit))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sparse_hits_round_trip_keeps_exactly_the_read_out_channels(dtype):
    h = hits(np.random.default_rng(1), dtype=dtype)
    cap = int(np.asarray(h.hit).reshape(5, -1).sum(1).max()) + 3
    s = jax.jit(jax.vmap(lambda x: sim.sparse_hits(x, cap)))(h)
    assert s.index.shape == (5, cap) and s.pe.dtype == h.pe.dtype
    np.testing.assert_array_equal(np.asarray(s.n), np.asarray(h.hit).reshape(5, -1).sum(1))
    assert int(np.asarray(s.overflow).sum()) == 0
    d = sim.dense_hits(jax.tree_util.tree_map(np.asarray, s), (P, C))
    on = np.asarray(h.hit)
    np.testing.assert_array_equal(d.hit, on)
    for f in ("pe", "adc", "time"):
        np.testing.assert_array_equal(getattr(d, f), np.where(on, np.asarray(getattr(h, f)), 0))
    idx = np.asarray(s.index)
    for i in range(5):                                                   # channel order, padding -1 at the end
        k = idx[i][idx[i] >= 0]
        assert np.all(np.diff(k) > 0) and np.all(idx[i][len(k):] == -1)


def test_sparse_hits_count_what_does_not_fit():
    h = hits(np.random.default_rng(2), frac=0.5)
    n = np.asarray(h.hit).reshape(5, -1).sum(1)
    cap = int(n.min()) - 2
    s = jax.vmap(lambda x: sim.sparse_hits(x, cap))(h)
    np.testing.assert_array_equal(np.asarray(s.overflow), n - cap)
    assert np.all(np.asarray(s.index) >= 0)                              # every slot is a real channel
    with pytest.raises(ValueError, match="cap > 0"):
        sim.sparse_hits(jax.tree_util.tree_map(lambda x: x[0], h), 0)


def _toy_chain(hit_capacity):
    """A jitted stand-in for the harness chain: per-event hits from the particle arrays, summaries with a tally key."""
    def one(p, k):
        x = p["x"]
        h = sim.Hits(jnp.full((P, C), x), jnp.full((P, C), 2 * x), jnp.full((P, C), 3 * x),
                     (jnp.arange(P * C).reshape(P, C) % 7) == 0)
        s = {"capacity_overflow": jnp.asarray(1, jnp.int32), "pe_hit": jnp.where(h.hit, h.pe, 0).sum()}
        if hit_capacity:
            h = sim.sparse_hits(h, hit_capacity)
            s["hit_overflow"] = h.overflow
        return h, s
    return jax.jit(lambda parts, idx, seed: jax.vmap(one)(parts, jax.random.split(jax.random.PRNGKey(seed), idx.shape[0])),
                   static_argnums=2)


@pytest.mark.parametrize("fetch,cap", [("hits", 0), ("sparse", 64), ("sparse", 5), ("summary", 0)])
@pytest.mark.parametrize("in_flight", [1, 2, 3])
@pytest.mark.parametrize("on_device", [False, True])
def test_run_pass_fetches_every_batch_once_whatever_the_queue(fetch, cap, in_flight, on_device):
    n, b = 23, 4                                                         # the last batch is padded
    parts = {"x": np.arange(n, dtype=np.float64)}
    order = np.arange(n)[::-1].copy()
    dev = T.device_inputs(parts, "float64") if on_device else None
    tally = {}
    w, per = T.run_pass(_toy_chain(cap), parts, order, b, 7, "float64", fetch, record_batches=True, tally=tally,
                        in_flight=in_flight, parts_dev=dev)
    assert w > 0 and len(per) == len(T.batches(n, b)) and sum(r for _, r in per) == n
    assert tally["capacity_overflow"] == n                               # each real event counted once
    if cap:
        assert tally["hit_overflow"] == (n * max(int(np.ceil(P * C / 7)) - cap, 0))
    with pytest.raises(ValueError, match="in_flight"):
        T.run_pass(_toy_chain(0), parts, order, b, 7, "float64", fetch, in_flight=0)
