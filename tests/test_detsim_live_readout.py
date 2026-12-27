"""``Settings.readout_capacity``: the sampled read-out draws the photoelectron counts of the lit channels only
(``nova_apd.sample_live``) and must give the hits of the dense draw bit for bit."""

from dataclasses import replace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

ds = pytest.importorskip("novafastsim_detsim")
from novafastsim_detsim import sim  # noqa: E402
from scintfibrefastsim import draws_jax  # noqa: E402

GEOM = ds.Geometry(n_planes=48, n_cells=40)
BASE = ds.default_params(GEOM)
ME, MMU = 0.51099895, 105.6583755
SUPPORTED = draws_jax.live_poisson_supported()
needs_live = pytest.mark.skipif(not SUPPORTED, reason="this JAX cannot reproduce jax.random.poisson on a subset")

STOCH = replace(ds.Settings(), track_stoch=True, subcritical_tracks=True, n_delta=8, n_brem=3, secondary_steps=24,
                secondary_step=2.0)
MEAN = ds.Settings()                                                      # expected deposits, sampled read-out


def _version(v):
    return tuple(int("".join(c for c in x if c.isdigit()) or 0) for x in v.split(".")[:3])


def params(dtype):
    return ds.to_device(BASE, dtype)


def event(dtype):
    pe = np.sqrt((300.0 + ME) ** 2 - ME ** 2)
    pm = np.sqrt((500.0 + MMU) ** 2 - MMU ** 2)
    return ds.make([11, -13], [[3.0, -5.0, 40.0], [-10.0, 8.0, 25.0]], [[0.1 * pe, 0.05 * pe, pe], [0.3 * pm, 0.0, pm]],
                   dtype=dtype)


def run(settings, dtype, key=jax.random.PRNGKey(11)):
    det = ds.Detector(GEOM, settings)
    return jax.jit(lambda q, ev, k: sim.sampled(det, q, ev, k))(params(dtype), event(dtype), key)


def test_live_readout_is_supported_on_a_recent_jax():
    if _version(jax.__version__) >= (0, 12, 1):
        assert SUPPORTED


@needs_live
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("base,group", [(STOCH, 0), (STOCH, 8), (MEAN, 0)])
def test_live_readout_gives_the_dense_hits(dtype, base, group):
    ref_r, ref_h = run(replace(base, apd_group=group), dtype)
    assert "readout_overflow" not in ref_r.diag
    n = int(jnp.sum(ref_r.pe != 0))
    assert n > 0
    for cap in (n, n + 37):
        r, h = run(replace(base, apd_group=group, readout_capacity=cap), dtype)
        assert int(r.diag["readout_overflow"]) == 0
        for f in ("pe", "adc", "time", "hit"):
            a, b = np.asarray(getattr(h, f)), np.asarray(getattr(ref_h, f))
            assert a.dtype == b.dtype
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(np.asarray(r.pe), np.asarray(ref_r.pe))


@needs_live
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_live_readout_batch_gives_the_dense_hits(dtype):
    det0 = ds.Detector(GEOM, STOCH)
    ev = jax.tree_util.tree_map(lambda x: jnp.stack([x, x, x]), event(dtype))
    key = jax.random.PRNGKey(5)
    ref_r, ref_h = jax.jit(lambda q, e: sim.sampled_batch(det0, q, e, key))(params(dtype), ev)
    cap = int(jnp.max(jnp.sum(ref_r.pe != 0, axis=(1, 2)))) + 5
    det = ds.Detector(GEOM, replace(STOCH, readout_capacity=cap))
    r, h = jax.jit(lambda q, e: sim.sampled_batch(det, q, e, key))(params(dtype), ev)
    np.testing.assert_array_equal(np.asarray(r.diag["readout_overflow"]), 0)
    for f in ("pe", "adc", "time", "hit"):
        np.testing.assert_array_equal(np.asarray(getattr(h, f)), np.asarray(getattr(ref_h, f)))


@needs_live
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_live_readout_counts_the_lit_channels_beyond_the_capacity(dtype):
    ref_r, ref_h = run(STOCH, dtype)
    n = int(jnp.sum(ref_r.pe != 0))
    r, h = run(replace(STOCH, readout_capacity=n // 2), dtype)
    assert int(r.diag["readout_overflow"]) == n - n // 2 > 0
    lost = np.asarray(ref_r.pe != 0) & (np.asarray(h.pe) != np.asarray(ref_h.pe))
    assert lost.any()                                                     # the channels beyond it get no photoelectrons


@pytest.mark.parametrize("cap", [-1, True, 2.0, "64"])
def test_bad_readout_capacity_is_refused(cap):
    with pytest.raises(ValueError, match="readout_capacity"):
        run(replace(MEAN, readout_capacity=cap), jnp.float64)
