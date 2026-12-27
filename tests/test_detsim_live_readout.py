"""``Settings.readout_capacity``: the sampled read-out draws the photoelectron counts of the lit channels only
(``nova_apd.sample_live``) and must give the hits of the dense draw bit for bit."""

import subprocess
import sys
import textwrap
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


def params(dtype, crosstalk=0.0):
    p = ds.to_device(BASE, dtype)
    p["apd.crosstalk"] = jnp.asarray(crosstalk, p["x0"].dtype)
    return p


def lit(pe):
    """Flat indices of the lit channels as the live draw sees them (expected photoelectrons nonzero in float32)."""
    return np.flatnonzero(np.asarray(pe).astype(np.float32) != 0)


def event(dtype):
    pe = np.sqrt((300.0 + ME) ** 2 - ME ** 2)
    pm = np.sqrt((500.0 + MMU) ** 2 - MMU ** 2)
    return ds.make([11, -13], [[3.0, -5.0, 40.0], [-10.0, 8.0, 25.0]], [[0.1 * pe, 0.05 * pe, pe], [0.3 * pm, 0.0, pm]],
                   dtype=dtype)


def run(settings, dtype, key=jax.random.PRNGKey(11)):
    det = ds.Detector(GEOM, settings)
    p = params(dtype, 0.002 if settings.apd_group else 0.0)              # board crosstalk with groups
    return jax.jit(lambda q, ev, k: sim.sampled(det, q, ev, k))(p, event(dtype), key)


def test_live_readout_is_supported_on_a_recent_jax():
    if _version(jax.__version__) >= (0, 12, 1):
        assert SUPPORTED


@needs_live
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("base,group", [(STOCH, 0), (STOCH, 8), (MEAN, 0)])
def test_live_readout_gives_the_dense_hits(dtype, base, group):
    ref_r, ref_h = run(replace(base, apd_group=group), dtype)
    assert "readout_overflow" not in ref_r.diag
    n = len(lit(ref_r.pe))
    assert n > 0
    for cap in (n, n + 37, 10 ** 9):                                     # the last one is clamped to the channels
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
    cap = max(len(lit(x)) for x in np.asarray(ref_r.pe)) + 5
    det = ds.Detector(GEOM, replace(STOCH, readout_capacity=cap))
    r, h = jax.jit(lambda q, e: sim.sampled_batch(det, q, e, key))(params(dtype), ev)
    np.testing.assert_array_equal(np.asarray(r.diag["readout_overflow"]), 0)
    for f in ("pe", "adc", "time", "hit"):
        np.testing.assert_array_equal(np.asarray(getattr(h, f)), np.asarray(getattr(ref_h, f)))


@needs_live
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_live_readout_counts_the_lit_channels_beyond_the_capacity(dtype):
    ref_r, ref_h = run(STOCH, dtype)
    on = lit(ref_r.pe)
    cap = len(on) // 2
    r, h = run(replace(STOCH, readout_capacity=cap), dtype)
    assert int(r.diag["readout_overflow"]) == len(on) - cap > 0
    kept = np.ones(ref_r.pe.size, bool)
    kept[on[cap:]] = False                                                # no crosstalk: the other channels are exact
    for f in ("pe", "adc", "time", "hit"):
        a, b = np.asarray(getattr(h, f)).reshape(-1), np.asarray(getattr(ref_h, f)).reshape(-1)
        np.testing.assert_array_equal(a[kept], b[kept])
    assert np.all(np.asarray(h.pe).reshape(-1)[on[cap:]] == 0)           # beyond it: no photoelectrons
    assert np.any(np.asarray(ref_h.pe).reshape(-1)[on[cap:]] != 0)


@pytest.mark.parametrize("cap", [-1, True, 2.0, "64"])
def test_bad_readout_capacity_is_refused(cap):
    with pytest.raises(ValueError, match="readout_capacity"):
        ds.Settings(readout_capacity=cap)
    with pytest.raises(ValueError, match="readout_capacity"):
        replace(MEAN, readout_capacity=cap)


@pytest.mark.skipif(SUPPORTED, reason="this JAX supports the live draw")
def test_live_readout_is_refused_where_it_would_differ():
    with pytest.raises(RuntimeError, match="does not reproduce"):
        run(replace(MEAN, readout_capacity=64), jnp.float64)


X64_OFF = textwrap.dedent("""
    import jax, jax.numpy as jnp, numpy as np
    jax.config.update("jax_enable_x64", False)
    from dataclasses import replace
    import novafastsim_detsim as ds
    from novafastsim_detsim import sim
    geom = ds.Geometry(n_planes=48, n_cells=40)
    p = ds.to_device(ds.default_params(geom), jnp.float32)
    pm = float(np.sqrt(500.0 ** 2 + 2 * 500.0 * 105.6583755))
    ev = ds.make([-13], [[-10.0, 8.0, 25.0]], [[0.3 * pm, 0.0, pm]], dtype=jnp.float32)
    s = ds.Settings(track_stoch=True, subcritical_tracks=True, n_delta=8, n_brem=3, secondary_steps=24)
    key = jax.random.PRNGKey(3)
    r0, h0 = jax.jit(lambda q: sim.sampled(ds.Detector(geom, s), q, ev, key))(p)
    det = ds.Detector(geom, replace(s, readout_capacity=256))
    r1, h1 = jax.jit(lambda q: sim.sampled(det, q, ev, key))(p)
    assert not jax.config.jax_enable_x64, "the live read-out turned x64 on"
    assert int(r1.diag["readout_overflow"]) == 0 and r0.pe.dtype == jnp.float32
    for a, b in zip(h1, h0):
        assert a.dtype == b.dtype and np.array_equal(np.asarray(a), np.asarray(b))
    print("ok")
""")


@needs_live
def test_live_readout_in_float32_keeps_x64_off():
    """A float32 run with x64 off (as the command line sets it): the live read-out must leave x64 off and give the
    dense hits there too."""
    out = subprocess.run([sys.executable, "-c", X64_OFF], capture_output=True, text=True, timeout=900)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stderr[-3000:]
