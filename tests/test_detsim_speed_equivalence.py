"""Speed-ups that must not change results: binary-search cell lookup, per-block plane/cell windows for segments of
bounded length, the opt-in segment and lit-channel capacities, and unrolled stepping scans."""

from dataclasses import replace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

ds = pytest.importorskip("novafastsim_detsim")
from novafastsim_detsim import deposits, geometry, sim  # noqa: E402

GEOM = ds.Geometry(n_planes=64, n_cells=48)
MU2 = ds.Detector(GEOM, replace(ds.Settings(), track_stoch=True, subcritical_tracks=True, shower_containment=0.01,
                                shower_r_cap=3.5, n_delta=8, n_brem=3, secondary_steps=24, secondary_step=2.0,
                                n_stoch=64, n_shower_photons=64, stoch_as_shower=True, quench_own_dedx=True))
BASE = ds.default_params(GEOM)
ME, MMU = 0.51099895, 105.6583755


@pytest.fixture(autouse=True, scope="module")
def _free_executables():
    """This module compiles many large programs; free them for the rest of the suite (the CPU backend aborted in a
    later compile when the executables of a whole suite were kept)."""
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


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_count_le_matches_the_comparison_sum(dtype):
    rng = np.random.default_rng(1)
    tab = np.sort(rng.normal(size=(5, 37)), axis=1).astype(dtype)
    tab[2, 10:14] = tab[2, 10]                                            # ties
    row = rng.integers(0, 5, size=400)
    x = np.concatenate([rng.normal(size=300) * 2, tab[row[300:], rng.integers(0, 37, size=100)]]).astype(dtype)
    x[5] = np.nan
    want = np.sum(tab[row] <= x[:, None], axis=1)
    got = np.asarray(geometry._count_le(jnp.asarray(tab), jnp.asarray(row), jnp.asarray(x)))
    np.testing.assert_array_equal(got, want)
    for n in (0, 1, 2):                                                    # the smallest tables (no search for n = 0)
        t = np.sort(rng.normal(size=(3, n)), axis=1).astype(dtype)
        r = rng.integers(0, 3, size=50)
        y = (rng.normal(size=50) * 2).astype(dtype)
        got = np.asarray(geometry._count_le(jnp.asarray(t), jnp.asarray(r), jnp.asarray(y)))
        np.testing.assert_array_equal(got, np.sum(t[r] <= y[:, None], axis=1))


def test_windows_never_exceed_the_detector_windows():
    det = ds.Detector(GEOM)
    assert geometry.windows(det) == (det.plane_window, det.cell_window)
    assert geometry.windows(det, 1e3) == (det.plane_window, det.cell_window)
    kp, kc = geometry.windows(det, 2.0)
    assert kp <= det.plane_window and kc <= det.cell_window and kp * kc < det.plane_window * det.cell_window
    g = det.geometry                                                      # a step a hair over a whole pitch fits
    assert geometry.windows(det, 2 * g.plane_pitch)[0] == min(4, det.plane_window)   # 3 planes + 1 for the margin


@pytest.mark.parametrize("dtype,rtol", [(jnp.float64, 1e-12), (jnp.float32, 1e-5)])
def test_block_windows_give_the_same_response(dtype, rtol):
    p, ev, key = params(dtype), event(dtype), jax.random.PRNGKey(7)
    tabs = sim.tables(dtype)
    seg, blocks = deposits.sampled_blocks(MU2, p, tabs, ev, key)
    ref = deposits.sampled_from_particles(MU2, p, tabs, ev, key)
    for a, b in zip(seg, ref):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert sum(n for n, _ in blocks) == seg.edep.shape[0] and any(L is not None for _, L in blocks)
    one = jax.jit(lambda q, s: sim.accumulate(MU2, q, s))(p, seg)
    blk = jax.jit(lambda q, s: sim.accumulate(MU2, q, s, blocks))(p, seg)
    assert float(one.diag["overflow"]) == 0 and float(blk.diag["overflow"]) == 0
    assert float(one.edep.sum()) > 100.0
    for f in ("edep", "evis", "pe", "time", "adc", "p_hit"):
        np.testing.assert_allclose(np.asarray(getattr(blk, f)), np.asarray(getattr(one, f)), rtol=rtol, atol=0)
    for k in one.diag:
        np.testing.assert_allclose(np.asarray(blk.diag[k]), np.asarray(one.diag[k]), rtol=rtol)
    full = sim.sampled_deposits(MU2, p, ev, key)                          # one jit: fused differently, round-off
    np.testing.assert_allclose(float(full.pe.sum()), float(blk.pe.sum()), rtol=100 * rtol)


def test_block_windows_keep_the_gradients():
    p, ev, key = params(jnp.float64), event(jnp.float64), jax.random.PRNGKey(7)
    names = ("optics.yield_per_mev", "track_xi_scale", "stoch_len", "shower_inert_scale")

    def f(theta, use_blocks):
        q = dict(p)
        q.update({n: theta[i] for i, n in enumerate(names)})
        seg, blocks = deposits.sampled_blocks(MU2, q, sim.tables(jnp.float64), ev, key)
        return jnp.sum(sim.accumulate(MU2, q, seg, blocks if use_blocks else None).pe)

    theta = jnp.stack([p[n] for n in names])
    g0 = jax.jit(jax.grad(lambda t: f(t, False)))(theta)
    g1 = jax.jit(jax.grad(lambda t: f(t, True)))(theta)
    np.testing.assert_allclose(np.asarray(g1), np.asarray(g0), rtol=1e-10)


@pytest.mark.parametrize("dtype,rtol", [(jnp.float64, 1e-9), (jnp.float32, 2e-3)])   # two jits: fusion round-off
def test_segment_capacity_keeps_the_response_and_flags_overflow(dtype, rtol):
    p, ev, key = params(dtype), event(dtype), jax.random.PRNGKey(7)
    seg = deposits.sampled_from_particles(MU2, p, sim.tables(dtype), ev, key)
    n = int(jnp.sum(seg.mask & (seg.edep != 0)))
    assert 0 < n < seg.edep.shape[0] // 4
    ref = sim.sampled_deposits(MU2, p, ev, key)
    big = ds.Detector(GEOM, replace(MU2.settings, segment_capacity=n + 64))
    got = sim.sampled_deposits(big, p, ev, key)
    assert int(got.diag["capacity_overflow"]) == 0
    for f in ("edep", "evis", "pe", "time", "adc", "p_hit"):
        a, b = np.asarray(getattr(got, f)), np.asarray(getattr(ref, f))
        np.testing.assert_allclose(a, b, rtol=rtol, atol=1e-3 * rtol * np.abs(b).max())
    small = ds.Detector(GEOM, replace(MU2.settings, segment_capacity=n // 2))
    lost = sim.sampled_deposits(small, p, ev, key)
    assert int(lost.diag["capacity_overflow"]) == n - n // 2
    k = np.flatnonzero(np.asarray(seg.mask & (seg.edep != 0)))
    e_kept = float(np.asarray(seg.edep, np.float64)[k[:n // 2]].sum())
    np.testing.assert_allclose(float(lost.diag["e_dropped"]), float(lost.diag["e_total"]) - e_kept, rtol=10 * rtol)
    assert float(got.diag["e_dropped"]) == 0.0
    every = sim.sampled_deposits(ds.Detector(GEOM, replace(MU2.settings, segment_capacity=seg.edep.shape[0])), p, ev, key)
    assert int(every.diag["capacity_overflow"]) == 0 and float(every.diag["e_dropped"]) == 0.0   # no compaction
    np.testing.assert_allclose(np.asarray(every.pe), np.asarray(ref.pe), rtol=rtol, atol=1e-3 * rtol * float(ref.pe.max()))
    assert float(lost.edep.sum()) < float(ref.edep.sum())
    assert "capacity_overflow" not in ref.diag
    x_ref, x_small = sim.expected(MU2, p, ev), sim.expected(small, p, ev)       # the mean deposits are not compacted
    assert "capacity_overflow" not in x_small.diag
    for f in ("edep", "pe", "adc", "p_hit"):
        np.testing.assert_array_equal(np.asarray(getattr(x_small, f)), np.asarray(getattr(x_ref, f)))


def test_segment_capacity_keeps_the_gradients():
    p, ev, key = params(jnp.float64), event(jnp.float64), jax.random.PRNGKey(7)
    names = ("optics.yield_per_mev", "track_xi_scale", "stoch_len", "shower_inert_scale", "stoch_theta")
    seg = deposits.sampled_from_particles(MU2, p, sim.tables(jnp.float64), ev, key)
    cap = ds.Detector(GEOM, replace(MU2.settings, segment_capacity=int(jnp.sum(seg.mask & (seg.edep != 0))) + 64))

    def f(theta, det):
        q = dict(p)
        q.update({n: theta[i] for i, n in enumerate(names)})
        return jnp.sum(sim.sampled_deposits(det, q, ev, key).pe)

    theta = jnp.stack([p[n] for n in names])
    np.testing.assert_allclose(np.asarray(jax.grad(f)(theta, cap)), np.asarray(jax.grad(f)(theta, MU2)), rtol=1e-10)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("group", [0, 32])
def test_channel_capacity_keeps_the_expected_front_end(dtype, group):
    p, ev, key = params(dtype), event(dtype), jax.random.PRNGKey(7)
    p["apd.crosstalk"] = jnp.asarray(0.002 if group else 0.0, dtype)
    det = ds.Detector(GEOM, replace(MU2.settings, apd_group=group))
    seg = deposits.sampled_from_particles(det, p, sim.tables(dtype), ev, key)
    ref = jax.jit(lambda q, s: sim.accumulate(det, q, s))(p, seg)
    n = int(jnp.sum(ref.pe > 0))
    lit = ds.Detector(GEOM, replace(det.settings, channel_capacity=n + 16))
    got = jax.jit(lambda q, s: sim.accumulate(lit, q, s))(p, seg)
    assert int(got.diag["channel_overflow"]) == 0
    rtol = 1e-12 if dtype == jnp.float64 else 1e-5
    exact = jax.default_backend() == "cpu"                # elsewhere the scatter-add order (atomics) may differ
    for f in ("edep", "pe", "time"):
        np.testing.assert_allclose(np.asarray(getattr(got, f)), np.asarray(getattr(ref, f)), rtol=0 if exact else rtol,
                                   atol=0 if exact else rtol * float(np.abs(np.asarray(getattr(ref, f))).max()))
    for f in ("adc", "p_hit"):
        np.testing.assert_allclose(np.asarray(getattr(got, f)), np.asarray(getattr(ref, f)), rtol=rtol, atol=0)
    small = ds.Detector(GEOM, replace(det.settings, channel_capacity=n // 2))
    assert int(jax.jit(lambda q, s: sim.accumulate(small, q, s))(p, seg).diag["channel_overflow"]) > 0
    g0 = jax.jit(jax.grad(lambda q, s: jnp.sum(sim.accumulate(det, q, s).p_hit)))(p, seg)["optics.yield_per_mev"]
    g1 = jax.jit(jax.grad(lambda q, s: jnp.sum(sim.accumulate(lit, q, s).p_hit)))(p, seg)["optics.yield_per_mev"]
    np.testing.assert_allclose(float(g1), float(g0), rtol=10 * rtol)


FAT = ds.Detector(GEOM, replace(MU2.settings, scan_unroll=5))   # 5 divides neither 256 nor 24: remainder steps too


@pytest.mark.parametrize("dtype,rtol", [(jnp.float64, 1e-12), (jnp.float32, 1e-5)])
def test_scan_unroll_gives_the_same_deposits_and_response(dtype, rtol):
    p, ev, key = params(dtype), event(dtype), jax.random.PRNGKey(7)
    tabs = sim.tables(dtype)
    ref = jax.jit(lambda q: deposits.sampled_from_particles(MU2, q, tabs, ev, key))(p)
    got = jax.jit(lambda q: deposits.sampled_from_particles(FAT, q, tabs, ev, key))(p)
    assert float(jnp.sum(jnp.where(ref.mask, ref.edep, 0))) > 100.0
    for name, a, b in zip(ref._fields, got, ref):
        a, b = np.asarray(a), np.asarray(b)
        if a.dtype.kind in "biu":
            np.testing.assert_array_equal(a, b, err_msg=name)
        else:
            np.testing.assert_allclose(a, b, rtol=rtol, atol=rtol * max(float(np.abs(b).max()), 1.0), err_msg=name)
    r0, r1 = sim.sampled_deposits(MU2, p, ev, key), sim.sampled_deposits(FAT, p, ev, key)
    for f in ("edep", "pe", "adc", "p_hit"):
        b = np.asarray(getattr(r0, f))
        np.testing.assert_allclose(np.asarray(getattr(r1, f)), b, rtol=100 * rtol, atol=100 * rtol * float(np.abs(b).max()))


def test_scan_unroll_keeps_the_gradients_and_refuses_bad_values():
    p, ev, key = params(jnp.float64), event(jnp.float64), jax.random.PRNGKey(7)
    names = ("track_xi_scale", "track_ms_scale", "rho_stop", "optics.yield_per_mev")

    def f(theta, det):
        q = dict(p)
        q.update({n: theta[i] for i, n in enumerate(names)})
        return jnp.sum(sim.sampled_deposits(det, q, ev, key).pe)

    theta = jnp.stack([p[n] for n in names])
    g0, g1 = jax.grad(f)(theta, MU2), jax.grad(f)(theta, FAT)
    assert np.all(np.isfinite(np.asarray(g0))) and np.any(np.asarray(g0) != 0)
    np.testing.assert_allclose(np.asarray(g1), np.asarray(g0), rtol=1e-9)
    for bad in (0, -2, True, 4.0):                                       # True would be a full unroll to JAX
        with pytest.raises(ValueError, match="scan_unroll"):
            replace(MU2.settings, scan_unroll=bad)
