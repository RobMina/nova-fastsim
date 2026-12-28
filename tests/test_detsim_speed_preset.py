"""Speed presets (``config.SPEED_PRESETS``): per-sample capacities and the scan unroll. Every capacity fails closed,
so a preset gives the response, the hits and the gradients of the plain settings, or its diagnostics report what it
dropped (an electron's shower under the muon preset, a showering Michel electron under the electron preset). The live
read-out (``readout_capacity``) gives the dense draw's hits bit for bit and is set only where JAX allows it."""

import importlib.util
import os
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

ds = pytest.importorskip("novafastsim_detsim")
from novafastsim_detsim import config, sim  # noqa: E402
from scintfibrefastsim import live_poisson_jax  # noqa: E402

GEOM = ds.Geometry(n_planes=64, n_cells=48)
MU2 = ds.Detector(GEOM, replace(ds.Settings(), track_stoch=True, subcritical_tracks=True, shower_containment=0.01,
                                shower_r_cap=3.5, n_delta=8, n_brem=3, secondary_steps=24, secondary_step=2.0,
                                n_stoch=64, n_shower_photons=64, stoch_as_shower=True, quench_own_dedx=True))
BASE = ds.default_params(GEOM)
ME, MMU = 0.51099895, 105.6583755
LIVE = live_poisson_jax.live_poisson_supported()
FIELDS = ("edep", "evis", "pe", "time", "adc", "p_hit")
OVERFLOWS = ("capacity_overflow", "channel_overflow", "photon_overflow", "shower_overflow", "brem_photon_overflow")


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


def stopping_mu_plus(dtype):
    """A 120 MeV mu+ that stops and decays (a Michel electron)."""
    b = mom(120.0, MMU)
    return ds.make([-13], [[4.0, -6.0, 60.0]], [[0.0, 0.1 * b, b]], dtype=dtype)


def electron(dtype, T=800.0):
    pe = mom(T, ME)
    return ds.make([11], [[3.0, -5.0, 40.0]], [[0.1 * pe, 0.05 * pe, pe]], dtype=dtype)


def assert_same(got, ref, rtol):
    for f in FIELDS:
        a, b = np.asarray(getattr(got, f)), np.asarray(getattr(ref, f))
        np.testing.assert_allclose(a, b, rtol=rtol, atol=rtol * max(float(np.abs(b).max()), 1e-30))   # as the
        # scan_unroll equivalence tests: float32 round-off in the stepped positions moves clipped cells


def overflow(r):
    return {k: int(r.diag[k]) for k in OVERFLOWS if k in r.diag}


def test_presets_are_settings():
    names = {f for f in ds.Settings.__dataclass_fields__}
    assert set(config.SPEED_HIT_CAPACITY) == set(config.SPEED_PRESETS)
    for name, values in config.SPEED_PRESETS.items():
        assert set(values) <= names
        det = ds.speed_preset(MU2, name)
        want = {k: (v if LIVE or k != "readout_capacity" else MU2.settings.readout_capacity) for k, v in values.items()}
        assert values["readout_capacity"] > 0
        assert all(getattr(det.settings, k) == v for k, v in want.items())
        assert det.geometry == MU2.geometry and det.settings.n_delta == MU2.settings.n_delta   # the rest unchanged
    with pytest.raises(ValueError, match="unknown speed preset"):
        ds.speed_preset(MU2, "pion")
    with pytest.raises(TypeError):
        config.SPEED_PRESETS["muon"]["segment_capacity"] = 1                  # read-only
    spec = importlib.util.spec_from_file_location(
        "detsim_throughput", Path(__file__).resolve().parents[1] / "benchmarks" / "perf" / "detsim_throughput.py")
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    argv = ["run", "missing.json", "--description", "missing", "--hepevt", "missing", "--preset"]
    with pytest.raises(SystemExit):                                            # argparse refuses an unknown preset
        harness.main(argv + ["pion"])
    for name in config.SPEED_PRESETS:                                          # and accepts every known one
        with pytest.raises(Exception) as e:                                    # (then fails on the missing files)
            harness.main(argv + [name])
        assert not isinstance(e.value, SystemExit)


@pytest.mark.parametrize("dtype,rtol", [(jnp.float64, 1e-9), (jnp.float32, 2e-3)])   # two jits: fusion round-off
def test_muon_preset_keeps_the_muons(dtype, rtol):
    p, ev, key = params(dtype), muons(dtype), jax.random.PRNGKey(7)
    ref = sim.sampled_deposits(MU2, p, ev, key)
    got = sim.sampled_deposits(ds.speed_preset(MU2, "muon"), p, ev, key)
    assert overflow(got) == {k: 0 for k in OVERFLOWS}
    assert float(got.diag["e_shower_dropped"]) == 0.0 and float(got.diag["e_photon_dropped"]) == 0.0
    assert float(got.diag["e_brem_photon_dropped"]) == 0.0
    assert float(ref.edep.sum()) > 50.0
    assert_same(got, ref, rtol)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_muon_preset_keeps_the_read_out(dtype):
    p, ev, key = params(dtype), muons(dtype), jax.random.PRNGKey(7)
    _, h0 = sim.sampled(MU2, p, ev, key)
    r, h = sim.sampled(ds.speed_preset(MU2, "muon"), p, ev, key)
    assert overflow(r) == {k: 0 for k in OVERFLOWS}
    assert int(r.diag.get("readout_overflow", 0)) == 0 and ("readout_overflow" in r.diag) == LIVE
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
    p, ev, key = params(dtype), electron(dtype), jax.random.PRNGKey(7)
    p["stoch_frac"] = jnp.asarray(1.0, p["x0"].dtype)              # showers all pieces, as the preset was sized on
    ref = sim.sampled_deposits(MU2, p, ev, key)
    got = sim.sampled_deposits(ds.speed_preset(MU2, "electron"), p, ev, key)
    assert overflow(got) == {k: 0 for k in ("capacity_overflow", "channel_overflow", "shower_overflow")}
    assert float(got.diag["e_shower_dropped"]) == 0.0
    assert float(ref.edep.sum()) > 50.0
    assert_same(got, ref, rtol)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_electron_preset_reports_a_showering_secondary(dtype):
    """With the critical energy lowered below almost all of the Michel spectrum the Michel electron showers: the
    electron preset (no secondary shower slots) reports it instead of dropping its energy silently."""
    p, ev, key = params(dtype), stopping_mu_plus(dtype), jax.random.PRNGKey(7)
    p["ec"] = jnp.asarray(1.0, p["x0"].dtype)
    ref = sim.sampled_deposits(MU2, p, ev, key)
    r = sim.sampled_deposits(ds.speed_preset(MU2, "electron"), p, ev, key)
    assert int(r.diag["shower_overflow"]) >= 1 and float(r.diag["e_shower_dropped"]) > 1.0
    assert float(r.edep.sum()) < float(ref.edep.sum())


def test_electron_preset_reports_a_mean_shower_beyond_it():
    """With a mean-shower part (the default stoch_frac 0.5) one shower needs 2304 rows: the capacity says so."""
    p, ev, key = params(jnp.float64), electron(jnp.float64), jax.random.PRNGKey(7)
    assert MU2.settings.n_long * 2 * MU2.settings.n_rad * MU2.settings.n_phi > 2048
    r = sim.sampled_deposits(ds.speed_preset(MU2, "electron"), p, ev, key)
    assert int(r.diag["capacity_overflow"]) > 0 and float(r.diag["e_dropped"]) > 0.0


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


@pytest.mark.skipif(not LIVE, reason="this JAX cannot reproduce jax.random.poisson on a subset")
@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("name", ["muon", "electron"])
def test_preset_read_out_is_the_dense_draw(name, dtype):
    """The preset's live read-out against the same preset with the dense draw: one program each, the same response,
    so the hits must agree bit for bit."""
    p, key = params(dtype), jax.random.PRNGKey(7)
    ev = muons(dtype) if name == "muon" else electron(dtype)
    if name == "electron":
        p["stoch_frac"] = jnp.asarray(1.0, p["x0"].dtype)
    live = ds.speed_preset(MU2, name)
    assert live.settings.readout_capacity == config.SPEED_PRESETS[name]["readout_capacity"]
    dense = ds.Detector(GEOM, replace(live.settings, readout_capacity=0))
    r0, h0 = sim.sampled(dense, p, ev, key)
    r1, h1 = sim.sampled(live, p, ev, key)
    assert int(r1.diag["readout_overflow"]) == 0 and "readout_overflow" not in r0.diag
    np.testing.assert_array_equal(np.asarray(r1.pe), np.asarray(r0.pe))
    assert np.asarray(h0.hit).any()
    for f in ("pe", "adc", "time", "hit"):
        np.testing.assert_array_equal(np.asarray(getattr(h1, f)), np.asarray(getattr(h0, f)))


def test_live_read_out_is_supported_where_ci_requires_it():
    """CI sets NOVAFASTSIM_REQUIRE_LIVE_READOUT on a row with a recent JAX, so a JAX change that breaks the live draw
    fails there instead of silently turning the presets dense."""
    if os.environ.get("NOVAFASTSIM_REQUIRE_LIVE_READOUT"):
        assert LIVE, f"the live read-out is not supported in jax {jax.__version__}"


def test_presets_leave_the_read_out_dense_where_the_live_draw_is_unsupported(monkeypatch):
    monkeypatch.setattr(live_poisson_jax, "live_poisson_supported", lambda: False)
    for name, values in config.SPEED_PRESETS.items():
        with pytest.warns(RuntimeWarning, match="read-out stays dense"):
            s = ds.speed_preset(MU2, name).settings
        assert s.readout_capacity == MU2.settings.readout_capacity == 0
        assert all(getattr(s, k) == v for k, v in values.items() if k != "readout_capacity")
    monkeypatch.setattr(live_poisson_jax, "live_poisson_supported", lambda: True)
    for name, values in config.SPEED_PRESETS.items():
        with warnings.catch_warnings():
            warnings.simplefilter("error")                                # no warning where it is supported
            assert ds.speed_preset(MU2, name).settings.readout_capacity == values["readout_capacity"]
