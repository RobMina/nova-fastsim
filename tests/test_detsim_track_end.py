"""A stopping track's last segment ends at its range (expected and sampled paths), and the plane-mixture scintillator
fraction of a tabulated geometry ignores padded cells and absorber gaps."""

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

ds = pytest.importorskip("novafastsim_detsim")
from novafastsim_detsim import config, deposits, ranges, sim  # noqa: E402

GEOM = ds.Geometry(n_planes=128, n_cells=96)
BASE = ds.default_params(GEOM)
MMU = 105.6583755


def muon(T, pdg=-13):
    pm = np.sqrt((T + MMU) ** 2 - MMU ** 2)
    return ds.make([pdg], [[1.0, 0.5, 30.0]], [[0.0, 0.0, pm]], dtype=jnp.float64)


def reach(T):
    Tt, Rt = ranges.tables()
    return np.interp(T, Tt[0], Rt[0]) / float(BASE["rho_stop"])


def last_end(seg):
    e = np.asarray(seg.edep)[0]
    k = np.flatnonzero(e > 0)[-1]
    return np.asarray(seg.p1)[0, k]


@pytest.mark.parametrize("T", [150.0, 400.0, 800.0])
def test_expected_track_ends_at_its_range(T):
    p = ds.to_device(BASE, "float64")
    seg = deposits.track_segments(ds.Detector(GEOM), p, sim.tables(jnp.float64), muon(T))
    assert last_end(seg)[2] == pytest.approx(30.0 + reach(T), abs=1e-6)
    assert float(jnp.sum(seg.edep)) == pytest.approx(T, rel=1e-9)
    mk, _ = deposits.mean_michel(ds.Detector(GEOM, replace(ds.Detector(GEOM).settings, track_stoch=True)), p,
                                 sim.tables(jnp.float64), muon(T))
    assert float(mk.vertex[0, 2]) == pytest.approx(30.0 + reach(T), abs=1e-6)


@pytest.mark.parametrize("T", [150.0, 400.0])
def test_sampled_track_without_fluctuations_stops_at_its_range(T):
    det = ds.Detector(GEOM, replace(ds.Detector(GEOM).settings, track_stoch=True))
    p = ds.to_device(BASE, "float64")
    p.update(track_xi_scale=jnp.asarray(0.0), track_ms_scale=jnp.asarray(0.0))
    seg, michel = deposits.stepped_tracks(det, p, sim.tables(jnp.float64), muon(T), jax.random.PRNGKey(0))
    assert last_end(seg)[2] == pytest.approx(30.0 + reach(T), abs=1e-3)
    assert float(michel.vertex[0, 2]) == pytest.approx(30.0 + reach(T), abs=1e-3)
    assert float(jnp.sum(seg.edep)) == pytest.approx(T, rel=1e-9)


def test_uniform_scint_fraction_unchanged():
    g = GEOM
    assert g.scint_fraction == pytest.approx(g.cell_width * g.cell_depth / (g.cell_pitch * g.plane_pitch), rel=1e-15)


@pytest.mark.skipif(not os.environ.get("NOVA_FASTSIM_INPUTS"), reason="private inputs not configured")
def test_catcher_description_has_the_main_detector_mixture():
    root = Path(os.environ["NOVA_FASTSIM_INPUTS"]) / "nova" / "detector"
    det_e, p_e = config.load_description(root / "nd_S26-07-01.json")
    det_m, p_m = config.load_description(root / "nd_S26-07-01_mc.json")
    assert det_m.geometry.scint_fraction == pytest.approx(det_e.geometry.scint_fraction, rel=2e-3)
    for k in ("rho_stop", "x0", "rm", "ec"):
        assert float(p_m[k]) == pytest.approx(float(p_e[k]), rel=3e-3), k
