"""Study MU2o: a fitted fraction of the stochastic pieces has isotropic directions (Settings.stoch_iso,
``stoch_iso_frac``); the declaration differs from MU2l's only there."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

ds = pytest.importorskip("novafastsim_detsim")
from dataclasses import replace  # noqa: E402

from novafastsim_detsim import deposits  # noqa: E402

D1 = Path(__file__).resolve().parents[1] / "benchmarks" / "d1"
CRIT = json.loads((D1 / "iso_pieces_criteria.json").read_text())
MU2L = json.loads((D1 / "fit_photons_criteria.json").read_text())

GEOM = ds.Geometry(n_planes=128, n_cells=96)


def test_only_the_isotropic_fraction_changes_from_mu2l():
    m, l_ = copy.deepcopy(CRIT["model"]["settings"]), copy.deepcopy(MU2L["model"]["settings"])
    assert m.pop("stoch_iso") is True and m == l_
    fm, fl = copy.deepcopy(CRIT["fits_on_train"]["stochastic"]), copy.deepcopy(MU2L["fits_on_train"]["stochastic"])
    assert fm["params"] == fl["params"] + ["stoch_iso_frac"]
    assert fm["bounds"].pop("stoch_iso_frac") == [0.0, 1.0] and fm["start"].pop("stoch_iso_frac") == 0.2
    assert fm.pop("max_nfev") == 300 and fl.pop("max_nfev") == 220
    fm["params"] = fm["params"][:-1]
    assert fm == fl
    assert CRIT["fits_on_train"]["birks"] == MU2L["fits_on_train"]["birks"]


def pieces(iso, frac, n_e=40, key=5):
    det = ds.Detector(GEOM, replace(ds.Detector(GEOM).settings, n_stoch=256, stoch_iso=iso, quench_own_dedx=True))
    p = ds.to_device(ds.default_params(GEOM), "float64")
    p["stoch_frac"] = jnp.asarray(1.0)
    p["stoch_theta"] = jnp.asarray(0.1)
    p["stoch_iso_frac"] = jnp.asarray(frac)
    e = ds.make([11] * n_e, [[1.0, 0.7, 30.0]] * n_e, [[0.0, 0.0, 3000.0]] * n_e, dtype=jnp.float64)
    prof = deposits.shower_profile(det, p, e, jnp.zeros((n_e,)))
    s = deposits.stochastic_segments(det, p, e, prof, jax.random.PRNGKey(key))
    return s, np.asarray(prof.d)


def cosines(s, axis):
    d = np.asarray(s.p1 - s.p0)
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    return np.einsum("npk,nk->np", d, axis)[np.asarray(s.mask)]


def test_fraction_zero_is_the_pieces_without_the_switch():
    a, _ = pieces(False, 0.3)
    b, _ = pieces(True, 0.0)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_fraction_one_gives_isotropic_directions():
    s, axis = pieces(True, 1.0)
    c = cosines(s, axis)
    assert len(c) > 5000
    assert abs(c.mean()) < 0.05
    np.testing.assert_allclose(np.quantile(c, [0.25, 0.5, 0.75]), [-0.5, 0.0, 0.5], atol=0.05)


def test_a_fraction_changes_only_that_share_of_directions():
    a, axis = pieces(True, 0.0)
    b, _ = pieces(True, 0.3)
    m = np.asarray(a.mask)
    np.testing.assert_array_equal(np.asarray(a.edep), np.asarray(b.edep))                        # energy unchanged
    np.testing.assert_allclose(np.asarray(a.p0 + a.p1), np.asarray(b.p0 + b.p1), rtol=0, atol=1e-9)   # centres
    np.testing.assert_array_equal(np.asarray(a.t0), np.asarray(b.t0))
    moved = np.any(np.abs(np.asarray(a.p1 - b.p1)) > 1e-9, axis=-1)[m]
    assert moved.mean() == pytest.approx(0.3, abs=0.03)
    assert cosines(a, axis).mean() > 0.98 and cosines(b, axis).mean() < 0.75
