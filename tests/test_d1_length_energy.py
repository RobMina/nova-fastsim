"""Study MU2p: the stochastic pieces' length follows the shower energy (Settings.stoch_len_energy,
``stoch_len_slope``); the declaration differs from MU2l's only there, in the start and in the budget."""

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
CRIT = json.loads((D1 / "length_energy_criteria.json").read_text())
MU2L = json.loads((D1 / "fit_photons_criteria.json").read_text())

GEOM = ds.Geometry(n_planes=128, n_cells=96)
ENERGIES = [300.0, 1000.0, 3000.0, 9000.0]          # MeV; 40 electrons each


def test_only_the_length_slope_start_and_budget_change_from_mu2l():
    m, l_ = copy.deepcopy(CRIT["model"]["settings"]), copy.deepcopy(MU2L["model"]["settings"])
    assert m.pop("stoch_len_energy") is True and m == l_
    fm, fl = copy.deepcopy(CRIT["fits_on_train"]["stochastic"]), copy.deepcopy(MU2L["fits_on_train"]["stochastic"])
    assert fm["params"] == fl["params"] + ["stoch_len_slope"]
    assert fm["bounds"].pop("stoch_len_slope") == [-1.0, 1.0] and fm["start"].pop("stoch_len_slope") == 0.0
    assert set(fm.pop("start")) == set(fl.pop("start"))     # MU2l's endpoint in place of MU2l's declared start
    assert fm.pop("max_nfev") == 300 and fl.pop("max_nfev") == 220
    fm["params"] = fm["params"][:-1]
    assert fm == fl and "hot_shares" not in fm
    assert CRIT["fits_on_train"]["birks"] == MU2L["fits_on_train"]["birks"]


def pieces(on, slope, key=5, dtype="float64"):
    det = ds.Detector(GEOM, replace(ds.Detector(GEOM).settings, n_stoch=256, stoch_len_energy=on,
                                    quench_own_dedx=True))
    p = ds.to_device(ds.default_params(GEOM), dtype)
    dt = getattr(jnp, dtype)
    p["stoch_frac"] = jnp.asarray(1.0, dt)
    p["stoch_theta"] = jnp.asarray(0.1, dt)
    p["stoch_len"] = jnp.asarray(6.0, dt)
    p["stoch_len_slope"] = jnp.asarray(slope, dt)
    n = 40 * len(ENERGIES)
    pz = np.repeat(ENERGIES, 40)
    e = ds.make([11] * n, [[1.0, 0.7, 30.0]] * n, [[0.0, 0.0, z] for z in pz], dtype=dt)
    prof = deposits.shower_profile(det, p, e, jnp.zeros((n,), dt))
    s = deposits.stochastic_segments(det, p, e, prof, jax.random.PRNGKey(key))
    return s, np.asarray(prof.E, np.float64), det, p


@pytest.mark.parametrize("dtype,rtol", [("float64", 1e-12), ("float32", 1e-6)])
def test_slope_zero_is_the_pieces_without_the_switch(dtype, rtol):
    # the switch changes the compiled graph, so XLA may fuse the arithmetic differently: equal to rounding (seen up to
    # ~1e-13 relative in float64 on one CPU build), with zeros (empty slots) exactly zero
    a, *_ = pieces(False, 0.4, dtype=dtype)
    b, *_ = pieces(True, 0.0, dtype=dtype)
    for x, y in zip(a, b):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=rtol, atol=0)


@pytest.mark.parametrize("dtype,tol", [("float64", 1e-9), ("float32", 2e-4)])
def test_lengths_counts_and_energy_follow_the_shower_energy(dtype, tol):
    slope = 0.3
    s, E, det, p = pieces(True, slope, dtype=dtype)
    m = np.asarray(s.mask)
    length = np.linalg.norm(np.asarray(s.p1 - s.p0, np.float64), axis=-1)
    want = np.clip(6.0 * (E / 1000.0) ** slope, 0.1, 0.95 * det.settings.max_segment)
    for i in range(len(E)):
        np.testing.assert_allclose(length[i][m[i]], want[i], rtol=tol)
    edep = np.asarray(s.edep, np.float64)
    np.testing.assert_allclose(edep.sum(-1), E, rtol=tol)                       # stoch_frac 1: all of it
    n_f = np.clip(E / (float(p["stoch_dedx"]) * want), 1.0, 256.0)
    np.testing.assert_allclose(m.sum(-1), np.ceil(n_f - 1e-6), atol=1)          # the count follows the length
    assert want[np.argmax(E)] > 2.0 * want[np.argmin(E)]                          # 9 GeV pieces longer than 300 MeV


def test_only_the_length_changes():
    a, *_ = pieces(True, 0.0)
    b, *_ = pieces(True, 0.3)
    da = np.asarray(a.p1 - a.p0)
    db = np.asarray(b.p1 - b.p0)
    m = np.asarray(a.mask) & np.asarray(b.mask)
    ua = da / np.linalg.norm(da, axis=-1, keepdims=True)
    ub = db / np.linalg.norm(db, axis=-1, keepdims=True)
    np.testing.assert_allclose(ua[m], ub[m], rtol=0, atol=1e-9)                                     # directions
    np.testing.assert_allclose(np.asarray(a.p0 + a.p1)[m], np.asarray(b.p0 + b.p1)[m], rtol=0, atol=1e-9)  # centres
    np.testing.assert_allclose(np.asarray(a.t0 + a.t1)[m], np.asarray(b.t0 + b.t1)[m], rtol=0, atol=1e-12)


def test_slope_gradient_is_finite():
    det = pieces(True, 0.0)[2]
    p = ds.to_device(ds.default_params(GEOM), "float64")
    p["stoch_frac"] = jnp.asarray(1.0)
    e = ds.make([11] * 4, [[1.0, 0.7, 30.0]] * 4, [[0.0, 0.0, z] for z in ENERGIES])

    def total_length(sl):
        q = dict(p, stoch_len_slope=sl)
        prof = deposits.shower_profile(det, q, e, jnp.zeros((4,)))
        s = deposits.stochastic_segments(det, q, e, prof, jax.random.PRNGKey(1))
        return jnp.sum(jnp.where(s.mask, jnp.linalg.norm(s.p1 - s.p0, axis=-1), 0.0))

    assert np.isfinite(float(jax.grad(total_length)(0.2)))
