"""Study MU2r: above a fixed hinge energy the stochastic pieces' tilt scale follows a power law in the shower energy
(Settings.stoch_theta_hinge, ``stoch_theta_slope``); the declaration differs from MU2l's only there and in the fit."""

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
CRIT = json.loads((D1 / "tilt_hinge_criteria.json").read_text())
MU2L = json.loads((D1 / "fit_photons_criteria.json").read_text())

GEOM = ds.Geometry(n_planes=128, n_cells=96)
HINGE = 5000.0
ENERGIES = [300.0, 1000.0, 3000.0, 4900.0, 7000.0, 12000.0]     # MeV; 20 electrons each


def test_only_the_hinge_and_the_fitted_parameter_change_from_mu2l():
    m, l_ = copy.deepcopy(CRIT["model"]["settings"]), copy.deepcopy(MU2L["model"]["settings"])
    assert m.pop("stoch_theta_hinge") == HINGE and m == l_
    fm, fl = copy.deepcopy(CRIT["fits_on_train"]["stochastic"]), copy.deepcopy(MU2L["fits_on_train"]["stochastic"])
    assert fm.pop("params") == ["stoch_theta_slope"]
    assert fm.pop("bounds") == {"stoch_theta_slope": [-1.0, 2.0]} and fm.pop("start") == {"stoch_theta_slope": 0.0}
    assert fm.pop("max_nfev") == 60
    for k in ("params", "bounds", "start", "max_nfev"):
        fl.pop(k)
    assert fm == fl and "hot_shares" not in fm
    assert CRIT["fits_on_train"]["birks"] == MU2L["fits_on_train"]["birks"]
    assert CRIT["fits_on_train"]["rest"].startswith(MU2L["fits_on_train"]["rest"])


def pieces(hinge, slope, dtype="float64", key=5):
    det = ds.Detector(GEOM, replace(ds.Detector(GEOM).settings, n_stoch=256, stoch_theta_hinge=hinge,
                                    quench_own_dedx=True))
    p = ds.to_device(ds.default_params(GEOM), dtype)
    dt = getattr(jnp, dtype)
    p["stoch_frac"] = jnp.asarray(1.0, dt)
    p["stoch_theta"] = jnp.asarray(0.1, dt)
    p["stoch_theta_slope"] = jnp.asarray(slope, dt)
    n = 20 * len(ENERGIES)
    pz = np.repeat(ENERGIES, 20)
    e = ds.make([11] * n, [[1.0, 0.7, 30.0]] * n, [[0.0, 0.0, z] for z in pz], dtype=dt)
    prof = deposits.shower_profile(det, p, e, jnp.zeros((n,), dt))
    return deposits.stochastic_segments(det, p, e, prof, jax.random.PRNGKey(key)), prof, det, p, e


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_slope_zero_is_mu2l_bit_for_bit(dtype):
    a, *_ = pieces(0.0, 0.0, dtype)
    b, *_ = pieces(HINGE, 0.0, dtype)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_showers_below_the_hinge_are_unchanged_at_any_slope(dtype):
    (a, prof, *_), (b, *_) = pieces(0.0, 0.0, dtype), pieces(HINGE, 1.5, dtype)
    below = np.asarray(prof.E) < HINGE
    assert below.sum() == 80 and (~below).sum() == 40
    for x, y in zip(a, b):
        np.testing.assert_array_equal(np.asarray(x)[below], np.asarray(y)[below])


@pytest.mark.parametrize("dtype,tol", [("float64", 1e-9), ("float32", 2e-3)])
def test_tilt_follows_the_power_law_above_the_hinge_and_nothing_else_moves(dtype, tol):
    slope = 0.8
    (a, prof, det, *_), (b, *_) = pieces(HINGE, 0.0, dtype), pieces(HINGE, slope, dtype)
    E = np.asarray(prof.E, np.float64)
    d = np.asarray(prof.d, np.float64)[:, None, :]
    m = np.asarray(a.mask)

    def tilt(s):
        v = np.asarray(s.p1 - s.p0, np.float64)
        u = v / np.linalg.norm(v, axis=-1, keepdims=True)
        return np.arccos(np.clip(np.sum(u * d, -1), -1.0, 1.0))

    ta, tb = tilt(a), tilt(b)
    f = (np.maximum(E, HINGE) / HINGE) ** slope
    ok = m & (E >= HINGE)[:, None] & (ta > 1e-3) & (ta * f[:, None] < 2.5)
    assert ok.sum() > 1000
    np.testing.assert_allclose(tb[ok], (ta * f[:, None])[ok], rtol=tol)
    for name in ("edep", "mask"):                                        # energy and count
        np.testing.assert_array_equal(np.asarray(getattr(a, name)), np.asarray(getattr(b, name)))
    la = np.linalg.norm(np.asarray(a.p1 - a.p0, np.float64), axis=-1)
    lb = np.linalg.norm(np.asarray(b.p1 - b.p0, np.float64), axis=-1)
    np.testing.assert_allclose(lb[m], la[m], rtol=10 * tol)                # lengths
    np.testing.assert_allclose(np.asarray(a.p0 + a.p1, np.float64)[m], np.asarray(b.p0 + b.p1, np.float64)[m],
                               rtol=0, atol=100 * tol)                        # centres
    np.testing.assert_array_equal(np.asarray(a.t0), np.asarray(b.t0))        # times


def test_slope_gradient_is_finite_and_nonzero():
    det = pieces(HINGE, 0.0)[2]
    p = ds.to_device(ds.default_params(GEOM), "float64")
    p["stoch_frac"] = jnp.asarray(1.0)
    p["stoch_theta"] = jnp.asarray(0.1)
    e = ds.make([11] * 2, [[1.0, 0.7, 30.0]] * 2, [[0.0, 0.0, z] for z in (3000.0, 9000.0)])

    def spread(sl):
        q = dict(p, stoch_theta_slope=sl)
        prof = deposits.shower_profile(det, q, e, jnp.zeros((2,)))
        s = deposits.stochastic_segments(det, q, e, prof, jax.random.PRNGKey(1))
        v = s.p1 - s.p0
        return jnp.sum(jnp.where(s.mask, jnp.sum(v * prof.d[:, None, :], -1), 0.0))   # axial extent falls with tilt

    g = float(jax.grad(spread)(0.3))
    assert np.isfinite(g) and g != 0.0
