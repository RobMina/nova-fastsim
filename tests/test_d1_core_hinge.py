"""Study MU2q: above a fixed hinge energy the mean shower's core fraction follows a power law in the shower energy
(Settings.lat_pcore_hinge, ``lat_pcore_slope``); the declaration differs from MU2l's only there and in the fit."""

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
CRIT = json.loads((D1 / "core_hinge_criteria.json").read_text())
MU2L = json.loads((D1 / "fit_photons_criteria.json").read_text())

GEOM = ds.Geometry(n_planes=128, n_cells=96)
HINGE = 5000.0
ENERGIES = [300.0, 1000.0, 3000.0, 4900.0, 7000.0, 12000.0]     # MeV; 20 electrons each


def test_only_the_hinge_and_the_fitted_parameter_change_from_mu2l():
    m, l_ = copy.deepcopy(CRIT["model"]["settings"]), copy.deepcopy(MU2L["model"]["settings"])
    assert m.pop("lat_pcore_hinge") == HINGE and m == l_
    fm, fl = copy.deepcopy(CRIT["fits_on_train"]["stochastic"]), copy.deepcopy(MU2L["fits_on_train"]["stochastic"])
    assert fm.pop("params") == ["lat_pcore_slope"]
    assert fm.pop("bounds") == {"lat_pcore_slope": [-1.5, 1.0]} and fm.pop("start") == {"lat_pcore_slope": 0.0}
    assert fm.pop("max_nfev") == 60
    for k in ("params", "bounds", "start", "max_nfev"):
        fl.pop(k)
    assert fm == fl and "hot_shares" not in fm
    assert CRIT["fits_on_train"]["birks"] == MU2L["fits_on_train"]["birks"]
    assert CRIT["fits_on_train"]["rest"].startswith(MU2L["fits_on_train"]["rest"])


def electrons(dt, energies=ENERGIES, k=20):
    n = k * len(energies)
    pz = np.repeat(energies, k)
    return ds.make([11] * n, [[1.0, 0.7, 30.0]] * n, [[0.0, 0.0, z] for z in pz], dtype=dt), n


def setup(hinge, slope, dtype="float64"):
    det = ds.Detector(GEOM, replace(ds.Detector(GEOM).settings, n_stoch=256, lat_pcore_hinge=hinge,
                                    quench_own_dedx=True))
    p = ds.to_device(ds.default_params(GEOM), dtype)
    dt = getattr(jnp, dtype)
    p["stoch_frac"] = jnp.asarray(1.0, dt)
    p["stoch_theta"] = jnp.asarray(0.1, dt)
    p["lat_pcore_slope"] = jnp.asarray(slope, dt)
    return det, p, dt


def profile(hinge, slope, dtype="float64"):
    det, p, dt = setup(hinge, slope, dtype)
    e, n = electrons(dt)
    prof = deposits.shower_profile(det, p, e, jnp.zeros((n,), dt))
    return prof, det, p, e


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_slope_zero_is_mu2l_bit_for_bit(dtype):
    a, *_ = profile(0.0, 0.4, dtype)
    b, *_ = profile(HINGE, 0.0, dtype)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_showers_below_the_hinge_are_unchanged_at_any_slope(dtype):
    a, *_ = profile(0.0, 0.0, dtype)
    b, *_ = profile(HINGE, -0.8, dtype)
    below = np.asarray(a.E) < HINGE
    assert below.sum() == 80 and (~below).sum() == 40
    for x, y in zip(a, b):
        np.testing.assert_array_equal(np.asarray(x)[below], np.asarray(y)[below])


@pytest.mark.parametrize("dtype,tol", [("float64", 1e-12), ("float32", 1e-5)])
def test_core_fraction_follows_the_power_law_above_the_hinge(dtype, tol):
    slope = -0.6
    a, *_ = profile(0.0, 0.0, dtype)
    b, *_ = profile(HINGE, slope, dtype)
    E = np.asarray(a.E, np.float64)
    above = E >= HINGE
    # beyond head_x0 no head energy is mixed into the core fraction, so there pc_b / pc_a is the factor wherever
    # pc_a is inside (0, 1) (not clipped)
    pa, pb = np.asarray(a.pc, np.float64), np.asarray(b.pc, np.float64)
    want = (np.maximum(E, HINGE) / HINGE) ** slope
    deep = np.asarray(a.edges, np.float64)[:, :-1] >= float(ds.default_params(GEOM)["head_x0"]) + 1e-9
    ok = deep & (pa > 1e-6) & (pa < 1.0 - 1e-6) & above[:, None]
    assert ok.sum() > 100
    np.testing.assert_allclose((pb / np.where(ok, pa, 1.0))[ok], np.broadcast_to(want[:, None], pa.shape)[ok],
                               rtol=tol)
    for f in ("E", "edges", "dF", "r_c", "r_t", "use"):                # widths, longitudinal profile, energy
        np.testing.assert_array_equal(np.asarray(getattr(a, f)), np.asarray(getattr(b, f)))
    assert np.all(pb[above] <= pa[above] + 1e-12)                      # a negative slope lowers the core


def test_pieces_keep_energy_and_count_and_spread_out_above_the_hinge():
    out = []
    for slope in (0.0, -0.8):
        prof, det, p, e = profile(HINGE, slope)
        out.append((deposits.stochastic_segments(det, p, e, prof, jax.random.PRNGKey(5)), prof))
    (a, pa), (b, _) = out
    np.testing.assert_array_equal(np.asarray(a.edep), np.asarray(b.edep))
    np.testing.assert_array_equal(np.asarray(a.mask), np.asarray(b.mask))
    E = np.asarray(pa.E)
    ca, cb = 0.5 * np.asarray(a.p0 + a.p1), 0.5 * np.asarray(b.p0 + b.p1)
    v0, d = np.asarray(e.vertex)[:, None, :], np.asarray(pa.d)[:, None, :]

    def radial(c):
        rel = c - v0
        return np.linalg.norm(rel - np.sum(rel * d, -1, keepdims=True) * d, axis=-1)

    m = np.asarray(a.mask)
    below, above = E < HINGE, E >= HINGE
    np.testing.assert_array_equal(ca[below], cb[below])
    assert radial(cb)[above[:, None] & m].mean() > 1.1 * radial(ca)[above[:, None] & m].mean()


def test_slope_gradient_is_finite_and_nonzero():
    det, p, dt = setup(HINGE, 0.0)
    e, n = electrons(dt, [3000.0, 9000.0], 2)

    def mean_core(sl):
        prof = deposits.shower_profile(det, dict(p, lat_pcore_slope=sl), e, jnp.zeros((n,), dt))
        return jnp.sum(prof.pc * prof.dF)

    g = float(jax.grad(mean_core)(-0.2))
    assert np.isfinite(g) and g != 0.0
