"""Study MU2j: the declaration's layout, and the stochastic fit's extended cell spectrum with its overflow bin."""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

D1 = Path(__file__).resolve().parents[1] / "benchmarks" / "d1"
sys.path.insert(0, str(D1))
fs = pytest.importorskip("d1_fit_stochastic")

CRIT = json.loads((D1 / "fit_spectrum_criteria.json").read_text())
MU2I = json.loads((D1 / "fit_method_criteria.json").read_text())
SPEC = CRIT["fits_on_train"]["stochastic"]["cell_spectrum"]


@pytest.fixture
def mu2j():
    fs.configure_spectrum(SPEC)
    yield
    fs.configure_spectrum(None)


def cells(n=4000, seed=1):
    """Log-uniform cell energies (MeV) from just above the first bin's centre to well past the top edge."""
    rng = np.random.default_rng(seed)
    e = 10.0 ** rng.uniform(-0.94, 3.5, n)
    grid = np.zeros(192 * 96)
    grid[rng.choice(grid.size, n, replace=False)] = e
    return grid.reshape(192, 96), e


def test_only_the_cell_spectrum_changes_from_mu2i():
    j, i = copy.deepcopy(CRIT["fits_on_train"]["stochastic"]), MU2I["fits_on_train"]["stochastic"]
    assert j.pop("cell_spectrum") == {"lo": -1.0, "width": 0.1, "bins": 35, "overflow": True}
    assert j == i and "cell_spectrum" not in i
    assert CRIT["model"] == MU2I["model"] and CRIT["fits_on_train"]["birks"] is None


def test_default_spectrum_is_the_old_one():
    fs.configure_spectrum(None)
    assert (fs.N_SPEC, fs.SPEC_LO, fs.SPEC_W, fs.SPEC_OVERFLOW) == (30, -1.0, 0.1, False)
    assert [n for n, _ in fs.PARTS] == ["cell_spectrum", "long_profile", "lat_profile", "escint", "depth_moments"]
    g = np.zeros((192, 96))
    g[3, 4] = 150.0                                  # above the old top edge: dropped
    assert fs.spectrum_np(g).sum() == 0.0


def test_overflow_counts_every_cell_once_and_keeps_the_old_bins(mu2j):
    grid, e = cells()
    h = fs.spectrum_np(grid)
    assert h.shape == (35,) and h.sum() == pytest.approx(len(e), rel=1e-12)
    full, part = int(np.sum(e >= 10.0 ** 2.45)), int(np.sum((e > 10.0 ** 2.35) & (e < 10.0 ** 2.45)))
    assert full <= h[-1] <= full + part           # above the top bin's centre fully, between the last centres in part
    fs.configure_spectrum(None)
    old = fs.spectrum_np(grid)
    fs.configure_spectrum(SPEC)
    np.testing.assert_allclose(h[:29], old[:29], rtol=0, atol=1e-12)
    names = dict(fs.PARTS)
    assert names["cell_spectrum"] == slice(0, 35) and names["cell_spectrum_top"] == slice(30, 35)
    assert names["long_profile"] == slice(35, 155) and names["depth_moments"] == slice(186, 188)


@pytest.mark.parametrize("dtype,tol", [("float64", 1e-10), ("float32", 2e-4)])
def test_numpy_and_jax_spectra_agree(mu2j, dtype, tol):
    grid, _ = cells(seed=2)
    hn = fs.spectrum_np(grid)
    hj = np.asarray(jax.jit(fs.spectrum_jnp)(jnp.asarray(grid, getattr(jnp, dtype))), np.float64)
    np.testing.assert_allclose(hj, hn, rtol=tol, atol=tol)
