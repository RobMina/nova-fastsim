"""Study MU2k: the declaration's layout, and the stochastic fit's cell spectrum restricted to cells above 3 MeV."""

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

CRIT = json.loads((D1 / "fit_range_criteria.json").read_text())
MU2J = json.loads((D1 / "fit_spectrum_criteria.json").read_text())
SPEC = CRIT["fits_on_train"]["stochastic"]["cell_spectrum"]
SPEC_J = MU2J["fits_on_train"]["stochastic"]["cell_spectrum"]


@pytest.fixture
def mu2k():
    fs.configure_spectrum(SPEC)
    yield
    fs.configure_spectrum(None)


def cells(n=4000, seed=1):
    """Log-uniform cell energies (MeV) from well below the first bin to well past the top edge."""
    rng = np.random.default_rng(seed)
    e = 10.0 ** rng.uniform(-0.94, 3.5, n)
    grid = np.zeros(192 * 96)
    grid[rng.choice(grid.size, n, replace=False)] = e
    return grid.reshape(192, 96), e


def test_only_the_cell_spectrum_changes_from_mu2j():
    k, j = copy.deepcopy(CRIT["fits_on_train"]["stochastic"]), copy.deepcopy(MU2J["fits_on_train"]["stochastic"])
    assert k.pop("cell_spectrum") == {"lo": 0.5, "width": 0.1, "bins": 20, "overflow": True}
    j.pop("cell_spectrum")
    assert k == j
    assert CRIT["model"] == MU2J["model"] and CRIT["fits_on_train"]["birks"] is None


def test_counts_every_cell_above_the_first_centre_once(mu2k):
    grid, e = cells()
    h = fs.spectrum_np(grid)
    full, part = int(np.sum(e >= 10.0 ** 0.55)), int(np.sum((e > 10.0 ** 0.45) & (e < 10.0 ** 0.55)))
    assert h.shape == (20,) and full - 1e-9 <= h.sum() <= full + part + 1e-9
    g = np.zeros((192, 96))
    g[3, 4], g[5, 6] = 2.5, 5000.0                    # below the range: dropped; far above: the overflow bin
    hg = fs.spectrum_np(g)
    assert hg.sum() == pytest.approx(1.0, abs=1e-12) and hg[-1] == pytest.approx(1.0, abs=1e-12)


def test_equals_mu2j_over_the_same_range():
    grid, _ = cells()
    fs.configure_spectrum(SPEC_J)
    hj = fs.spectrum_np(grid)
    names_j = dict(fs.PARTS)
    fs.configure_spectrum(SPEC)
    hk = fs.spectrum_np(grid)
    names_k = dict(fs.PARTS)
    fs.configure_spectrum(None)
    np.testing.assert_allclose(hk, hj[15:], rtol=1e-13, atol=1e-12)   # the overflow sums in another order
    assert names_j["cell_spectrum_top"] == slice(30, 35) and names_k["cell_spectrum_top"] == slice(15, 20)
    assert names_k["cell_spectrum"] == slice(0, 20) and names_k["long_profile"] == slice(20, 140)
    assert names_k["depth_moments"] == slice(171, 173)
    assert [n for n, _ in fs.PARTS] == ["cell_spectrum", "long_profile", "lat_profile", "escint", "depth_moments"]


@pytest.mark.parametrize("dtype,tol", [("float64", 1e-10), ("float32", 2e-4)])
def test_numpy_and_jax_spectra_agree(mu2k, dtype, tol):
    grid, _ = cells(seed=2)
    hn = fs.spectrum_np(grid)
    hj = np.asarray(jax.jit(fs.spectrum_jnp)(jnp.asarray(grid, getattr(jnp, dtype))), np.float64)
    np.testing.assert_allclose(hj, hn, rtol=tol, atol=tol)


def test_jitted_spectrum_follows_the_binning():
    """configure_spectrum clears jax's traces: a fresh jit of spectrum_jnp must not reuse the old binning."""
    g = jnp.asarray(cells(seed=3)[0])
    fs.configure_spectrum(SPEC)
    a = jax.jit(fs.spectrum_jnp)(g).shape
    fs.configure_spectrum(SPEC_J)
    b = jax.jit(fs.spectrum_jnp)(g).shape
    fs.configure_spectrum(None)
    assert a == (20,) and b == (35,)
