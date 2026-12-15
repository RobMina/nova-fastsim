"""Study MU2i: the declaration's layout, and the stochastic fit's bounded Nelder-Mead path."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
D1 = Path(__file__).resolve().parents[1] / "benchmarks" / "d1"
sys.path.insert(0, str(D1))
fit_stochastic = pytest.importorskip("d1_fit_stochastic")

CRIT = json.loads((D1 / "fit_method_criteria.json").read_text())
MU2H = json.loads((D1 / "shower_photons_criteria.json").read_text())
FC = CRIT["fits_on_train"]["stochastic"]
NAMES = FC["params"]
LO = np.array([FC["bounds"][n][0] for n in NAMES])
HI = np.array([FC["bounds"][n][1] for n in NAMES])
X0 = np.array([FC["start"][n] for n in NAMES])


def test_only_the_method_changes_from_mu2h():
    h = MU2H["fits_on_train"]["stochastic"]
    assert CRIT["model"] == MU2H["model"]
    assert FC["params"] == h["params"] and FC["bounds"] == h["bounds"] and FC["start"] == h["start"]
    assert FC["method"] == "nelder-mead" and "method" not in h        # MU2h's record took the least-squares path
    assert CRIT["fits_on_train"]["birks"] is None


def rough_chi2(m, seen):
    span = HI - LO

    def chi2(x):
        seen.append(np.array(x))
        z = (x - LO) / span
        zm = (m - LO) / span
        return 1e4 * float(np.sum((z - zm) ** 2)) + 0.3 * float(np.sum(np.sin(2000.0 * z) ** 2))

    return chi2


def test_recovers_an_interior_minimum_of_a_rough_problem():
    m = np.array([5.5, 0.35, 0.1, 0.15])
    seen = []
    x, info = fit_stochastic.nelder_mead(rough_chi2(m, seen), X0, LO, HI, FC)
    assert np.all(np.abs((x - m) / (HI - LO)) < 0.02)
    assert info["nfev"] <= FC["max_nfev"] and info["nfev"] == len(seen)
    assert all(np.all((s >= LO) & (s <= HI)) for s in seen)


def test_minimum_outside_the_bounds_ends_on_the_bound():
    m = np.array([5.5, 0.35, -0.5, 0.15])          # stoch_tmax_sigma below its lower bound
    seen = []
    x, _ = fit_stochastic.nelder_mead(rough_chi2(m, seen), X0, LO, HI, FC)
    assert x[2] == pytest.approx(LO[2], abs=0.02 * (HI[2] - LO[2]))
    assert all(np.all((s >= LO) & (s <= HI)) for s in seen)
