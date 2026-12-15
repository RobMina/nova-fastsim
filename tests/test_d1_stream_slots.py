"""Study MU2n: 1024 pieces with the first 256 drawn from the original random stream (Settings.stoch_stream_slots), so a
shower that needs at most 256 pieces is drawn exactly as in MU2l, and the declaration differs from MU2l's only there."""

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

from novafastsim_detsim import deposits, sim  # noqa: E402

D1 = Path(__file__).resolve().parents[1] / "benchmarks" / "d1"
CRIT = json.loads((D1 / "stream_slots_criteria.json").read_text())
MU2L = json.loads((D1 / "fit_photons_criteria.json").read_text())
SETTINGS = CRIT["model"]["settings"]
N_NEW, M = SETTINGS["n_stoch"], SETTINGS["stoch_stream_slots"]

GEOM = ds.Geometry(n_planes=128, n_cells=96)


def test_only_the_piece_count_and_stream_change_from_mu2l():
    m, l_ = copy.deepcopy(SETTINGS), copy.deepcopy(MU2L["model"]["settings"])
    assert l_.pop("n_stoch") == 256 and m.pop("n_stoch") == N_NEW > 256
    assert m.pop("stoch_stream_slots") == 256
    assert m == l_
    assert CRIT["fits_on_train"]["stochastic"] is None             # no refit: MU2l's fitted parameters


def det_params(n_stoch, slots):
    det = ds.Detector(GEOM, replace(ds.Detector(GEOM).settings, n_stoch=n_stoch, stoch_stream_slots=slots,
                                    quench_own_dedx=True))
    p = ds.to_device(ds.default_params(GEOM), "float64")
    return det, p


def electron(p, det, energy_over_cap):
    """One electron whose shower needs ``energy_over_cap`` x 256 pieces at stoch_dedx (with stoch_frac 1)."""
    ell = float(np.clip(float(p["stoch_len"]), 0.1, 0.95 * det.settings.max_segment))
    piece = float(p["stoch_dedx"]) * ell
    return ds.make([11], [[1.0, 0.7, 30.0]], [[0.0, 0.0, energy_over_cap * 256 * piece]], dtype=jnp.float64), piece


def pieces(n_stoch, slots, energy_over_cap, key=5):
    det, p = det_params(n_stoch, slots)
    p["stoch_frac"] = jnp.asarray(1.0)
    e, piece = electron(p, det, energy_over_cap)
    prof = deposits.shower_profile(det, p, e, jnp.zeros((1,)))
    return deposits.stochastic_segments(det, p, e, prof, jax.random.PRNGKey(key)), float(prof.E[0]), piece


def test_slots_at_or_above_n_stoch_change_nothing():
    a, _, _ = pieces(256, 0, 0.5)
    for slots in (256, 1024):
        b, _, _ = pieces(256, slots, 0.5)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_below_the_old_cap_the_first_256_pieces_are_mu2ls():
    a, _, _ = pieces(256, 0, 0.5)
    b, _, _ = pieces(N_NEW, M, 0.5)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y)[:, :256])
    assert not np.any(np.asarray(b.mask)[:, 256:]) and np.all(np.asarray(b.edep)[:, 256:] == 0.0)


def test_above_the_old_cap_pieces_stay_at_stoch_dedx():
    lo, total, piece = pieces(256, 0, 2.0)
    hi, total_hi, _ = pieces(N_NEW, M, 2.0)
    e_lo, e_hi = np.asarray(lo.edep[0])[np.asarray(lo.mask[0])], np.asarray(hi.edep[0])[np.asarray(hi.mask[0])]
    assert total_hi == pytest.approx(total, rel=1e-12)
    assert e_lo.sum() == pytest.approx(total, rel=1e-9) and e_hi.sum() == pytest.approx(total, rel=1e-9)
    assert len(e_lo) == 256 and e_lo.min() > 1.9 * piece
    assert len(e_hi) == int(np.ceil(total / piece)) and e_hi.max() == pytest.approx(piece, rel=1e-9)
    np.testing.assert_array_equal(np.asarray(lo.p0), np.asarray(hi.p0)[:, :256])      # same positions, more pieces


def test_the_cell_response_of_a_shower_below_the_cap_is_mu2ls():
    out = []
    for n, slots in ((256, 0), (N_NEW, M)):
        det, p = det_params(n, slots)
        e, _ = electron(p, det, 0.5)
        r = sim.sampled_deposits(det, p, e, jax.random.PRNGKey(11))
        out.append(r)
    a, b = out
    assert float(np.asarray(a.edep).sum()) > 0
    for f in ("edep", "evis", "pe", "time", "adc", "p_hit"):
        np.testing.assert_array_equal(np.asarray(getattr(a, f)), np.asarray(getattr(b, f)), err_msg=f)
