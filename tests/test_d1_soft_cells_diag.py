"""The soft-cell diagnostic's geometry and bookkeeping on synthetic cells (post hoc, after study MU2k)."""

import sys
from pathlib import Path

import numpy as np
import pytest

D1 = Path(__file__).resolve().parents[1] / "benchmarks" / "d1"
sys.path.insert(0, str(D1))
sc = pytest.importorskip("d1_soft_cells_diag")

P, C, PITCH = 8, 16, 4.0


def layout():
    u = np.broadcast_to((np.arange(C) + 0.5) * PITCH, (P, C)).copy()   # cell centres 2, 6, ... cm
    z = 10.0 * np.arange(P) + 5.0
    view = np.arange(P) % 2                                            # view 0 measures x, view 1 y
    return u, z, view


def test_axis_follows_the_view_and_the_slope():
    u, z, view = layout()
    vtx, mom = np.array([30.0, 10.0, 5.0]), np.array([0.4, 0.0, 1.0])  # x moves 0.4 cm per cm of z, y fixed
    du = sc.axis_du(vtx, mom, u, z, view, PITCH)
    assert du.shape == (P, C)
    x_axis = 30.0 + 0.4 * (z - 5.0)
    for p in range(P):
        ua = x_axis[p] if view[p] == 0 else 10.0
        np.testing.assert_allclose(du[p], (u[p] - ua) / PITCH, atol=1e-12)


def test_isolation_looks_at_its_plane_and_the_same_view():
    e = np.zeros((P, C))
    e[4, 8] = 0.5                       # alone
    e[2, 3], e[2, 5] = 0.5, 0.5         # two cells apart in a plane: neither isolated
    e[6, 12], e[0, 12] = 0.5, 0.5       # 6 planes apart: both isolated
    e[1, 1], e[3, 2] = 0.5, 0.5         # same view, two planes apart, one cell over: neither
    e[5, 14] = 0.5                      # next plane (other view) of nothing: isolated
    iso = sc.isolated(e)
    assert iso[4, 8] and iso[6, 12] and iso[0, 12] and iso[5, 14]
    assert not (iso[2, 3] or iso[2, 5] or iso[1, 1] or iso[3, 2])
    assert not iso[e == 0].any()
    e[4, 9] = 0.05                      # a trace below 0.1 MeV next to it is not a neighbour
    assert sc.isolated(e)[4, 8]


def test_event_maps_count_every_cell_once():
    rng = np.random.default_rng(4)
    e = np.where(rng.uniform(size=(P, C)) < 0.4, 10.0 ** rng.uniform(-2, 2, (P, C)), 0.0)
    du = rng.normal(0, 20, (P, C))
    dp = np.broadcast_to((np.arange(P) - 3)[:, None], (P, C))
    m = sc.event_maps(e, du, dp)
    n = int((e > sc.MEV_EDGES[0]).sum())
    assert m["mev_du"].sum() == n and m["mev_dp"].sum() == n
    np.testing.assert_allclose(m["mev_du"].sum(1), m["mev_dp"].sum(1))
    assert m["energy"].sum() == pytest.approx(e[e > sc.MEV_EDGES[0]].sum(), rel=1e-12)
    assert m["mev_dp"][:, 0].sum() == int((e[:3] > sc.MEV_EDGES[0]).sum())          # planes before the vertex
    soft = (e >= 0.1) & (e < 1.0)
    assert m["mev_du"][1:3].sum() == pytest.approx(soft.sum())
    assert m["iso"].sum() == int(sc.isolated(e).sum())


def test_summarise_bins_by_true_energy_and_serialises():
    import json
    e = np.zeros((P, C))
    e[4, 8], e[4, 9], e[6, 2] = 20.0, 0.5, 0.2      # a core cell next to the axis, its neighbour, an isolated cell
    du = np.broadcast_to(np.arange(C) - 8.5, (P, C))
    dp = np.broadcast_to((np.arange(P) - 2)[:, None], (P, C))
    m = sc.event_maps(e, du, dp)
    res = sc.summarise([m, m, m], np.array([300.0, 700.0, 800.0]))
    assert list(res) == ["0-500", "500-1000"] and res["500-1000"]["events"] == 2
    r = res["0-500"]
    assert r["core_mean_abs_du"] == pytest.approx(0.5)
    assert r["cells"] == [0.0, 1.0, 1.0, 0.0, 1.0] and r["iso_frac"] == [0.0, 1.0, 0.0, 0.0, 0.0]
    json.dumps(res)
