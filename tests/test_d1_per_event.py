"""The D1 writers keep their per-event arrays (d1_compare.save_per_event) so a run can be rescored later."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "d1"))
import d1_compare as D  # noqa: E402


def test_per_event_round_trip(tmp_path):
    obs = [{"ncells": 3, "long_profile": np.arange(4.0)}, {"ncells": 5, "long_profile": np.ones(4)}]
    hits = np.array([[0, 12.5, 1.0], [1, 40.0, 3.0], [1, 7.0, 0.5]])
    D.save_per_event(tmp_path / "per_event.npz", obs, hits=hits)
    z = np.load(tmp_path / "per_event.npz")
    assert set(z.files) == {"ncells", "long_profile", "hits"}
    np.testing.assert_array_equal(z["ncells"], [3.0, 5.0])
    np.testing.assert_array_equal(z["long_profile"], [np.arange(4.0), np.ones(4)])
    np.testing.assert_array_equal(z["hits"], hits)
    assert all(z[k].dtype == np.float64 for k in z.files)


def test_arrays_only(tmp_path):
    D.save_per_event(tmp_path / "x.npz", hits=np.zeros((0, 6)), events=np.ones((2, 5), np.float32))
    z = np.load(tmp_path / "x.npz")
    assert z["hits"].shape == (0, 6) and z["events"].dtype == np.float64
