# benchmarks/

`d1/`: the detector simulation against the stock simulation on the same HEPEVT electrons and single muons.
Each study has a `*_criteria.json` declared before it runs (change, fits on train chunks, tests on test chunks,
expectations); the scripts compare truth deposits per cell (`d1_compare.py`, `d1_muon_l1.py`) and cell hits
(`d1_l2.py`), fit the model (`d1_fit_*.py`) and run the labelled post-hoc diagnostics (`d1_*_diag.py`). Three
tools rest on [hep-simbench](https://github.com/RobMina/hep-simbench) (`core[bench]`): `d1_vs_parent.py` applies the
regression rule to a candidate run and its parent (`hepsimbench.compare`), `d1_hot_hits_diag.py` splits the light per
visible MeV into distribution and response terms (`hepsimbench.split`), and `d1_rescore.py` rescores a run from its
per-event arrays with clustered and paired errors (`hepsimbench.paired`). `d1_objective_jackknife.py` compares a
declared fit objective at several fit endpoints (`d1_fit_stochastic.py --evaluate`), part by part, with paired
event-jackknife errors of the differences. Stock data and results are collaboration
data and stay private; the code and criteria are public. See [`docs/detsim.md`](../docs/detsim.md).

`hepsimbench_nd.py`: phase-2 stub for [hep-simbench](https://github.com/RobMina/hep-simbench) on the NOvA ND track.

```bash
python benchmarks/hepsimbench_nd.py status
# when hep-simbench is installed:
python benchmarks/hepsimbench_nd.py synthetic --out "$TMPDIR"/nova-hepsimbench-example
```

Real ND histogram converters and workflow tables land with calib / on-device response
(phases 3–4). Scoring stays in hep-simbench; this repo only supplies ND layout helpers.
