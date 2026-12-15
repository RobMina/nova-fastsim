"""Scorecard rows from detsim_throughput.py records: per record file and dtype, the batch with the best warm rate.

    python benchmarks/perf/scorecard.py RECORD.json ... [--stock-rate EV_PER_S] [--stock-su-per-event SU]
        [--target 1000] [--json OUT.json]

``--stock-rate`` (events/s of the reference on one CPU core) and ``--stock-su-per-event`` are passed in by the
caller, so no reference numbers live in this repository. Prints a Markdown table: device, dtype, batch, warm and
device-resident events/s, per-job events/s, cold first pass, peak device GB, SU/h, SU/event, and the throughput
multiple and SU ratio against the reference when given.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def best_runs(rec):
    out = {}
    for r in rec["runs"]:
        if any(r.get("diag_overflow", {}).values()):
            continue                    # capacities dropped rows or channels: the run does not count
        if r.get("ok") and (r["dtype"] not in out or r["warm_events_per_s"] > out[r["dtype"]]["warm_events_per_s"]):
            out[r["dtype"]] = r
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("records", nargs="+")
    ap.add_argument("--stock-rate", type=float)
    ap.add_argument("--stock-su-per-event", type=float)
    ap.add_argument("--target", type=float, default=1000.0)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    rows = []
    for f in a.records:
        rec = json.loads(Path(f).read_text())
        su_h = rec.get("slurm", {}).get("su_per_hour")
        for dt, r in sorted(best_runs(rec).items()):
            mem = r.get("memory", {}).get("peak_bytes_in_use")
            row = {"record": Path(f).name, "device": rec["device_kind"], "partition": rec.get("slurm", {}).get("partition"),
                   "events": rec["events"]["n"], "dtype": dt, "batch": r["batch"],
                   "warm_ev_s": r["warm_events_per_s"], "device_resident_ev_s": r.get("warm_events_per_s_device_resident"),
                   "per_job_ev_s": r["per_job_events_per_s"], "cold_first_pass_s": r["cold_first_pass_s"],
                   "compile_s": r["compile_s"], "peak_GB": mem / 1e9 if mem else None, "su_per_hour": su_h,
                   "su_per_event_warm": r.get("su_per_event_warm"), "su_per_event_per_job": r.get("su_per_event_per_job")}
            if a.stock_rate:
                row["x_stock_core_warm"] = r["warm_events_per_s"] / a.stock_rate
                row["x_stock_core_per_job"] = r["per_job_events_per_s"] / a.stock_rate
            if a.stock_su_per_event and row["su_per_event_warm"] is not None:
                row["su_ratio_warm"] = row["su_per_event_warm"] / a.stock_su_per_event
                row["su_ratio_per_job"] = row["su_per_event_per_job"] / a.stock_su_per_event
            rows.append(row)

    def f(v, fmt):
        return "-" if v is None else format(v, fmt)
    print("| device | dtype | batch | warm ev/s | device-resident ev/s | per-job ev/s | cold pass s | peak GB | SU/h | "
          "SU/event warm | x stock core (warm / job) | SU ratio (warm / job) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        x = (f"{r['x_stock_core_warm']:.1f} / {r['x_stock_core_per_job']:.1f}" if "x_stock_core_warm" in r else "-")
        s = (f"{r['su_ratio_warm']:.3g} / {r['su_ratio_per_job']:.3g}" if "su_ratio_warm" in r else "-")
        print(f"| {r['device']} | {r['dtype']} | {r['batch']} | {r['warm_ev_s']:.1f} | {f(r['device_resident_ev_s'], '.1f')} | "
              f"{r['per_job_ev_s']:.1f} | {r['cold_first_pass_s']:.0f} | {f(r['peak_GB'], '.1f')} | {f(r['su_per_hour'], '.1f')} | "
              f"{f(r['su_per_event_warm'], '.3g')} | {x} | {s} |")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
