"""Summarise a jax.profiler trace (``detsim_throughput.py run --trace DIR``): top CUDA kernels by device time (xprof kernel_stats)
and their fusion kinds, so the expensive stages show without TensorBoard. Needs ``xprof`` (pip install xprof).

    python benchmarks/perf/trace_summary.py TRACE_DIR [--top 25] [--json OUT.json]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def table(data):
    """Rows of a gviz-style DataTable as dicts keyed by column label (lower case)."""
    d = json.loads(data) if isinstance(data, (str, bytes)) else data
    if isinstance(d, list):
        d = next((x for x in d if isinstance(x, dict) and "cols" in x), d[0])
    labels = [(c.get("label") or c.get("id") or "").lower() for c in d["cols"]]
    return [{lab: (cell or {}).get("v") for lab, cell in zip(labels, r["c"])} for r in d["rows"]], labels


def pick(labels, *words):
    for lab in labels:
        if all(w in lab for w in words):
            return lab
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("trace_dir")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    from xprof.convert import raw_to_tool_data as r2t
    paths = sorted(Path(a.trace_dir).rglob("*.xplane.pb"))
    if not paths:
        raise SystemExit(f"no *.xplane.pb under {a.trace_dir}")
    out = {"xplane": [str(p) for p in paths], "files": []}
    for p in paths:
        data, _ = r2t.xspace_to_tool_data([str(p)], "kernel_stats", {})
        rows, labels = table(data)
        name, occ = pick(labels, "kernel name"), pick(labels, "occurrences")
        dur, grid = pick(labels, "total duration"), pick(labels, "grid dim")
        if name is None or dur is None:
            out["files"].append({"file": p.name, "columns": labels})
            continue
        tot = sum(float(r[dur] or 0) for r in rows)
        by_kind = defaultdict(float)
        for r in rows:
            k = str(r[name]).rsplit("_", 1)[0] if str(r[name]).rsplit("_", 1)[-1].isdigit() else str(r[name])
            by_kind[k.split("fusion")[0].rstrip("_") or k] += float(r[dur] or 0)
        rows.sort(key=lambda r: -float(r[dur] or 0))
        top = [{"kernel": str(r[name])[:120], "total_us": float(r[dur] or 0), "share": float(r[dur] or 0) / tot if tot else None,
                "occurrences": r.get(occ), "grid": r.get(grid)} for r in rows[:a.top]]
        out["files"].append({"file": p.name, "kernels": len(rows), "device_kernel_total_us": tot,
                             "launches": sum(int(r.get(occ) or 0) for r in rows),
                             "by_kind": dict(sorted(((k, v / tot) for k, v in by_kind.items()), key=lambda kv: -kv[1])[:15]),
                             "top": top})
    print(json.dumps(out, indent=1, default=str))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
