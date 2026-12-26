"""Throughput, memory and cost of the sampled detector simulation on one device (CPU or GPU).

Workload: HEPEVT events -> ``sim.sampled`` (sampled deposits -> cell response -> APD / front end -> hits), batched
with ``vmap`` over a fixed batch size, one random key per event (``fold_in(PRNGKey(seed), event index)``, so a draw
does not depend on the batch size or the device). The model is whatever the detector description plus the
parameter files say (``--params``, applied in order as in the D1 benchmark), so the measurement re-runs on later
models unchanged.

    python benchmarks/perf/detsim_throughput.py run OUT.json --description ND.json --params FIT.json ... \
        --hepevt CHUNK.txt ... --dtype float32 float64 --batch 16 32 [--repeat 3] [--fetch hits|sparse|summary] \
        [--hit-capacity 1024] [--in-flight 2] [--device-inputs] \
        [--stages] [--check-out SUMMARY.npz --check-events 200 --check-cells 0] [--energy-groups 4] [--trace DIR] \
        [--settings segment_capacity=2048 channel_capacity=1024] [--prng rbg]
    python benchmarks/perf/detsim_throughput.py compare REF.npz TEST.npz [--rtol 1e-6]

Per (dtype, batch) the record holds: compile time (lower + compile), cold first batch, cold first pass (compile +
one pass over the sample), warm passes (median, events/s), per-job events/s (process start to the end of the first
pass: imports, staging, compile and one pass), peak device memory and the compiled temporary size, optional stage
split (deposit draw, cell response, readout sampling) and per-energy-group rates. Under Slurm the job's ``billing``
gives SU per hour (billing / 10) and SU per event. Paths come from the arguments; nothing site-specific is stored
here. ``--check-out`` writes per-event summaries (same keys on every device) for ``compare``; ``--check-cells N`` adds
the ``[P, C]`` hit arrays of the first N events. ``--settings key=value`` overrides ``Settings`` fields after the model
is built (none by default). ``--prng`` picks JAX's random-number generator (default: JAX's own default, which
``JAX_DEFAULT_PRNG_IMPL`` can set); the record and the ``--check-out`` file name the one used. Another generator
gives other random streams, so its events are statistically equivalent but not equal to those of the default. Under
``rbg`` the per-event keys are not exact under ``vmap``: JAX draws a batch's random bits from its first event's key,
one row per event, so an event's draws depend on the batch size, its batch's events and the backend, and ``compare``
of two ``rbg`` files is meaningful only for the same batch, event order and backend (it refuses files of different
generators or ``threefry_partitionable``, and ``rbg`` files of different check-out batch sizes or devices). Only the
deposit draws depend on the batch: the read-out uses a ``threefry2x32`` key (``sim.readout_key``), per event.
The capacity diagnostics (``capacity_overflow``, ``channel_overflow``, ``photon_overflow``, ``shower_overflow``,
present only when the code reports them) are summed over the cold pass into ``diag_overflow``.

Fetch modes: ``hits`` copies the four ``[P, C]`` hit arrays of every batch to the host; ``sparse`` compacts the
read-out channels on the device first (``sim.sparse_hits``, ``--hit-capacity`` slots per event; ``hit_overflow``, the
read-out channels beyond it, is summed into ``diag_overflow`` and must be 0); ``summary`` returns per-event sums only
(the device-resident rate). ``--in-flight K`` keeps K batches dispatched before the oldest is fetched (1 = the
previous loop); with K > 1 each batch's device-to-host copy starts as soon as it is dispatched. Up to K + 1 batches'
outputs are then on the device at once (size the batch for that), and the per-batch walls are those of the fetches,
so the first one also carries the first K dispatches (the total wall is exact). ``--device-inputs`` puts
the whole sample's particle arrays on the device once per dtype and gathers each batch there, so no host-to-device
copy runs inside a pass (the sample then counts in the device's peak memory).
The per-event summaries are computed before the compaction, so ``--check-out`` summaries match across fetch modes;
with ``sparse`` the ``--check-cells`` arrays hold the read-out channels only (0 elsewhere, where ``hits`` keeps
the sampled charge), so compare cells across fetch modes on the read-out channels.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

T_START = time.time()

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
SUMMARY_KEYS = ("edep", "evis", "pe_exp", "n_hit", "pe_hit", "adc_hit")
DIAG_KEYS = ("capacity_overflow", "channel_overflow", "photon_overflow", "shower_overflow", "hit_overflow")   # summed when reported
HIT_FIELDS = ("pe", "adc", "time", "hit")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def slurm_info():
    """Job id, partition, AllocTRES billing and node of the current Slurm job (empty outside Slurm)."""
    jid = os.environ.get("SLURM_JOB_ID")
    if not jid:
        return {}
    out = {"job_id": jid, "partition": os.environ.get("SLURM_JOB_PARTITION"), "node": platform.node()}
    try:
        txt = subprocess.run(["scontrol", "show", "job", jid], capture_output=True, text=True, timeout=30).stdout
        for tok in txt.split():
            if tok.startswith("AllocTRES="):
                tres = dict(kv.split("=", 1) for kv in tok[len("AllocTRES="):].split(",") if "=" in kv)
                out["alloc_tres"] = tres
                if "billing" in tres:
                    out["billing"] = int(tres["billing"])
                    out["su_per_hour"] = int(tres["billing"]) / 10.0
    except (OSError, subprocess.SubprocessError):
        pass
    return out


def gpu_name():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30)
        mig = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout.strip()
        return {"nvidia_smi": r.stdout.strip(), "nvidia_smi_L": mig}
    except (OSError, subprocess.SubprocessError):
        return {}


def load_events(paths, select):
    """Particles ``[E, N]`` (numpy, float64) from HEPEVT chunks, padded to a common N; optional D1 selection."""
    from novafastsim_detsim import particles
    texts = [Path(p).read_text() for p in paths]
    parts = [particles.from_hepevt(t) for t in texts]
    n_max = max(np.asarray(p.pdg).shape[1] for p in parts)
    parts = [p if np.asarray(p.pdg).shape[1] == n_max else particles.from_hepevt(t, max_particles=n_max)
             for p, t in zip(parts, texts)]
    import jax
    allp = jax.tree_util.tree_map(lambda *xs: np.concatenate([np.asarray(x) for x in xs]), *parts)
    mass = np.vectorize(lambda q: particles.MASS.get(abs(int(q)), 0.0))(np.asarray(allp.pdg))
    mom, msk = np.asarray(allp.momentum, np.float64), np.asarray(allp.mask)
    energy = np.sum(np.where(msk, np.sqrt(np.sum(mom ** 2, -1) + mass ** 2), 0.0), -1) / 1000.0     # GeV
    keep = np.ones(len(energy), bool)
    if select == "d1":
        sys.path.insert(0, str(HERE.parent / "d1"))
        from d1_compare import SEL
        v = np.asarray(allp.vertex, np.float64)[:, 0]
        keep = ((np.abs(v[:, 0]) < SEL["xy"]) & (np.abs(v[:, 1]) < SEL["xy"]) & (v[:, 2] > SEL["z_lo"])
                & (v[:, 2] < SEL["z_hi"]) & (energy > SEL["e_lo"]) & (energy < SEL["e_hi"]))
    allp = jax.tree_util.tree_map(lambda x: np.asarray(x)[keep], allp)
    return allp, energy[keep]


def build_model(description, param_files):
    sys.path.insert(0, str(HERE.parent / "d1"))
    from d1_compare import apply_fit
    from novafastsim_detsim import config
    det, params = config.load_description(Path(description))
    det, recs = apply_fit(det, params, [Path(p) for p in param_files])
    return det, params, recs


def parse_settings(items):
    """``key=value`` strings to a dict; values parsed as JSON (ints, floats, true/false), else kept as strings."""
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out


def apply_settings(det, over):
    """``det`` with ``Settings`` fields replaced (unknown names raise)."""
    if not over:
        return det
    bad = [k for k in over if not hasattr(det.settings, k)]
    if bad:
        raise SystemExit(f"unknown Settings fields: {bad}")
    return dataclasses.replace(det, settings=dataclasses.replace(det.settings, **over))


def make_fns(det, params_dev, stage, hit_capacity=0):
    """Jitted batch functions. ``chain``: hits (``sim.SparseHits`` with ``hit_capacity`` > 0) + per-event summaries;
    the stage functions return reductions of every output so nothing is dropped by dead-code elimination."""
    import jax
    import jax.numpy as jnp
    from novafastsim_detsim import deposits, sim

    def keys_for(idx, seed):
        return jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(seed), i))(idx)

    def summary(r, h):
        hit = h.hit.astype(bool)
        s = {"edep": r.edep.sum(), "evis": r.evis.sum(), "pe_exp": r.pe.sum(), "n_hit": hit.sum(),
             "pe_hit": jnp.where(hit, h.pe, 0).sum(), "adc_hit": jnp.where(hit, h.adc, 0).sum()}
        s.update({k: r.diag[k] for k in DIAG_KEYS if k in r.diag})
        return s

    def chain_one(p, k):
        r, h = sim.sampled(det, params_dev, p, k)
        s = summary(r, h)
        if hit_capacity > 0:
            h = sim.sparse_hits(h, hit_capacity)
            s["hit_overflow"] = h.overflow
        return h, s

    def deposits_one(p, k):
        seg = deposits.sampled_blocks_diag(det, params_dev, sim.tables(p.vertex.dtype), p, k)[0]   # any capacity
        m = seg.mask
        return (jnp.where(m, seg.edep, 0).sum() + jnp.where(m[:, None], seg.p0 + seg.p1, 0).sum()
                + jnp.where(m, seg.t0 + seg.t1, 0).sum())

    def response_one(p, k):
        if det.settings.n_stoch > 0 or det.settings.track_stoch:
            k, kd = jax.random.split(k)
            r = sim.sampled_deposits(det, params_dev, p, kd)
        else:
            r = sim.expected(det, params_dev, p)
        return r.edep.sum() + r.evis.sum() + r.pe.sum() + r.time.sum() + r.adc.sum() + r.p_hit.sum()

    fns = {"chain": jax.jit(lambda parts, idx, seed: jax.vmap(chain_one)(parts, keys_for(idx, seed)),
                            static_argnums=2)}
    if stage:
        fns["deposits"] = jax.jit(lambda parts, idx, seed: jax.vmap(deposits_one)(parts, keys_for(idx, seed)),
                                  static_argnums=2)
        fns["response"] = jax.jit(lambda parts, idx, seed: jax.vmap(response_one)(parts, keys_for(idx, seed)),
                                  static_argnums=2)
    return fns


def batches(n, b):
    """Index batches of size b over n events; the last one is padded with event 0 (computed, not counted)."""
    out = []
    for i in range(0, n, b):
        idx = np.arange(i, min(i + b, n))
        real = len(idx)
        if real < b:
            idx = np.concatenate([idx, np.zeros(b - real, idx.dtype)])
        out.append((idx, real))
    return out


def device_peak():
    import jax
    d = jax.devices()[0]
    try:
        st = d.memory_stats() or {}
    except Exception:  # noqa: BLE001
        st = {}
    return {k: int(st[k]) for k in ("peak_bytes_in_use", "bytes_limit", "bytes_in_use") if k in st}


def device_inputs(parts_host, dtype):
    """The whole sample's particle arrays on the device (floating arrays in ``dtype``), for ``run_pass(parts_dev=)``."""
    import jax
    import jax.numpy as jnp
    fdt = getattr(jnp, dtype)
    return jax.tree_util.tree_map(lambda a: jnp.asarray(a, fdt) if np.issubdtype(a.dtype, np.floating)
                                  else jnp.asarray(a), parts_host)


def _start_copy(tree):
    """Start the device-to-host copy of every array in ``tree`` (no-op where the backend has no async copy)."""
    import jax
    for x in jax.tree_util.tree_leaves(tree):
        f = getattr(x, "copy_to_host_async", None)
        if f is not None:
            f()


def run_pass(fn, parts_host, order, b, seed, dtype, fetch, record_batches=False, tally=None, in_flight=1,
             parts_dev=None):
    """One pass over ``order`` in batches of ``b``: the inputs (gathered on the device from ``parts_dev`` when given,
    else copied from the host), the call, and the fetch (``hits`` or ``sparse``: the hits and summaries to the host;
    ``summary``: per-event summaries only). ``in_flight`` batches stay dispatched before the oldest is fetched; each
    batch's copy to the host starts when it is dispatched. Returns wall s and per-batch (wall, real events) when
    asked. ``tally`` (dict): DIAG_KEYS sums over the real events are added."""
    import collections

    import jax
    import jax.numpy as jnp
    fdt = getattr(jnp, dtype)
    if in_flight < 1:
        raise ValueError("in_flight must be >= 1")

    def put(idx):
        ev = order[idx]
        if parts_dev is not None:
            evd = jnp.asarray(ev, jnp.int32)
            return jax.tree_util.tree_map(lambda a: a[evd], parts_dev), evd
        sub = jax.tree_util.tree_map(lambda a: jnp.asarray(a[ev], fdt) if np.issubdtype(a.dtype, np.floating)
                                     else jnp.asarray(a[ev]), parts_host)
        return sub, jnp.asarray(ev, jnp.int32)

    def get(out, real):
        h, s = out
        if tally is not None:
            for k in DIAG_KEYS:
                if k in s:
                    tally[k] = tally.get(k, 0) + int(np.asarray(s[k])[:real].sum())
        if fetch in ("hits", "sparse"):
            return [np.asarray(x) for x in h] + [np.asarray(v) for v in s.values()]
        return [np.asarray(v) for v in s.values()]

    bl = batches(len(order), b)
    per = []
    t0 = time.perf_counter()
    queue, tb = collections.deque(), time.perf_counter()

    def drain_one():
        nonlocal tb
        out, real = queue.popleft()
        get(out, real)
        if record_batches:
            t = time.perf_counter(); per.append((t - tb, real)); tb = t

    for idx, real in bl:
        sub, ev = put(idx)
        out = fn(sub, ev, seed)
        if in_flight > 1:
            _start_copy(out if fetch in ("hits", "sparse") else out[1])
        queue.append((out, real))
        if len(queue) > in_flight:
            drain_one()
    while queue:
        drain_one()
    return time.perf_counter() - t0, per


def run_stage(fn, parts_host, order, b, seed, dtype, n_batches):
    import jax
    import jax.numpy as jnp
    fdt = getattr(jnp, dtype)
    bl = batches(len(order), b)[:n_batches]
    subs = []
    for idx, _ in bl:
        ev = order[idx]
        subs.append((jax.tree_util.tree_map(lambda a: jnp.asarray(a[ev], fdt) if np.issubdtype(a.dtype, np.floating)
                                            else jnp.asarray(a[ev]), parts_host), jnp.asarray(ev, jnp.int32)))
    jax.block_until_ready(fn(*subs[0], seed))                                        # compile
    t0 = time.perf_counter()
    for s in subs:
        jax.block_until_ready(fn(*s, seed))
    return (time.perf_counter() - t0) / (len(subs) * b)                               # s per event (padded)


def cmd_run(a):
    import jax
    jax.config.update("jax_enable_x64", True)
    if a.prng:
        jax.config.update("jax_default_prng_impl", a.prng)
    if a.cache_dir:
        jax.config.update("jax_compilation_cache_dir", a.cache_dir)
    import jax.numpy as jnp
    from novafastsim_detsim import config
    t_import = time.time() - T_START

    t0 = time.time()
    parts_host, energy = load_events(a.hepevt, a.select)
    det, params, recs = build_model(a.description, a.params)
    over = parse_settings(a.settings)
    det = apply_settings(det, over)
    if a.max_events:
        parts_host = jax.tree_util.tree_map(lambda x: x[:a.max_events], parts_host)
        energy = energy[:a.max_events]
    parts_host = jax.tree_util.tree_map(np.asarray, parts_host)
    n = len(energy)
    t_stage = time.time() - t0
    order = np.argsort(energy, kind="stable") if a.energy_groups else np.arange(n)

    rec = {"harness": "detsim_throughput/1", "argv": sys.argv[1:], "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "jax": jax.__version__, "backend": jax.default_backend(),
           "device": str(jax.devices()[0]), "device_kind": jax.devices()[0].device_kind, **gpu_name(),
           "slurm": slurm_info(), "host_cpus": os.cpu_count(),
           "model": {"description": {"file": Path(a.description).name, "sha256": sha256(a.description)},
                     "params": [{"file": r["file"], "sha256": r["sha256"]} for r in recs],
                     "settings": {k: getattr(det.settings, k) for k in ("n_stoch", "n_shower_photons", "track_stoch",
                                                                        "n_track", "track_step", "n_delta",
                                                                        "n_brem", "secondary_steps", "apd_group",
                                                                        "block_windows", "segment_capacity",
                                                                        "channel_capacity", "photon_capacity",
                                                                        "primary_shower_capacity",
                                                                        "secondary_shower_capacity", "shower_dtype",
                                                                        "scan_unroll")
                                  if hasattr(det.settings, k)},
                     "settings_overrides": over,
                     "planes_cells": [det.geometry.n_planes, det.geometry.n_cells]},
           "events": {"files": [{"file": Path(p).name, "sha256": sha256(p)} for p in a.hepevt], "n": int(n),
                      "select": a.select, "particles_per_event": int(np.asarray(parts_host.pdg).shape[1]),
                      "energy_GeV_q": [float(x) for x in np.quantile(energy, [0, .5, .9, 1])]},
           "seed": a.seed, "prng": str(jax.config.jax_default_prng_impl),
           "threefry_partitionable": bool(jax.config.jax_threefry_partitionable), "fetch": a.fetch, "hit_capacity": a.hit_capacity if a.fetch == "sparse" else None,
           "in_flight": a.in_flight, "device_inputs": bool(a.device_inputs),
           "t_import_s": t_import, "t_stage_s": t_stage, "runs": []}
    out = Path(a.out)

    def save():
        out.write_text(json.dumps(rec, indent=1, default=float))

    checks = {}
    hit_cap = a.hit_capacity if a.fetch == "sparse" else 0
    for dtype in a.dtype:
        p_dev = config.to_device(params, getattr(jnp, dtype))
        parts_dev = device_inputs(parts_host, dtype) if a.device_inputs else None

        def rp(fn, order_, b_, fetch, **kw):
            return run_pass(fn, parts_host, order_, b_, a.seed, dtype, fetch, in_flight=a.in_flight,
                            parts_dev=parts_dev, **kw)

        for b in sorted(a.batch):
            r = {"dtype": dtype, "batch": b}
            rec["runs"].append(r)
            fns = make_fns(det, p_dev, a.stages, hit_cap)
            chain = fns["chain"]
            try:
                fdt = getattr(jnp, dtype)
                idx0, _ = batches(n, b)[0]
                sub0 = jax.tree_util.tree_map(lambda x: jnp.asarray(x[order[idx0]], fdt)
                                              if np.issubdtype(x.dtype, np.floating) else jnp.asarray(x[order[idx0]]),
                                              parts_host)
                tc = time.time()
                lowered = chain.lower(sub0, jnp.asarray(order[idx0], jnp.int32), a.seed)
                compiled = lowered.compile()
                r["compile_s"] = time.time() - tc
                chain = (lambda c: (lambda s_, e_, seed_: c(s_, e_)))(compiled)       # the AOT executable, no recompile
                try:
                    ma = compiled.memory_analysis()
                    r["compiled_bytes"] = {k: int(getattr(ma, k)) for k in ("temp_size_in_bytes", "argument_size_in_bytes",
                                                                             "output_size_in_bytes", "generated_code_size_in_bytes")
                                           if hasattr(ma, k)}
                except Exception:  # noqa: BLE001
                    pass
                t1 = time.time()
                jax.block_until_ready(chain(sub0, jnp.asarray(order[idx0], jnp.int32), a.seed))
                r["first_batch_s"] = time.time() - t1
                tally = {}
                r["cold_first_pass_s"] = r["compile_s"] + rp(chain, order, b, a.fetch, tally=tally)[0]
                if tally:
                    r["diag_overflow"] = tally          # nonzero: capacities dropped rows or channels in this run
                r["per_job_wall_s"] = t_import + t_stage + r["cold_first_pass_s"]
                r["per_job_events_per_s"] = n / r["per_job_wall_s"]
                warm, per = [], None
                for k in range(a.repeat):
                    w, pb = rp(chain, order, b, a.fetch, record_batches=(k == 0))
                    warm.append(w)
                    per = pb if k == 0 else per
                r["warm_pass_s"] = warm
                r["warm_events_per_s"] = n / float(np.median(warm))
                r["memory"] = device_peak()
                r["host_maxrss_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
                if a.fetch in ("hits", "sparse"):
                    w2 = [rp(chain, order, b, "summary")[0] for _ in range(max(1, a.repeat // 2))]
                    r["warm_events_per_s_device_resident"] = n / float(np.median(w2))
                if a.energy_groups and per:
                    g = np.array_split(np.arange(len(per)), a.energy_groups)
                    eb = [energy[order[idx[:real]]].mean() for idx, real in batches(n, b)]
                    r["energy_groups"] = [{"mean_E_GeV": float(np.mean([eb[i] for i in gi])),
                                           "events_per_s": float(sum(per[i][1] for i in gi) / sum(per[i][0] for i in gi))}
                                          for gi in g if len(gi)]
                if a.stages:
                    nb = min(a.stage_batches, len(batches(n, b)))
                    sd = run_stage(fns["deposits"], parts_host, order, b, a.seed, dtype, nb)
                    sr = run_stage(fns["response"], parts_host, order, b, a.seed, dtype, nb)
                    sc = run_stage(lambda s, e, sd_: chain(s, e, sd_)[1], parts_host, order, b, a.seed, dtype, nb)
                    r["stage_s_per_event"] = {"deposits": sd, "cell_response": max(sr - sd, 0.0),
                                              "readout_sampling": max(sc - sr, 0.0), "chain_device": sc}
                if a.trace and (dtype, b) == (a.dtype[0], a.batch[0]):
                    with jax.profiler.trace(a.trace):
                        rp(chain, order[:4 * b], b, a.fetch)
                if a.check_out and dtype not in checks:
                    m = min(a.check_events, n)
                    cols = {k: [] for k in SUMMARY_KEYS}
                    mc = min(a.check_cells, m)
                    cells = {f: [] for f in HIT_FIELDS} if mc else {}
                    ident = np.arange(n)
                    for idx, real in batches(m, b):
                        sub = jax.tree_util.tree_map(lambda x: jnp.asarray(x[idx], fdt) if np.issubdtype(x.dtype, np.floating)
                                                     else jnp.asarray(x[idx]), parts_host)
                        h, s = chain(sub, jnp.asarray(ident[idx], jnp.int32), a.seed)
                        if hit_cap:
                            from novafastsim_detsim import sim as _sim
                            h = _sim.dense_hits(jax.tree_util.tree_map(np.asarray, h),
                                                (det.geometry.n_planes, det.geometry.n_cells))
                        for k in SUMMARY_KEYS:
                            cols[k].append(np.asarray(s[k], np.float64)[:real])
                        for f in cells:
                            cells[f].append(np.asarray(getattr(h, f))[:real])
                    checks[dtype] = {k: np.concatenate(v) for k, v in cols.items()}
                    checks[dtype].update({f"cells_{f}": np.concatenate(v)[:mc] for f, v in cells.items()})
                su = rec["slurm"].get("su_per_hour")
                if su is not None:
                    r["su_per_event_warm"] = su / 3600.0 / r["warm_events_per_s"]
                    r["su_per_event_per_job"] = su / 3600.0 / r["per_job_events_per_s"]
                r["ok"] = True
            except Exception as e:  # noqa: BLE001  (an OOM at one batch size must not lose the others)
                r["ok"] = False
                r["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:300]}"
            print(json.dumps(r, default=float), flush=True)
            save()
            jax.clear_caches()
    if a.check_out and checks:
        np.savez(a.check_out, **{f"{dt}/{k}": v for dt, c in checks.items() for k, v in c.items()},
                 meta=json.dumps({"seed": a.seed, "prng": rec["prng"], "check_batch": min(a.batch),
                                  "threefry_partitionable": rec["threefry_partitionable"],
                                  "device_kind": rec["device_kind"], "model": rec["model"], "events": rec["events"]}))
    rec["t_total_s"] = time.time() - T_START
    save()
    return 0


def cmd_compare(a):
    """Same-key comparison of per-event summaries: exact-path agreement (same dtype) and f32 vs f64 means."""
    ra, rb = np.load(a.ref), np.load(a.test)
    ma, mb = (json.loads(str(r["meta"])) if "meta" in r.files else {} for r in (ra, rb))
    gens = [m.get("prng", "threefry2x32") for m in (ma, mb)]
    if gens[0] != gens[1]:
        raise SystemExit(f"compare: the files come from different random-number generators ({gens[0]}, {gens[1]}); "
                         "their events are other draws, not the same events")
    keys = ["threefry_partitionable"] + (["check_batch", "device_kind"] if gens[0] == "rbg" else [])
    for k in keys:                     # under rbg a batch draws from its first key: same batch and device only
        if k in ma and k in mb and ma[k] != mb[k]:
            raise SystemExit(f"compare: the files differ in {k} ({ma[k]}, {mb[k]}), so their events are other draws")
    res = {"ref": Path(a.ref).name, "test": Path(a.test).name, "prng": gens[0], "pairs": {}}
    dts = sorted({k.split("/")[0] for k in ra.files if "/" in k} & {k.split("/")[0] for k in rb.files if "/" in k})
    ok = True
    for dt in dts:
        pr = {}
        for k in SUMMARY_KEYS:
            x, y = ra[f"{dt}/{k}"], rb[f"{dt}/{k}"]
            m = min(len(x), len(y))
            x, y = x[:m], y[:m]
            rel = np.abs(y - x) / np.maximum(np.abs(x), 1e-30)
            tol = a.rtol if dt == "float64" else a.rtol32
            pr[k] = {"n": int(m), "max_rel": float(rel.max()), "median_rel": float(np.median(rel)),
                     "frac_within_tol": float(np.mean(rel <= tol)), "mean_ratio": float(y.mean() / x.mean()) if x.mean() else None}
            ok &= pr[k]["frac_within_tol"] >= a.min_frac
        res["pairs"][dt] = pr
    for f, r in ((a.ref, ra), (a.test, rb)):
        if "float32/edep" in r.files and "float64/edep" in r.files:
            res.setdefault("f32_over_f64", {})[Path(f).name] = {
                k: float(r[f"float32/{k}"].mean() / r[f"float64/{k}"].mean()) for k in SUMMARY_KEYS}
        if f"{dt}/cells_hit" in ra.files and f"{dt}/cells_hit" in rb.files:
            hx, hy = ra[f"{dt}/cells_hit"].astype(bool), rb[f"{dt}/cells_hit"].astype(bool)
            m = min(len(hx), len(hy))
            hx, hy = hx[:m], hy[:m]
            both = hx & hy
            cl = {"events": int(m), "hit_cells_ref": int(hx.sum()), "hit_mismatch": int((hx != hy).sum())}
            for f in ("pe", "adc", "time"):
                x, y = ra[f"{dt}/cells_{f}"][:m].astype(np.float64), rb[f"{dt}/cells_{f}"][:m].astype(np.float64)
                rel = np.abs(y - x)[both] / np.maximum(np.abs(x[both]), 1e-30)
                cl[f] = {"max_rel_on_hits": float(rel.max()) if rel.size else 0.0,
                         "identical_frac_on_hits": float(np.mean(x[both] == y[both])) if rel.size else 1.0}
            res.setdefault("cells", {})[dt] = cl
            ok &= cl["hit_mismatch"] == 0
    res["pass"] = bool(ok)
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("out")
    r.add_argument("--description", required=True)
    r.add_argument("--params", nargs="*", default=[], help="parameter / fit files applied in order (the model)")
    r.add_argument("--hepevt", nargs="+", required=True)
    r.add_argument("--select", choices=("all", "d1"), default="all", help="d1: the D1 benchmark's vertex/energy selection")
    r.add_argument("--max-events", type=int)
    r.add_argument("--dtype", nargs="+", default=["float32", "float64"], choices=("float32", "float64"))
    r.add_argument("--batch", type=int, nargs="+", default=[16])
    r.add_argument("--repeat", type=int, default=3)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--fetch", choices=("hits", "sparse", "summary"), default="hits",
                   help="hits: the four [P, C] hit arrays come back to the host per batch; sparse: the read-out "
                        "channels compacted on the device (--hit-capacity per event); summary: per-event sums only")
    r.add_argument("--hit-capacity", type=int, default=1024, help="read-out channels per event kept by --fetch sparse")
    r.add_argument("--in-flight", type=int, default=1, help="batches dispatched before the oldest is fetched")
    r.add_argument("--device-inputs", action="store_true",
                   help="put the sample's particle arrays on the device once and gather each batch there")
    r.add_argument("--stages", action="store_true", help="time deposit draw / cell response / readout sampling separately")
    r.add_argument("--stage-batches", type=int, default=4)
    r.add_argument("--energy-groups", type=int, default=0, help="sort events by energy and report rates in N groups")
    r.add_argument("--check-out", help="write per-event summaries of the first --check-events events (npz)")
    r.add_argument("--check-events", type=int, default=200)
    r.add_argument("--check-cells", type=int, default=0, help="also store the [P, C] hit arrays of the first N events")
    r.add_argument("--settings", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override Settings fields after the model is built (default: none)")
    r.add_argument("--prng", choices=("threefry2x32", "rbg"),
                   help="JAX random-number generator (default: JAX's default); other streams, not other physics")
    r.add_argument("--trace", help="jax.profiler trace directory (first dtype and batch, four batches)")
    r.add_argument("--cache-dir", help="persistent JAX compilation cache (off by default: cold numbers stay cold)")
    c = sp.add_parser("compare")
    c.add_argument("ref")
    c.add_argument("test")
    c.add_argument("--rtol", type=float, default=1e-6, help="float64 per-event relative tolerance")
    c.add_argument("--rtol32", type=float, default=1e-3, help="float32 per-event relative tolerance")
    c.add_argument("--min-frac", type=float, default=0.95, help="fraction of events within tolerance to pass")
    c.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        if a.in_flight < 1:
            ap.error("--in-flight must be >= 1")
        if a.fetch == "sparse" and a.hit_capacity <= 0:
            ap.error("--fetch sparse needs --hit-capacity > 0")
    return cmd_run(a) if a.cmd == "run" else cmd_compare(a)


if __name__ == "__main__":
    raise SystemExit(main())
