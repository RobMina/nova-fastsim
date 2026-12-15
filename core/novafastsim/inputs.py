"""Validate, check and fetch a private-inputs release manifest (schema v1). No private files here.

The schema, the path rules, hashing, checking and fetching are ``hepsimlib.library.inputs`` (shared with the other
fast simulations). This module adds the NOvA rules on top: a non-empty release name, ``redistribution`` either
``nova-internal`` or ``approved`` (only approved rows are ever fetched), and the optional ``role`` and ``stub`` fields
that ``site_check`` reads.

    python -m novafastsim.inputs validate MANIFEST.json
    python -m novafastsim.inputs check MANIFEST.json --root ROOT
    python -m novafastsim.inputs fetch MANIFEST.json --root ROOT (--source-dir DIR | --base-url URL) [--execute]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from hepsimlib.library import inputs as _h

relative = _h.relative
under = _h.under
digest = _h.digest
file_status = _h.status

REDISTRIBUTION = ("nova-internal", "approved")


def validate(obj: dict) -> dict:
    """Fail closed on a bad schema-v1 manifest object (the shared rules, then the NOvA ones)."""
    _h.validate(obj)
    if not isinstance(obj.get("release"), str) or not obj["release"].strip():
        raise ValueError("release name required")
    for row in obj["files"]:
        name = row["path"]
        if row["redistribution"] not in REDISTRIBUTION:
            raise ValueError(f"redistribution must be nova-internal or approved: {name}")
        if "role" in row and (not isinstance(row["role"], str) or not row["role"].strip()):
            raise ValueError(f"role must be a nonempty string: {name}")
        if "stub" in row and type(row["stub"]) is not bool:
            raise ValueError(f"stub must be true or false: {name}")
    return obj


def load_manifest(path: Path | str) -> dict:
    return validate(json.loads(Path(path).read_text()))


def check(root: Path | str, manifest_path: Path | str) -> list[dict]:
    """Return per-file status rows against ``root`` (placeholders in RELEASE.example fail as missing)."""
    return _h.check(load_manifest(manifest_path), Path(root))


def fetch(root: Path | str, manifest_path: Path | str, source_dir=None, base_url=None, execute=False) -> list[dict]:
    """Copy the missing approved files of the manifest into ``root`` (a dry run unless ``execute``); see
    ``hepsimlib.library.inputs.fetch``. ``nova-internal`` rows are never fetched: they are checked in place and a
    missing one is reported as ``not-approved``, so a mixed manifest neither aborts half-way nor promises them."""
    man = load_manifest(manifest_path)
    root = Path(root)
    approved = [row for row in man["files"] if row["redistribution"] == "approved"]
    got = iter(_h.fetch({**man, "files": approved}, root, source_dir=source_dir, base_url=base_url,
                        execute=execute))
    rows = []
    for row in man["files"]:
        if row["redistribution"] == "approved":
            rows.append(next(got))
        else:
            state = file_status(root, row)
            rows.append({"path": row["path"], "status": "not-approved" if state == "missing" else state})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m novafastsim.inputs", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("validate", help="validate a manifest JSON (no files on disk)")
    p.add_argument("manifest", type=Path)
    p = sub.add_parser("check", help="check files under a release root against a manifest")
    p.add_argument("manifest", type=Path)
    p.add_argument("--root", type=Path, required=True)
    p = sub.add_parser("fetch", help="copy missing approved files into a release root (dry run unless --execute)")
    p.add_argument("manifest", type=Path)
    p.add_argument("--root", type=Path, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--source-dir", type=Path)
    g.add_argument("--base-url")
    p.add_argument("--execute", action="store_true")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "validate":
            man = load_manifest(args.manifest)
            print(json.dumps({"ok": True, "release": man["release"], "n_files": len(man["files"])}, indent=1))
            return 0
        if args.cmd == "check":
            rows = check(args.root, args.manifest)
        else:
            rows = fetch(args.root, args.manifest, args.source_dir, args.base_url, args.execute)
    except (ValueError, OSError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps(rows, indent=1))
    good = ("ok",) if args.cmd == "check" else ("ok", "fetched", "would-fetch")
    return 0 if all(r["status"] in good for r in rows) else 1

if __name__ == "__main__":
    sys.exit(main())
