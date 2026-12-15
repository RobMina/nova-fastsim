"""Private-inputs manifest validate/check (no private files)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from novafastsim import inputs

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "setup" / "RELEASE.example.json"


def test_validate_example_manifest():
    man = inputs.load_manifest(EXAMPLE)
    assert man["schema_version"] == 1
    assert man["release"].startswith("inputs-")
    assert len(man["files"]) >= 1


def test_validate_rejects_bad_sha(tmp_path):
    bad = json.loads(EXAMPLE.read_text())
    bad["files"][0]["sha256"] = "not-a-hash"
    with pytest.raises(ValueError, match="sha256"):
        inputs.validate(bad)


def test_check_example_against_empty_root(tmp_path):
    rows = inputs.check(tmp_path, EXAMPLE)
    assert rows
    assert all(r["status"] == "missing" for r in rows)


def test_cli_validate():
    proc = subprocess.run(
        [sys.executable, "-m", "novafastsim.inputs", "validate", str(EXAMPLE)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["ok"] is True


def _manifest(tmp_path, redistribution="approved", **extra):
    src = tmp_path / "src"
    (src / "frame").mkdir(parents=True)
    f = src / "frame" / "frame.json"
    f.write_text('{"frame": 1}\n')
    row = {"path": "frame/frame.json", "size_bytes": f.stat().st_size, "sha256": inputs.digest(f),
           "provenance": "synthetic test file", "redistribution": redistribution, **extra}
    man = tmp_path / "RELEASE.json"
    man.write_text(json.dumps({"schema_version": 1, "release": "inputs-test", "files": [row]}))
    return man, src


@pytest.mark.parametrize("bad, match", [({"redistribution": "public"}, "nova-internal or approved"),
                                        ({"role": " "}, "role"), ({"stub": "yes"}, "stub")])
def test_nova_rules_on_top_of_the_shared_schema(tmp_path, bad, match):
    man, _ = _manifest(tmp_path)
    obj = json.loads(man.read_text())
    obj["files"][0].update(bad)
    with pytest.raises(ValueError, match=match):
        inputs.validate(obj)
    obj = json.loads(man.read_text())
    obj["release"] = " "
    with pytest.raises(ValueError, match="release"):
        inputs.validate(obj)


def test_fetch_dry_run_then_execute(tmp_path):
    man, src = _manifest(tmp_path)
    root = tmp_path / "root"
    root.mkdir()
    assert [r["status"] for r in inputs.fetch(root, man, source_dir=src)] == ["would-fetch"]
    assert not (root / "frame" / "frame.json").exists()
    assert [r["status"] for r in inputs.fetch(root, man, source_dir=src, execute=True)] == ["fetched"]
    assert [r["status"] for r in inputs.check(root, man)] == ["ok"]


def test_fetch_refuses_nova_internal_rows(tmp_path):
    man, src = _manifest(tmp_path, redistribution="nova-internal")
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(ValueError, match="not approved"):
        inputs.fetch(root, man, source_dir=src, execute=True)
    assert not (root / "frame" / "frame.json").exists()
