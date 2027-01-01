"""Read-only benchmark integrity guard (MANIFEST.sha256 generator & verifier).

Prevents silent modification of raw datasets, frozen data splits, or benchmark
evaluation scripts during automated research iterations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

DEFAULT_PROTECTED = [
    "configs/sites.json",
    "data/raw",
    "data/splits",
    "eval",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_files(root: Path, targets: List[str]) -> List[Path]:
    found: List[Path] = []
    for rel in targets:
        p = root / rel
        if not p.exists():
            continue
        if p.is_file():
            found.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and not child.name.endswith(".part") and "__pycache__" not in child.parts:
                    found.append(child)
    return sorted(set(found))


def build_manifest(root: Path, manifest_path: Path, targets: List[str]) -> None:
    files = collect_files(root, targets)
    entries: Dict[str, Dict[str, object]] = {}
    for f in files:
        rel = f.relative_to(root).as_posix()
        entries[rel] = {
            "bytes": f.stat().st_size,
            "sha256": sha256_file(f),
        }
    payload = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "protected_roots": targets,
        "file_count": len(entries),
        "files": entries,
    }
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[MANIFEST FROZEN] {len(entries)} files locked in {manifest_path}")


def verify_manifest(root: Path, manifest_path: Path) -> bool:
    if not manifest_path.exists():
        print(f"[INTEGRITY_VIOLATION] Manifest missing: {manifest_path}", file=sys.stderr)
        return False
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = payload.get("files", {})
    violations: List[str] = []

    for rel, meta in expected.items():
        p = root / rel
        if not p.exists():
            violations.append(f"MISSING: {rel}")
            continue
        actual_size = p.stat().st_size
        if actual_size != meta["bytes"]:
            violations.append(f"SIZE_MISMATCH: {rel} (expected {meta['bytes']}, got {actual_size})")
            continue
        actual_hash = sha256_file(p)
        if actual_hash != meta["sha256"]:
            violations.append(f"HASH_MISMATCH: {rel} (expected {meta['sha256'][:12]}, got {actual_hash[:12]})")

    if violations:
        print("[INTEGRITY_VIOLATION] Frozen benchmark boundary was tampered with:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return False

    print(f"[INTEGRITY OK] Verified {len(expected)} frozen files against {manifest_path.name}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Freeze or verify read-only benchmark MANIFEST.sha256")
    parser.add_argument("mode", choices=["freeze", "verify"])
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--manifest", type=Path, default=Path("MANIFEST.sha256"))
    args = parser.parse_args()

    root = args.root.resolve()
    manifest_path = args.manifest if args.manifest.is_absolute() else (root / args.manifest)

    if args.mode == "freeze":
        build_manifest(root, manifest_path, DEFAULT_PROTECTED)
        return 0
    ok = verify_manifest(root, manifest_path)
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
