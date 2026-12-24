#!/usr/bin/env python3
"""Adds files to a TensorRT engine bundle. As a script: the programs of a codec's nvcr.fx.v1 stages.

usage: fx_bundle.py --programs DIR BUNDLE [BUNDLE ...]
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def list_files(bundle: Path, paths) -> None:
    """Lists files of the bundle in engine.sha256 and engine_manifest.json."""
    manifest_path = bundle / "engine_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    files = manifest["files"]
    for path in paths:
        files[path.name] = sha256(path)
    checksum = bundle / manifest["checksum_manifest"]
    checksum.write_text("".join(f"{files[name]}  {name}\n" for name in sorted(files)))
    manifest["checksum_manifest_sha256"] = sha256(checksum)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def add_programs(bundle: Path, programs: Path) -> None:
    """Copies a codec's nvcr.fx.v1 programs and fx_entropy.json into <bundle>/normative. Their digests are part of
    every stream, so the bundle's own list does not need them."""
    normative = bundle / "normative"
    normative.mkdir(exist_ok=True)
    for path in [*programs.glob("*.fxprog.json"), *programs.glob("*.fxw"), programs / "fx_entropy.json"]:
        shutil.copy2(path, normative / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lets engine bundles run nvcr.fx.v1: copies the codec's programs into them.")
    parser.add_argument("--programs", type=Path, required=True, help="output of the codec's export_fx_programs.py")
    parser.add_argument("bundles", type=Path, nargs="+")
    arguments = parser.parse_args()
    for path in arguments.bundles:
        add_programs(path, arguments.programs)
        print(f"added {arguments.programs} to {path}")
