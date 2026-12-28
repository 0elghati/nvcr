#!/usr/bin/env python3
"""Writes the catalog of the release engine-assets-cuda or engine-assets-cuda-edge (docs/releasing.md).

usage: cuda_catalog.py --output nvcr-engine-catalog.json ARCHIVE [ARCHIVE ...]
"""
import argparse
import json
import tempfile
from pathlib import Path

import nvcr_artifacts as artifacts


def entry(archive: Path) -> tuple[dict[str, object], str]:
    """An archive's entry, and the numerics profile that its programs are for."""
    with tempfile.TemporaryDirectory(prefix="nvcr-cuda-catalog-") as temporary:
        bundle = artifacts.extract_engine_archive(archive, Path(temporary))
        manifest = bundle / artifacts.CUDA_MANIFEST
        if not artifacts.is_cuda_bundle(bundle) or archive.name != f"{artifacts.cuda_archive_stem(manifest)}.tar.gz":
            raise artifacts.ValidationError(f"{archive.name} is not an archive of package_engine_bundle.sh "
                                            "for the cuda provider")
        document = artifacts.load_json(manifest)
        return {
            "backend": bundle.name,
            "model_profile_id": document["model_profile_id"],
            "filename": archive.name,
            "size_bytes": archive.stat().st_size,
            "sha256": artifacts.sha256(archive),
        }, document["numerics_profile"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Writes the catalog of the archives for the cuda provider, one per "
                                                 "codec. It replaces the published one, so name every codec's archive.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("archives", type=Path, nargs="+", metavar="ARCHIVE")
    arguments = parser.parse_args()
    entries, numerics = zip(*map(entry, arguments.archives))
    if len(set(numerics)) > 1:
        raise artifacts.ValidationError(f"{artifacts.CUDA_ASSET_RELEASE} holds archives for {artifacts.CUDA_NUMERICS[0]}, "
                                        f"{artifacts.CUDA_EDGE_ASSET_RELEASE} those for {artifacts.CUDA_NUMERICS[1]}: "
                                        "name only one kind")
    catalog = {"schema": artifacts.CUDA_CATALOG_SCHEMA, "assets": list(entries)}
    missing = set(artifacts.CUDA_TABLES) - set(artifacts.validate_cuda_catalog(catalog))
    if missing:
        raise artifacts.ValidationError(f"no archive for {', '.join(sorted(missing))}")
    arguments.output.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {arguments.output}")


if __name__ == "__main__":
    try:
        main()
    except artifacts.ValidationError as error:
        raise SystemExit(f"cuda_catalog.py: {error}") from error
