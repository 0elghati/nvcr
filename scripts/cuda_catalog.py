#!/usr/bin/env python3
"""Writes the catalog of the release engine-assets-cuda (docs/releasing.md).

usage: cuda_catalog.py --output nvcr-engine-catalog.json ARCHIVE [ARCHIVE ...]
"""
import argparse
import json
import tempfile
from pathlib import Path

import nvcr_artifacts as artifacts


def entry(archive: Path) -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="nvcr-cuda-catalog-") as temporary:
        bundle = artifacts.extract_engine_archive(archive, Path(temporary))
        manifest = bundle / artifacts.CUDA_MANIFEST
        if not artifacts.is_cuda_bundle(bundle) or archive.name != f"{artifacts.cuda_archive_stem(manifest)}.tar.gz":
            raise artifacts.ValidationError(f"{archive.name} is not an archive of package_engine_bundle.sh "
                                            "for the cuda provider")
        return {
            "backend": bundle.name,
            "model_profile_id": artifacts.load_json(manifest)["model_profile_id"],
            "filename": archive.name,
            "size_bytes": archive.stat().st_size,
            "sha256": artifacts.sha256(archive),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Writes the catalog of the archives for the cuda provider, one per "
                                                 "codec. It replaces the published one, so name every codec's archive.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("archives", type=Path, nargs="+", metavar="ARCHIVE")
    arguments = parser.parse_args()
    catalog = {"schema": artifacts.CUDA_CATALOG_SCHEMA, "assets": [entry(path) for path in arguments.archives]}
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
