#!/usr/bin/env python3
"""Makes a codec's model directory for the cuda provider (docs/spec/cuda-bundle.md).

usage: cuda_bundle.py --backend dcvcrt|dcvcuf --output DIR SOURCE [SOURCE ...]
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nvcr_artifacts as artifacts  # noqa: E402


def find(name: str, sources: list[Path]) -> Path:
    """The first source that has the file, also programs that are not in a directory normative/ there."""
    for source in sources:
        for path in (source / name, source / Path(name).name):
            if path.is_file():
                return path
    raise SystemExit(f"cuda_bundle.py: no source has {name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collects a codec's exact programs, FP16 pack and tables and writes their manifest. The result "
                    "serves every picture size and every NVIDIA GPU from Ampere on.")
    parser.add_argument("--backend", choices=sorted(artifacts.CUDA_TABLES), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("sources", type=Path, nargs="+", metavar="SOURCE",
                        help="directories with the files: an engine bundle that has them, or the exporters' outputs")
    arguments = parser.parse_args()
    names = sorted(artifacts.cuda_bundle_files(arguments.backend))
    found = {name: find(name, arguments.sources) for name in names}
    # The numerics of its newest program are the bundle's.
    numerics = max(artifacts.load_json(path).get("profile", artifacts.CUDA_NUMERICS[0])
                   for name, path in found.items() if name.endswith(".fxprog.json"))
    native = {name for name in artifacts.NATIVE_PACKS[arguments.backend] if numerics == artifacts.CUDA_NUMERICS[0]
              and any((source / name).is_file() for source in arguments.sources)}
    names = sorted(artifacts.cuda_bundle_files(arguments.backend, numerics) | native)
    found |= {name: find(name, arguments.sources) for name in names if name not in found}
    for name in names:
        if name.endswith(".fxprog.json"):
            data = name.removesuffix(Path(name).name) + artifacts.safe_bundle_name(
                artifacts.load_json(found[name])["data"]["file"], found[name])
            found[data] = find(data, arguments.sources)
    (arguments.output / "normative").mkdir(parents=True, exist_ok=True)
    for name, path in found.items():
        if path.resolve() != (arguments.output / name).resolve():
            shutil.copyfile(path, arguments.output / name)
    model = next(model for model, backend in artifacts.MODEL_BACKENDS.items() if backend == arguments.backend)
    (arguments.output / artifacts.CUDA_MANIFEST).write_text(json.dumps({
        "schema": artifacts.CUDA_SCHEMA,
        "model_profile_id": model,
        "numerics_profile": numerics,
        "shape_profile": "any",
        "files": {name: artifacts.sha256(arguments.output / name) for name in names},
    }, indent=2) + "\n", encoding="utf-8")
    artifacts.validate_cuda_bundle(arguments.output)
    print(f"wrote {arguments.output}")


if __name__ == "__main__":
    try:
        main()
    except artifacts.ValidationError as error:
        raise SystemExit(f"cuda_bundle.py: {error}") from error
