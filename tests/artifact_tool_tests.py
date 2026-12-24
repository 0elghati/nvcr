#!/usr/bin/env python3
"""Dependency-free contract tests for NVCR artifact and profile validation."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts/backends"))

import fx_bundle  # noqa: E402
import nvcr_artifacts as artifacts  # noqa: E402


def write_bytes(path: Path, payload: bytes) -> str:
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, value: object) -> str:
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    return write_bytes(path, payload)


def hashed_entry(root: Path, name: str) -> dict[str, str]:
    return {"file": name, "sha256": artifacts.sha256(root / name)}


def model_manifest(
    root: Path,
    frame: str,
    checkpoint_file: str,
    checkpoint_sha256: str,
    graph: tuple[str, ...],
    assets: tuple[str, str],
) -> dict[str, object]:
    return {
        "format": 2,
        "schema": "nvcr.model-manifest.v2",
        "model_profile_id": "dcvcrt-cvpr2025",
        "exporter": "nvcr-export-v2",
        "codec": "DCVC-RT",
        "frame_type": frame,
        "reference_commit": artifacts.PINNED_COMMIT,
        "checkpoint_file": checkpoint_file,
        "checkpoint_sha256": checkpoint_sha256,
        "precision": "fp16",
        "graphs": [hashed_entry(root, name) for name in graph],
        "assets": [hashed_entry(root, name) for name in assets],
    }


def expect_invalid(operation: object, message: str) -> None:
    try:
        operation()  # type: ignore[operator]
    except artifacts.ValidationError:
        return
    raise AssertionError(message)


def check_engine_package(root: Path) -> None:
    output = root / "dist"
    subprocess.run(
        ["bash", str(REPOSITORY_ROOT / "scripts/package_engine_bundle.sh"),
         "--engine-dir", str(root), "--output-dir", str(output)],
        check=True,
    )
    archives = list(output.glob("*.tar.gz"))
    assert len(archives) == 1
    archive = archives[0]
    assert archive.with_name(archive.name + ".sha256").read_text().split()[0] == artifacts.sha256(archive)
    with tarfile.open(archive) as package:
        prefix = archive.name.removesuffix(".tar.gz") + "/"
        files = {entry.name.removeprefix(prefix): package.extractfile(entry).read()
                 for entry in package.getmembers() if entry.isfile()}
    for name in ("LICENSE", "third_party/dcvc_rt/LICENSE.MIT", "third_party/dcvc_rt/NOTICE.txt"):
        assert files["dcvcrt/" + name] == (REPOSITORY_ROOT / name).read_bytes(), name
    for name in ("engine_manifest.json", "engine.sha256") + artifacts.REQUIRED_PLANS + artifacts.RUNTIME_ASSETS:
        assert files["dcvcrt/" + name] == (root / name).read_bytes(), name
    recorded = set()
    for line in files["ENGINE-ASSET-MANIFEST.sha256"].decode().splitlines():
        digest, name = line.split(maxsplit=1)
        name = name.removeprefix("*").removeprefix("./")
        recorded.add(name)
        assert hashlib.sha256(files[name]).hexdigest() == digest, name
    assert recorded == files.keys() - {"ENGINE-ASSET-MANIFEST.sha256"}


def main() -> int:
    artifacts.load_profile(
        REPOSITORY_ROOT / "configs/models/dcvcrt-cvpr2025.json",
        "nvcr.model-profile.v1",
    )
    for profile in artifacts.ENGINE_PROFILES:
        loaded = artifacts.load_profile(
            REPOSITORY_ROOT / "configs/engine-profiles" / f"{profile}.json",
            "nvcr.engine-profile.v1",
        )
        assert loaded["id"] == profile
    for target in ("rtx4070-ubuntu2404.json", "orin-nano-l4t3647.json"):
        artifacts.load_profile(
            REPOSITORY_ROOT / "configs/targets" / target,
            "nvcr.target-profile.v1",
        )

    with tempfile.TemporaryDirectory(prefix="nvcr-artifacts-") as temporary:
        root = Path(temporary)
        for name in ("i_entropy.bin", "i_quant.bin", "p_entropy.bin", "p_quant.bin"):
            write_bytes(root / name, f"fixture:{name}".encode())
        for name in artifacts.MODEL_GRAPHS["i_frame_manifest.json"]:
            write_bytes(root / name, f"fixture:{name}".encode())
        for name in artifacts.MODEL_GRAPHS["p_frame_manifest.json"]:
            write_bytes(root / name, f"fixture:{name}".encode())
        image_hash, image_name = artifacts.EXPECTED_CHECKPOINTS["i_frame_manifest.json"]
        video_hash, video_name = artifacts.EXPECTED_CHECKPOINTS["p_frame_manifest.json"]
        i_manifest = model_manifest(
            root,
            "I",
            image_name,
            image_hash,
            artifacts.MODEL_GRAPHS["i_frame_manifest.json"],
            ("i_entropy.bin", "i_quant.bin"),
        )
        p_manifest = model_manifest(
            root,
            "P",
            video_name,
            video_hash,
            artifacts.MODEL_GRAPHS["p_frame_manifest.json"],
            ("p_entropy.bin", "p_quant.bin"),
        )
        write_json(root / "i_frame_manifest.json", i_manifest)
        write_json(root / "p_frame_manifest.json", p_manifest)
        artifacts.validate_model_manifests(root, require_graphs=True)

        # A duplicate entry must not be able to hide a missing required asset.
        malformed = dict(i_manifest)
        malformed["assets"] = [hashed_entry(root, "i_entropy.bin")] * 2
        write_json(root / "i_frame_manifest.json", malformed)
        expect_invalid(
            lambda: artifacts.validate_model_manifests(root, require_graphs=True),
            "duplicate or missing model assets were accepted",
        )
        write_json(root / "i_frame_manifest.json", i_manifest)

        # nvcr.fx.v1's optional P graphs are accepted next to the required ones.
        optional = artifacts.OPTIONAL_MODEL_GRAPHS["p_frame_manifest.json"]
        for name in optional:
            write_bytes(root / name, f"fixture:{name}".encode())
        with_optional = dict(p_manifest)
        with_optional["graphs"] = p_manifest["graphs"] + [hashed_entry(root, name) for name in optional]
        write_json(root / "p_frame_manifest.json", with_optional)
        artifacts.validate_model_manifests(root, require_graphs=True)
        write_json(root / "p_frame_manifest.json", p_manifest)

        portable = dict(i_manifest)
        portable["checkpoint_file"] = "/host/checkpoints/cvpr2025_image.pth.tar"
        write_json(root / "i_frame_manifest.json", portable)
        expect_invalid(
            lambda: artifacts.validate_model_manifests(root, require_graphs=True),
            "absolute checkpoint path was accepted",
        )
        write_json(root / "i_frame_manifest.json", i_manifest)

        for plan in artifacts.REQUIRED_PLANS:
            write_bytes(root / plan, f"fixture:{plan}".encode())
        checksums = {
            name: artifacts.sha256(root / name)
            for name in artifacts.REQUIRED_PLANS + artifacts.RUNTIME_ASSETS
        }
        checksum_payload = "".join(
            f"{checksums[name]}  {name}\n" for name in sorted(checksums)
        ).encode()
        write_bytes(root / "engine.sha256", checksum_payload)
        engine_manifest = {
            "format": 2,
            "schema": "nvcr.engine-bundle.v2",
            "kind": "nvcr-tensorrt-engine-bundle",
            "model_profile_id": "dcvcrt-cvpr2025",
            "target_profile_id": "test-target",
            "engine_profile_id": "qcif",
            "model_profile_sha256": checksums["i_frame_manifest.json"],
            "engine_profile_sha256": checksums["p_frame_manifest.json"],
            "target_profile_sha256": "0" * 64,
            "precision": "fp16",
            "optimization_point": "qcif",
            "visible_dimensions": {
                "minimum": [64, 64],
                "optimum": [176, 144],
                "maximum": [176, 144],
            },
            "workspace_mib": 512,
            "builder_optimization_level": 1,
            "cuda_runtime_version": 12060,
            "tensorrt_version_major": 10,
            "tensorrt_version_minor": 7,
            "tensorrt_version_patch": 0,
            "device_name": "test-device",
            "compute_capability_major": 8,
            "compute_capability_minor": 9,
            "multiprocessor_count": 46,
            "i_model_manifest_sha256": checksums["i_frame_manifest.json"],
            "p_model_manifest_sha256": checksums["p_frame_manifest.json"],
            "checksum_manifest": "engine.sha256",
            "checksum_manifest_sha256": artifacts.sha256(root / "engine.sha256"),
            "files": checksums,
        }
        write_json(root / "engine_manifest.json", engine_manifest)
        validated = artifacts.validate_engine_bundle(root)
        assert validated["model_profile_id"] == "dcvcrt-cvpr2025"
        assert artifacts.inspect_bundle(root)["file_count"] == 20
        check_engine_package(root)

        # FP16 programs may sit next to the plans they replace; other files may not.
        plain = (root / "engine.sha256").read_bytes()
        for name, accepted in (("dcvcrt.fp16", True), ("other.fp16", False)):
            write_bytes(root / name, b"programs")
            fx_bundle.list_files(root, [root / name])
            if accepted:
                assert artifacts.inspect_bundle(root)["file_count"] == 21
                artifacts.validate_engine_bundle(root)
            else:
                expect_invalid(lambda: artifacts.validate_engine_bundle(root), "an unknown file was accepted")
            write_bytes(root / "engine.sha256", plain)
            write_json(root / "engine_manifest.json", engine_manifest)

        bad_profile_digest = dict(engine_manifest)
        bad_profile_digest["target_profile_sha256"] = "z" * 64
        write_json(root / "engine_manifest.json", bad_profile_digest)
        expect_invalid(
            lambda: artifacts.validate_engine_bundle(root),
            "invalid profile digest was accepted",
        )
        write_json(root / "engine_manifest.json", engine_manifest)

        fixed_without_contract = dict(engine_manifest)
        fixed_without_contract["engine_profile_id"] = "360p"
        fixed_without_contract["optimization_point"] = "360p"
        fixed_without_contract["visible_dimensions"] = {
            "minimum": [640, 360],
            "optimum": [640, 360],
            "maximum": [640, 360],
        }
        write_json(root / "engine_manifest.json", fixed_without_contract)
        expect_invalid(
            lambda: artifacts.validate_engine_bundle(root),
            "fixed bundle without an explicit fixed-shape contract was accepted",
        )
        fixed_contract = dict(fixed_without_contract)
        fixed_contract["shape_profile"] = "fixed"
        write_json(root / "engine_manifest.json", fixed_contract)
        assert artifacts.validate_engine_bundle(root)["shape_profile"] == "fixed"
        write_json(root / "engine_manifest.json", engine_manifest)

        legacy_manifest = dict(engine_manifest)
        legacy_manifest["engine_profile_id"] = "qcif-fp16"
        write_json(root / "engine_manifest.json", legacy_manifest)
        assert artifacts.validate_engine_bundle(root)["engine_profile_id"] == "qcif-fp16"
        write_json(root / "engine_manifest.json", engine_manifest)

        write_bytes(root / artifacts.REQUIRED_PLANS[0], b"modified")
        expect_invalid(
            lambda: artifacts.validate_engine_bundle(root),
            "modified engine was accepted",
        )

    print("NVCR artifact/profile validation tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
