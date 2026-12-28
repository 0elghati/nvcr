#!/usr/bin/env python3
"""Focused rolling engine catalog, detection, and installation tests."""

from __future__ import annotations

import importlib.util
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from urllib.error import HTTPError

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))
import cuda_catalog  # noqa: E402
import nvcr_artifacts as artifacts  # noqa: E402
import nvcr_device as device  # noqa: E402

helper_spec = importlib.util.spec_from_file_location(
    "download_engine_release_assets",
    REPOSITORY_ROOT / "scripts/ci/download_engine_release_assets.py",
)
assert helper_spec and helper_spec.loader
catalog_helper = importlib.util.module_from_spec(helper_spec)
sys.modules[helper_spec.name] = catalog_helper
helper_spec.loader.exec_module(catalog_helper)


def identity() -> dict[str, object]:
    return {
        "operating_system": "linux",
        "architecture": "x86_64",
        "device_id": 0,
        "device_name": "NVIDIA GeForce RTX 4070",
        "compute_capability_major": 8,
        "compute_capability_minor": 9,
        "multiprocessor_count": 46,
        "cuda_runtime_version": 12060,
        "tensorrt_version_major": 10,
        "tensorrt_version_minor": 7,
        "tensorrt_version_patch": 0,
    }


def entry(profile: str, *, target: str = "rtx4070-ubuntu2404") -> dict[str, object]:
    values = identity()
    values.pop("device_id")
    return {
        "backend": "dcvcrt",
        "model_profile_id": "dcvcrt-cvpr2025",
        "target_profile_id": target,
        "profile": profile,
        "precision": "fp16",
        "filename": artifacts.expected_asset_filename(target, "dcvcrt-cvpr2025", profile),
        "size_bytes": 123,
        "sha256": "a" * 64,
        **values,
    }


def write_cuda_bundle(root: Path, numerics: str = "nvcr.fx.v1") -> None:
    """A small DCVC-UF directory for the cuda provider with the real file set."""
    (root / "normative").mkdir(parents=True)
    names = artifacts.cuda_bundle_files("dcvcuf", numerics)
    for name in names:
        (root / name).write_text(name)
        if name.endswith(".fxprog.json"):
            data = root / name.replace(".fxprog.json", ".fxw")
            data.write_text(name)
            (root / name).write_text(json.dumps(
                {"profile": numerics, "data": {"file": data.name, "sha256": artifacts.sha256(data)}}))
    (root / artifacts.CUDA_MANIFEST).write_text(json.dumps({
        "schema": artifacts.CUDA_SCHEMA, "model_profile_id": "dcvcuf-cvpr2026-hts",
        "numerics_profile": numerics, "shape_profile": "any",
        "files": {name: artifacts.sha256(root / name) for name in names},
    }))


class CudaInstallTests(unittest.TestCase):
    """The cuda provider's model files: packed, listed in their own catalog, and installed."""

    @classmethod
    def setUpClass(cls) -> None:
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.archives = {}
        for name, numerics in (("dcvcuf", "nvcr.fx.v1"), ("dcvcuf-edge", "nvcr.fx.v2")):
            write_cuda_bundle(cls.root / name / "bundle", numerics)
            subprocess.run(
                ["bash", str(REPOSITORY_ROOT / "scripts/package_engine_bundle.sh"),
                 "--engine-dir", str(cls.root / name / "bundle"), "--output-dir", str(cls.root / name)],
                check=True, stdout=subprocess.DEVNULL)
            (cls.archives[name],) = (cls.root / name).glob("nvcr-cuda-dcvcuf-cvpr2026-hts-*.tar.gz")

    def install(self, *arguments: str, backend: str = "dcvcuf", archive: str = "", engines: Path | None = None,
                gpu: dict[str, object] | None = None, **changes: object) -> Path:
        """Runs the install command against a release with the archive of this name; returns the engine root."""
        engines = engines or Path(tempfile.mkdtemp(dir=self.root))
        packed = self.archives[archive or backend]
        catalog = {"schema": artifacts.CUDA_CATALOG_SCHEMA, "assets": [
            {"backend": "later-codec"}, {**cuda_catalog.entry(packed)[0], **changes}]}
        release = {"assets": [{"name": name, "browser_download_url": name}
                              for name in (artifacts.CATALOG_FILENAME, packed.name)]}

        def download(url: str, path: Path) -> None:
            if url == packed.name:
                shutil.copyfile(packed, path)
            else:
                path.write_text(json.dumps(catalog), encoding="utf-8")

        found = {key: value for key, value in (gpu or identity()).items()
                 if key.startswith(("device_name", "compute", "multi"))}
        with mock.patch.object(device.platform, "system", return_value="Linux"), mock.patch.object(
            device, "query_device_with_nvidia_smi", return_value=found
        ), mock.patch.object(device, "query_device_with_cudart", return_value={}), mock.patch.object(
            device, "query_device_with_cuda_driver", return_value={}
        ), mock.patch.object(device, "query_cuda_runtime_version", return_value=None), mock.patch.object(
            device, "query_tensorrt_version", return_value=None
        ), mock.patch.object(artifacts, "github_request_json", return_value=release) as request, mock.patch.object(
            artifacts, "download_file", side_effect=download
        ):
            artifacts.install_command(["--backend", backend, "--engine-root", str(engines), *arguments])
        self.assertTrue(request.call_args.args[0].endswith(
            "/releases/tags/engine-assets-cuda" + ("-edge" if backend.endswith("-edge") else "")))
        return engines

    def test_it_installs_without_cuda_and_tensorrt(self) -> None:
        engines = self.install("--provider", "cuda")
        installed = engines / "profiles/dcvcuf/any"
        self.assertEqual(artifacts.validate_bundle(installed)["shape_profile"], "any")
        for name in ("LICENSE", "third_party/dcvcuf_rans/LICENSE.txt", "third_party/dcvcuf_rans/NOTICE.txt"):
            self.assertTrue((installed / name).is_file(), name)
        with mock.patch.object(artifacts, "DEFAULT_PROVIDER", "cuda"):  # as in a package without TensorRT
            self.install()

    def test_a_damaged_directory_is_replaced(self) -> None:
        engines = self.install("--provider", "cuda")
        (engines / "profiles/dcvcuf/any/tables.bin").write_text("damaged")
        self.install("--provider", "cuda", engines=engines)
        artifacts.validate_bundle(engines / "profiles/dcvcuf/any")

    def test_what_it_refuses(self) -> None:
        cuda = ("--provider", "cuda")
        for message, arguments, changes in (
            ("serve every resolution", (*cuda, "--profile", "qcif"), {}),
            ("does not run mlvc", (*cuda, "--backend", "mlvc"), {}),
            ("no dcvcrt model files are published", (*cuda, "--backend", "dcvcrt"), {}),
            ("SM 8.0.*or newer, not .*SM 7.5", cuda,
             {"gpu": {**identity(), "compute_capability_major": 7, "compute_capability_minor": 5}}),
            ("could not detect GPU", cuda, {"gpu": {"device_id": 0}}),
            ("SHA-256 mismatch", cuda, {"sha256": "0" * 64}),
            ("size mismatch", cuda, {"size_bytes": 1}),
            ("invalid or repeated entry", cuda, {"filename": "../other.tar.gz"}),
            ("invalid or repeated entry", cuda, {"model_profile_id": "dcvcrt-cvpr2025"}),
        ):
            with self.subTest(message), self.assertRaisesRegex(artifacts.ValidationError, message):
                self.install(*arguments, **changes)

    def test_edge_models_go_next_to_the_normal_ones(self) -> None:
        normal, edge = "profiles/dcvcuf/any", "profiles/dcvcuf/edge"
        for order in (("dcvcuf", "dcvcuf-edge"), ("dcvcuf-edge", "dcvcuf")):
            with self.subTest(order):
                engines = self.install("--provider", "cuda", backend=order[0])
                first = engines / (normal if order[0] == "dcvcuf" else edge)
                before = first.resolve()
                self.install("--provider", "cuda", backend=order[1], engines=engines)
                self.assertEqual(first.resolve(), before)
                self.assertEqual(artifacts.validate_bundle(engines / normal)["numerics_profile"], "nvcr.fx.v1")
                self.assertEqual(artifacts.validate_bundle(engines / edge)["numerics_profile"], "nvcr.fx.v2")

    def test_edge_models_it_refuses(self) -> None:
        cuda = ("--provider", "cuda")
        for message, arguments, options in (
            ("is for nvcr.fx.v1, but dcvcuf-edge needs nvcr.fx.v2", cuda, {"backend": "dcvcuf-edge", "archive": "dcvcuf"}),
            ("is for nvcr.fx.v2, but dcvcuf needs nvcr.fx.v1", cuda, {"archive": "dcvcuf-edge"}),
            ("no dcvcrt-edge model files are published", cuda, {"backend": "dcvcrt-edge", "archive": "dcvcuf-edge"}),
            ("dcvcuf-edge runs with the cuda provider", ("--provider", "tensorrt"), {"backend": "dcvcuf-edge"}),
            ("unsupported backend: mlvc-edge", cuda, {"backend": "mlvc-edge", "archive": "dcvcuf-edge"}),
            ("serve every resolution", (*cuda, "--profile", "qcif"), {"backend": "dcvcuf-edge"}),
        ):
            engines = Path(tempfile.mkdtemp(dir=self.root))
            with self.subTest(message), self.assertRaisesRegex(artifacts.ValidationError, message):
                self.install(*arguments, engines=engines, **options)
            self.assertEqual(list(engines.iterdir()), [])

    def test_it_says_that_no_edge_models_are_published(self) -> None:
        for backend, code, message in (("dcvcuf-edge", 404, "no edge models are published yet"),
                                       ("dcvcrt-edge", 404, "no edge models are published yet"),
                                       ("dcvcuf-edge", 500, "cannot download"), ("dcvcuf", 404, "cannot download")):
            error = HTTPError("https://api.github.com", code, "no", None, None)
            with self.subTest(backend=backend, code=code), mock.patch.object(
                    artifacts, "detect_device_identity", return_value=identity()), mock.patch.object(
                    artifacts, "urlopen", side_effect=error), self.assertRaisesRegex(artifacts.ValidationError, message):
                artifacts.install_command(["--backend", backend, "--provider", "cuda", "--engine-root", str(self.root / "none")])

    def test_its_catalog_is_not_an_engine_catalog(self) -> None:
        document = {"schema": artifacts.CUDA_CATALOG_SCHEMA, "assets": [cuda_catalog.entry(self.archives["dcvcuf"])[0]]}
        with self.assertRaisesRegex(artifacts.ValidationError, "must use schema"):
            artifacts.validate_catalog(document)
        with self.assertRaisesRegex(artifacts.ValidationError, "must use schema"):
            artifacts.validate_cuda_catalog({"schema": artifacts.CATALOG_SCHEMA, "assets": []})

    def test_the_catalog_names_every_codec(self) -> None:
        arguments = ["cuda_catalog.py", "--output", str(self.root / "catalog.json")]
        for archives, message in ((["dcvcuf"], "no archive for dcvcrt"), (["dcvcuf-edge"], "no archive for dcvcrt"),
                                  (["dcvcuf", "dcvcuf-edge"], "name only one kind")):
            with self.subTest(archives), mock.patch.object(
                    sys, "argv", [*arguments, *(str(self.archives[name]) for name in archives)]), self.assertRaisesRegex(
                    artifacts.ValidationError, message):
                cuda_catalog.main()


class DeviceTests(unittest.TestCase):
    def test_architecture_aliases(self) -> None:
        self.assertEqual(device.normalize_architecture("amd64"), "x86_64")
        self.assertEqual(device.normalize_architecture("arm64"), "aarch64")
        with self.assertRaises(device.DeviceDetectionError):
            device.normalize_architecture("riscv64")

    def test_nvidia_smi_device_selection(self) -> None:
        with mock.patch.object(device.shutil, "which", return_value="/usr/bin/nvidia-smi"), mock.patch.object(
            device.subprocess,
            "check_output",
            return_value="NVIDIA GeForce RTX 4070, 8.9\n",
        ) as query:
            detected = device.query_device_with_nvidia_smi(2)
        self.assertEqual(detected["compute_capability_major"], 8)
        self.assertIn("--id=2", query.call_args.args[0])

    def test_cudart_fallback(self) -> None:
        fallback = {
            "device_name": "Orin",
            "compute_capability_major": 8,
            "compute_capability_minor": 7,
            "multiprocessor_count": 8,
        }
        with mock.patch.object(device.platform, "system", return_value="Linux"), mock.patch.object(
            device, "normalize_architecture", return_value="aarch64"
        ), mock.patch.object(device, "query_device_with_nvidia_smi", return_value={}), mock.patch.object(
            device, "query_device_with_cudart", return_value=fallback
        ), mock.patch.object(
            device, "query_device_with_cuda_driver", return_value={}
        ), mock.patch.object(device, "query_cuda_runtime_version", return_value=12060), mock.patch.object(
            device, "query_tensorrt_version", return_value=(10, 3, 0)
        ):
            detected = device.detect_device_identity(0)
        self.assertEqual(detected["device_name"], "Orin")
        self.assertEqual(detected["architecture"], "aarch64")


class CatalogTests(unittest.TestCase):
    def test_profile_arguments_accept_multiple_values_and_repetition(self) -> None:
        self.assertEqual(
            artifacts.flatten_profile_arguments([["360p", "720p"], ["1080p"]]),
            ["360p", "720p", "1080p"],
        )

    def test_install_command_forwards_multiple_profiles(self) -> None:
        release = {
            "assets": [
                {
                    "name": artifacts.CATALOG_FILENAME,
                    "browser_download_url": "https://example.invalid/catalog",
                }
            ]
        }

        def fake_download(_url: str, path: Path) -> None:
            path.write_text(
                json.dumps({"schema": artifacts.CATALOG_SCHEMA, "assets": []}),
                encoding="utf-8",
            )

        with mock.patch.object(
            artifacts, "github_request_json", return_value=release
        ), mock.patch.object(
            artifacts, "download_file", side_effect=fake_download
        ), mock.patch.object(
            artifacts, "detect_device_identity", return_value=identity()
        ), mock.patch.object(
            artifacts, "install_catalog_assets", return_value=[]
        ) as install:
            result = artifacts.install_command(
                [
                    "--repo",
                    "example/public",
                    "--profile",
                    "360p",
                    "720p",
                    "--profile",
                    "1080p",
                ]
            )

        self.assertEqual(result, 0)
        self.assertEqual(install.call_args.kwargs["requested_profiles"], ["360p", "720p", "1080p"])

    def test_public_release_download_uses_browser_url(self) -> None:
        release = {
            "assets": [
                {
                    "name": artifacts.CATALOG_FILENAME,
                    "browser_download_url": (
                        "https://github.com/example/public/releases/download/"
                        "engine-assets/catalog"
                    ),
                }
            ]
        }
        catalog = {"schema": artifacts.CATALOG_SCHEMA, "assets": []}

        def fake_download(url: str, path: Path) -> None:
            self.assertEqual(
                url,
                "https://github.com/example/public/releases/download/engine-assets/catalog",
            )
            path.write_text(json.dumps(catalog), encoding="utf-8")

        with mock.patch.object(
            artifacts, "github_request_json", return_value=release
        ), mock.patch.object(
            artifacts, "download_file", side_effect=fake_download
        ), mock.patch.object(
            artifacts, "detect_device_identity", return_value=identity()
        ), mock.patch.object(
            artifacts, "install_catalog_assets", return_value=[]
        ):
            result = artifacts.install_command(["--repo", "example/public"])
        self.assertEqual(result, 0)

    def test_catalog_schema_and_exact_match(self) -> None:
        document = {"schema": artifacts.CATALOG_SCHEMA, "assets": [entry("720p")]}
        validated = artifacts.validate_catalog(document)
        self.assertTrue(artifacts.catalog_entry_matches(validated[0], identity()))
        wrong = identity()
        wrong["tensorrt_version_patch"] = 1
        self.assertFalse(artifacts.catalog_entry_matches(validated[0], wrong))

    def test_desktop_catalog_allows_newer_cuda_runtime_within_major(self) -> None:
        candidate = entry("720p")
        newer_runtime = identity()
        newer_runtime["cuda_runtime_version"] = 12080
        self.assertTrue(artifacts.catalog_entry_matches(candidate, newer_runtime))

        older_runtime = identity()
        older_runtime["cuda_runtime_version"] = 12050
        self.assertFalse(artifacts.catalog_entry_matches(candidate, older_runtime))

        next_major = identity()
        next_major["cuda_runtime_version"] = 13000
        self.assertFalse(artifacts.catalog_entry_matches(candidate, next_major))

    def test_jetson_catalog_keeps_exact_cuda_runtime_match(self) -> None:
        candidate = entry("720p", target="orin-nano-l4t3647")
        candidate.update(architecture="aarch64", cuda_runtime_version=12060)
        detected = identity()
        detected.update(architecture="aarch64", cuda_runtime_version=12080)
        self.assertFalse(artifacts.catalog_entry_matches(candidate, detected))

    def test_catalog_ranks_exact_before_hardware_compatible_entries(self) -> None:
        exact = entry("720p")
        same_cc = entry("720p", target="ada-sm89")
        same_cc.update(
            hardware_compatibility="same_compute_capability",
            device_name="Ada compatibility build host",
            multiprocessor_count=128,
            filename=artifacts.expected_asset_filename(
                "ada-sm89",
                "dcvcrt-cvpr2025",
                "720p",
                "same_compute_capability",
                "x86_64",
                8,
                9,
            ),
        )
        broad = entry("720p", target="ampere-plus")
        broad.update(
            hardware_compatibility="ampere_plus",
            device_name="Ampere compatibility build host",
            compute_capability_minor=0,
            multiprocessor_count=108,
            filename=artifacts.expected_asset_filename(
                "ampere-plus", "dcvcrt-cvpr2025", "720p", "ampere_plus"
            ),
        )
        validated = artifacts.validate_catalog(
            {"schema": artifacts.CATALOG_SCHEMA, "assets": [broad, same_cc, exact]}
        )
        self.assertEqual(
            [artifacts.catalog_entry_match_rank(item, identity()) for item in validated],
            [2, 1, 0],
        )

    def test_catalog_rejects_hardware_compatible_jetson_entry(self) -> None:
        candidate = entry("720p", target="orin-family")
        candidate.update(
            architecture="aarch64",
            hardware_compatibility="ampere_plus",
            filename=artifacts.expected_asset_filename(
                "orin-family", "dcvcrt-cvpr2025", "720p", "ampere_plus"
            ),
        )
        with self.assertRaisesRegex(artifacts.ValidationError, "Jetson/AArch64"):
            artifacts.validate_catalog(
                {"schema": artifacts.CATALOG_SCHEMA, "assets": [candidate]}
            )

    def test_catalog_rejects_duplicate_compatibility_filename(self) -> None:
        first = entry("720p", target="ada-sm89-a")
        first.update(
            hardware_compatibility="same_compute_capability",
            filename=artifacts.expected_asset_filename(
                "ada-sm89-a",
                "dcvcrt-cvpr2025",
                "720p",
                "same_compute_capability",
                "x86_64",
                8,
                9,
            ),
        )
        second = dict(first)
        second["target_profile_id"] = "ada-sm89-b"
        with self.assertRaisesRegex(artifacts.ValidationError, "duplicate catalog filename"):
            artifacts.validate_catalog(
                {"schema": artifacts.CATALOG_SCHEMA, "assets": [first, second]}
            )

    def test_catalog_selects_best_rank_per_profile(self) -> None:
        payload = b"catalog asset"
        digest = hashlib.sha256(payload).hexdigest()
        same_cc = entry("720p", target="ada-sm89")
        same_cc.update(
            hardware_compatibility="same_compute_capability",
            device_name="Ada compatibility build host",
            multiprocessor_count=128,
            filename=artifacts.expected_asset_filename(
                "ada-sm89",
                "dcvcrt-cvpr2025",
                "720p",
                "same_compute_capability",
                "x86_64",
                8,
                9,
            ),
            size_bytes=len(payload),
            sha256=digest,
        )
        broad = entry("720p", target="ampere-plus")
        broad.update(
            hardware_compatibility="ampere_plus",
            device_name="Ampere compatibility build host",
            compute_capability_minor=0,
            multiprocessor_count=108,
            filename=artifacts.expected_asset_filename(
                "ampere-plus", "dcvcrt-cvpr2025", "720p", "ampere_plus"
            ),
            size_bytes=len(payload),
            sha256=digest,
        )

        def fake_extract(archive: Path, root: Path) -> Path:
            candidate = same_cc if archive.name == same_cc["filename"] else broad
            bundle = root / "bundle"
            bundle.mkdir(parents=True)
            manifest = {
                "target_profile_id": candidate["target_profile_id"],
                "model_profile_id": candidate["model_profile_id"],
                "engine_profile_id": candidate["profile"],
                "hardware_compatibility": candidate["hardware_compatibility"],
                **{
                    field: candidate[field]
                    for field in (
                        "device_name",
                        "compute_capability_major",
                        "compute_capability_minor",
                        "multiprocessor_count",
                        "cuda_runtime_version",
                        "tensorrt_version_major",
                        "tensorrt_version_minor",
                        "tensorrt_version_patch",
                        "precision",
                    )
                },
            }
            (bundle / "engine_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            (bundle / "LICENSE").write_text("NVCR MIT\n", encoding="utf-8")
            notice_dir = bundle / "third_party" / "dcvc_rt"
            notice_dir.mkdir(parents=True)
            (notice_dir / "LICENSE.MIT").write_text("DCVC MIT\n", encoding="utf-8")
            (notice_dir / "NOTICE.txt").write_text("DCVC notice\n", encoding="utf-8")
            return bundle

        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(
            artifacts,
            "download_file",
            side_effect=lambda _url, path: path.write_bytes(payload),
        ) as download, mock.patch.object(
            artifacts, "extract_engine_archive", side_effect=fake_extract
        ), mock.patch.object(
            artifacts, "validate_engine_bundle", return_value={}
        ), mock.patch.object(artifacts, "atomic_symlink"):
            installed = artifacts.install_catalog_assets(
                [broad, same_cc],
                {
                    str(same_cc["filename"]): "https://example.invalid/same-cc",
                    str(broad["filename"]): "https://example.invalid/ampere-plus",
                },
                identity(),
                backend="dcvcrt",
                requested_profiles=["720p"],
                engine_root=Path(temporary),
            )
            installed_bundle = (
                Path(temporary)
                / "bundles"
                / "dcvcrt"
                / str(same_cc["target_profile_id"])
                / "720p"
                / str(same_cc["sha256"])
            )
            for relative in (
                "LICENSE",
                "third_party/dcvc_rt/LICENSE.MIT",
                "third_party/dcvc_rt/NOTICE.txt",
            ):
                self.assertTrue((installed_bundle / relative).is_file(), relative)
        self.assertEqual(installed, ["720p"])
        self.assertEqual(download.call_count, 1)
        self.assertEqual(Path(download.call_args.args[1]).name, same_cc["filename"])

    def test_catalog_rejects_legacy_public_name_and_duplicates(self) -> None:
        legacy = entry("720p")
        legacy["profile"] = "720p-fp16"
        with self.assertRaises(artifacts.ValidationError):
            artifacts.validate_catalog({"schema": artifacts.CATALOG_SCHEMA, "assets": [legacy]})
        duplicate = entry("720p")
        with self.assertRaises(artifacts.ValidationError):
            artifacts.validate_catalog(
                {"schema": artifacts.CATALOG_SCHEMA, "assets": [duplicate, dict(duplicate)]}
            )

    def test_catalog_merge_requires_complete_new_target(self) -> None:
        with self.assertRaises(SystemExit):
            catalog_helper.merge_catalog([], [entry("720p")])
        complete = [entry(profile) for profile in artifacts.ENGINE_PROFILES]
        merged = catalog_helper.merge_catalog([], complete)
        self.assertEqual(len(merged), len(artifacts.ENGINE_PROFILES))
        updated = entry("720p")
        updated["sha256"] = "b" * 64
        merged = catalog_helper.merge_catalog(merged, [updated])
        selected = [item for item in merged if item["profile"] == "720p"]
        self.assertEqual(selected[0]["sha256"], "b" * 64)

    def test_no_match_and_ambiguous_match(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(
                artifacts.ValidationError, r"TensorRT 10\.7\.0 CUDA runtime 12060"
            ):
                artifacts.install_catalog_assets(
                    [entry("720p")],
                    {},
                    {**identity(), "device_name": "Different GPU"},
                    backend="dcvcrt",
                    requested_profiles=[],
                    engine_root=Path(temporary),
                )
            with self.assertRaisesRegex(artifacts.ValidationError, "detected .*available="):
                artifacts.install_catalog_assets(
                    [entry("720p")],
                    {},
                    identity(),
                    backend="dcvcrt",
                    requested_profiles=["unknown"],
                    engine_root=Path(temporary),
                )
            ambiguous = [entry("720p"), entry("720p", target="rtx4070-secondary")]
            with self.assertRaises(artifacts.ValidationError):
                artifacts.install_catalog_assets(
                    ambiguous,
                    {},
                    identity(),
                    backend="dcvcrt",
                    requested_profiles=["720p"],
                    engine_root=Path(temporary),
                )

    def test_no_profile_installs_all_compatible_entries(self) -> None:
        payload = b"catalog archive"
        digest = hashlib.sha256(payload).hexdigest()
        candidates = []
        for profile in artifacts.ENGINE_PROFILES:
            candidate = entry(profile)
            candidate.update(size_bytes=len(payload), sha256=digest)
            candidates.append(candidate)
        by_filename = {str(item["filename"]): item for item in candidates}

        def fake_extract(archive: Path, root: Path) -> Path:
            candidate = by_filename[archive.name]
            bundle = root / "bundle"
            bundle.mkdir(parents=True)
            manifest = {
                "target_profile_id": candidate["target_profile_id"],
                "model_profile_id": candidate["model_profile_id"],
                "engine_profile_id": candidate["profile"],
                **{
                    field: candidate[field]
                    for field in (
                        "device_name",
                        "compute_capability_major",
                        "compute_capability_minor",
                        "multiprocessor_count",
                        "cuda_runtime_version",
                        "tensorrt_version_major",
                        "tensorrt_version_minor",
                        "tensorrt_version_patch",
                        "precision",
                    )
                },
            }
            (bundle / "engine_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            return bundle

        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(
            artifacts,
            "download_file",
            side_effect=lambda _url, path: path.write_bytes(payload),
        ) as download, mock.patch.object(
            artifacts, "extract_engine_archive", side_effect=fake_extract
        ), mock.patch.object(
            artifacts, "validate_engine_bundle", return_value={}
        ), mock.patch.object(artifacts, "atomic_symlink"):
            installed = artifacts.install_catalog_assets(
                candidates,
                {str(item["filename"]): "https://example.invalid/archive" for item in candidates},
                identity(),
                backend="dcvcrt",
                requested_profiles=[],
                engine_root=Path(temporary),
            )
        self.assertEqual(installed, list(artifacts.ENGINE_PROFILES))
        self.assertEqual(download.call_count, len(artifacts.ENGINE_PROFILES))

    def test_hash_failure_precedes_extraction(self) -> None:
        candidate = entry("720p")
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(
            artifacts, "download_file", side_effect=lambda _url, path: path.write_bytes(b"bad")
        ):
            with self.assertRaisesRegex(artifacts.ValidationError, "size mismatch"):
                artifacts.install_catalog_assets(
                    [candidate],
                    {str(candidate["filename"]): "https://example.invalid/archive"},
                    identity(),
                    backend="dcvcrt",
                    requested_profiles=["720p-fp16"],
                    engine_root=Path(temporary),
                )

    def test_installing_again_replaces_a_damaged_bundle(self) -> None:
        payload = b"catalog asset"
        wanted = entry("qcif")
        wanted.update(size_bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())

        def extract(_archive: Path, root: Path) -> Path:
            bundle = root / "bundle"
            bundle.mkdir(parents=True)
            manifest = {key: wanted[key] for key in wanted if key != "profile"}
            (bundle / "engine_manifest.json").write_text(
                json.dumps(manifest | {"engine_profile_id": "qcif"}), encoding="utf-8")
            (bundle / "p_prior.plan").write_text("good", encoding="utf-8")
            return bundle

        def validate(bundle: Path) -> dict[str, object]:
            if (bundle / "p_prior.plan").read_text(encoding="utf-8") != "good":
                raise artifacts.ValidationError("SHA-256 mismatch: p_prior.plan")
            return {}

        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(
            artifacts, "download_file", side_effect=lambda _url, path: path.write_bytes(payload)
        ), mock.patch.object(artifacts, "extract_engine_archive", side_effect=extract), mock.patch.object(
            artifacts, "validate_engine_bundle", side_effect=validate
        ), mock.patch.object(artifacts, "atomic_symlink"):
            def install() -> None:
                artifacts.install_catalog_assets(
                    [wanted], {str(wanted["filename"]): "https://example.invalid/qcif"}, identity(),
                    backend="dcvcrt", requested_profiles=["qcif"], engine_root=Path(temporary))

            install()
            plan = next(Path(temporary).rglob("p_prior.plan"))
            plan.write_text("damaged", encoding="utf-8")
            install()
            self.assertEqual(plan.read_text(encoding="utf-8"), "good")

    def test_archive_traversal_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "unsafe.tar.gz"
            with tarfile.open(archive, "w:gz") as stream:
                member = tarfile.TarInfo("../escape")
                payload = b"bad"
                member.size = len(payload)
                stream.addfile(member, io.BytesIO(payload))
            with self.assertRaises(artifacts.ValidationError):
                artifacts.extract_engine_archive(archive, root / "extract")

    def test_atomic_profile_alias(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "first"
            second = root / "second"
            first.mkdir()
            second.mkdir()
            link = root / "profiles" / "dcvcrt" / "720p"
            artifacts.atomic_symlink(first, link)
            self.assertEqual(link.resolve(), first)
            artifacts.atomic_symlink(second, link)
            self.assertEqual(link.resolve(), second)

    def test_build_all_expands_every_registered_profile(self) -> None:
        target = REPOSITORY_ROOT / "configs/targets/rtx4070-ubuntu2404.json"
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(
            artifacts.subprocess,
            "run",
            return_value=SimpleNamespace(returncode=0),
        ) as run:
            result = artifacts.forward_artifact_command(
                "build",
                [
                    "--all",
                    "--target-profile",
                    str(target),
                    "--engines-root",
                    temporary,
                ],
            )
        self.assertEqual(result, 0)
        self.assertEqual(run.call_count, len(artifacts.ENGINE_PROFILES))
        commands = [call.args[0] for call in run.call_args_list]
        profile_paths = [command[command.index("--engine-profile-path") + 1] for command in commands]
        engine_paths = [command[command.index("--engines") + 1] for command in commands]
        self.assertEqual(
            profile_paths,
            [
                str(REPOSITORY_ROOT / f"configs/engine-profiles/{profile}.json")
                for profile in artifacts.ENGINE_PROFILES
            ],
        )
        self.assertEqual(
            engine_paths,
            [str(Path(temporary) / f"dcvcrt-{profile}") for profile in artifacts.ENGINE_PROFILES],
        )

    def test_build_forwards_hardware_compatibility(self) -> None:
        target = REPOSITORY_ROOT / "configs/targets/rtx4070-ubuntu2404.json"
        with mock.patch.object(
            artifacts.subprocess,
            "run",
            return_value=SimpleNamespace(returncode=0),
        ) as run:
            artifacts.forward_artifact_command(
                "build",
                [
                    "--profile",
                    "720p",
                    "--target-profile",
                    str(target),
                    "--hardware-compatibility",
                    "same_compute_capability",
                ],
            )
        command = run.call_args.args[0]
        index = command.index("--hardware-compatibility")
        self.assertEqual(command[index + 1], "same_compute_capability")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_mlvc_bundle(bundle: Path) -> None:
    """A two-file-per-canvas MLVC engine bundle shaped like build_tensorrt_bundle.py's."""
    bundle.mkdir(parents=True)
    part = {"registry_id": "", "function_name": None}
    source = {
        "bundle_name": "tiny",
        "model_registry": {
            f"tiny-{name}": {"model_path": f"{name}_32x32.onnx", "weights_path": "weights.bin"}
            for name in ("MLVCEncoder", "MLVCDecoder")
        },
        "model_manifests": {"32x32": {
            "metadata_path": "metadata_32x32.json",
            "gaussian_pmf_path": "gaussian_pmf.json",
            "bit_estimator_pmf_path": "bit_estimator_pmf.json",
            "model_parts": {name: {**part, "registry_id": f"tiny-{name}"}
                            for name in ("MLVCEncoder", "MLVCDecoder")},
        }},
    }
    files = {"bundle_manifest.json": json.dumps(source).encode()}
    for name in ("metadata_32x32.json", "gaussian_pmf.json", "bit_estimator_pmf.json",
                 "MLVCEncoder_32x32.onnx", "MLVCDecoder_32x32.onnx", "weights.bin",
                 "mlvc_encoder_32x32.plan", "mlvc_decoder_32x32.plan"):
        files[name] = name.encode()
    for name, data in files.items():
        (bundle / name).write_bytes(data)
    digests = {name: sha256_bytes(data) for name, data in files.items()}
    checksums = "".join(f"{digests[name]}  {name}\n" for name in sorted(digests)).encode()
    (bundle / "engine.sha256").write_bytes(checksums)
    values = identity()
    values.pop("device_id")
    manifest = {
        "format": 2, "schema": "nvcr.engine-bundle.v2", "kind": "nvcr-tensorrt-engine-bundle",
        "model_profile_id": "mlvc", "model_profile_sha256": digests["bundle_manifest.json"],
        "target_profile_id": "rtx4070-ubuntu2404", "target_profile_sha256": "b" * 64,
        "engine_profile_id": "s-perceptual", "engine_profile_sha256": "c" * 64,
        "optimization_point": "s-perceptual", "shape_profile": "fixed",
        "hardware_compatibility": "exact", "workspace_mib": 1024,
        "builder_optimization_level": 3, "checksum_manifest": "engine.sha256",
        "checksum_manifest_sha256": sha256_bytes(checksums), "files": digests,
        "precision": "fp16",
        **{key: values[key] for key in values
           if key not in ("operating_system", "architecture")},
    }
    (bundle / "engine_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def mlvc_archive(root: Path, *, backend: str = "mlvc") -> Path:
    stem = "nvcr-engines-rtx4070-ubuntu2404-mlvc-s-perceptual"
    write_mlvc_bundle(root / "stage" / stem / backend)
    asset = root / "stage" / stem
    rows = "".join(f"{sha256_bytes(path.read_bytes())}  ./{path.relative_to(asset).as_posix()}\n"
                   for path in sorted(asset.rglob("*")) if path.is_file())
    (asset / "ENGINE-ASSET-MANIFEST.sha256").write_text(rows, encoding="utf-8")
    archive = root / f"{stem}.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        stream.add(asset, arcname=stem)
    return archive


class MlvcArtifactTests(unittest.TestCase):
    def test_bundle_requires_both_plans_of_every_canvas(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            bundle = Path(temporary) / "bundle"
            write_mlvc_bundle(bundle)
            self.assertEqual(artifacts.validate_engine_bundle(bundle)["model_profile_id"], "mlvc")
            checksum = bundle / "engine.sha256"
            lines = [line for line in checksum.read_text().splitlines()
                     if "mlvc_decoder" not in line]
            checksum.write_text("\n".join(lines) + "\n")
            manifest = json.loads((bundle / "engine_manifest.json").read_text())
            manifest["checksum_manifest_sha256"] = sha256_bytes(checksum.read_bytes())
            manifest["files"].pop("mlvc_decoder_32x32.plan")
            (bundle / "engine_manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(artifacts.ValidationError, "mlvc_decoder_32x32.plan"):
                artifacts.validate_engine_bundle(bundle)

    def test_archive_admits_onnx_only_for_mlvc(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            extracted = artifacts.extract_engine_archive(mlvc_archive(root), root / "extract")
            self.assertEqual(extracted.name, "mlvc")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(artifacts.ValidationError, "model-source asset"):
                artifacts.extract_engine_archive(
                    mlvc_archive(root, backend="dcvcrt"), root / "extract")

    def test_catalog_and_install_keep_dcvcrt_default(self) -> None:
        def mlvc_entry(profile: str) -> dict[str, object]:
            item = entry(profile)
            item.update(backend="mlvc", model_profile_id="mlvc",
                        filename=artifacts.expected_asset_filename(
                            "rtx4070-ubuntu2404", "mlvc", profile))
            return item

        candidate = mlvc_entry("s-perceptual")
        self.assertEqual(artifacts.validate_catalog(
            {"schema": artifacts.CATALOG_SCHEMA, "assets": [candidate]})[0]["profile"],
            "s-perceptual")
        with self.assertRaisesRegex(SystemExit, "all registered profiles"):
            catalog_helper.merge_catalog([], [candidate])
        complete = [mlvc_entry(profile) for profile in artifacts.BACKEND_PROFILES["mlvc"]]
        self.assertEqual(len(catalog_helper.merge_catalog([], complete)), len(complete))
        dcvcrt = [entry(profile) for profile in artifacts.ENGINE_PROFILES]
        with self.assertRaisesRegex(SystemExit, "one backend"):
            catalog_helper.merge_catalog(dcvcrt, complete)
        # Readers skip profiles they do not register (retired or newer); writers do not.
        retired = mlvc_entry("s-perceptual")
        retired.update(profile="s-generic", filename=artifacts.expected_asset_filename(
            "rtx4070-ubuntu2404", "mlvc", "s-generic"))
        catalog = {"schema": artifacts.CATALOG_SCHEMA, "assets": [retired, candidate]}
        self.assertEqual(
            [item["profile"] for item in artifacts.validate_catalog(catalog, skip_unknown=True)],
            ["s-perceptual"])
        with self.assertRaises(artifacts.ValidationError):
            artifacts.validate_catalog(catalog)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = mlvc_archive(root)
            payload = archive.read_bytes()
            candidate.update(size_bytes=len(payload), sha256=sha256_bytes(payload))
            with mock.patch.object(artifacts, "download_file",
                                   side_effect=lambda _url, path: path.write_bytes(payload)), \
                    mock.patch.object(artifacts, "atomic_symlink") as link:
                installed = artifacts.install_catalog_assets(
                    [candidate], {candidate["filename"]: "https://example.invalid/mlvc"},
                    identity(), backend="mlvc", requested_profiles=[],
                    engine_root=root / "engines")
        self.assertEqual(installed, ["s-perceptual"])
        links = [call.args[1].relative_to(call.args[1].parents[2]).as_posix()
                 for call in link.call_args_list]
        self.assertEqual(links, ["profiles/mlvc/s-perceptual"])


def write_dcvcuf_bundle(bundle: Path, *, drop: tuple[str, ...] = (), add: tuple[str, ...] = ()) -> None:
    """A DCVC-UF engine bundle for nvcr.fx.v1, shaped like add_fx_plans.py's."""
    normative = bundle / "normative"
    normative.mkdir(parents=True)
    (normative / "fx_entropy.json").write_text("{}")
    files = {name: name.encode()
             for name in (*artifacts.DCVCUF_FILES, *artifacts.FX_FP16_PLANS["dcvcuf"], *add)}
    for stage in artifacts.FX_STAGES["dcvcuf"]:
        (normative / f"{stage}.fxw").write_bytes(stage.encode())
        (normative / f"{stage}.fxprog.json").write_text(json.dumps(
            {"data": {"file": f"{stage}.fxw", "sha256": sha256_bytes(stage.encode())}}))
    for name in drop:
        files.pop(name)
    for name, data in files.items():
        (bundle / name).write_bytes(data)
    digests = {name: sha256_bytes(data) for name, data in files.items()}
    checksums = "".join(f"{digests[name]}  {name}\n" for name in sorted(digests)).encode()
    (bundle / "engine.sha256").write_bytes(checksums)
    values = identity()
    values.pop("device_id")
    manifest = {
        "format": 2, "schema": "nvcr.engine-bundle.v2", "kind": "nvcr-tensorrt-engine-bundle",
        "model_profile_id": "dcvcuf-cvpr2026-hts", "model_profile_sha256": "a" * 64,
        "target_profile_id": "rtx4070-ubuntu2404", "target_profile_sha256": "b" * 64,
        "engine_profile_id": "1080p", "engine_profile_sha256": "c" * 64,
        "optimization_point": "1080p", "shape_profile": "dynamic",
        "visible_dimensions": {"minimum": [64, 64], "optimum": [1920, 1088],
                               "maximum": [1920, 1088]},
        "hardware_compatibility": "exact", "workspace_mib": 1024,
        "builder_optimization_level": 5, "checksum_manifest": "engine.sha256",
        "checksum_manifest_sha256": sha256_bytes(checksums), "files": digests,
        "precision": "fp16",
        **{key: values[key] for key in values
           if key not in ("operating_system", "architecture")},
    }
    (bundle / "engine_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


class FxArtifactTests(unittest.TestCase):
    def test_exact_bundles_have_all_programs_and_the_networks_around_them(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_dcvcuf_bundle(root / "full")
            self.assertEqual(artifacts.validate_engine_bundle(root / "full")["model_profile_id"],
                             "dcvcuf-cvpr2026-hts")
            write_dcvcuf_bundle(root / "native", drop=artifacts.FX_FP16_PLANS["dcvcuf"])
            shutil.rmtree(root / "native/normative")
            artifacts.validate_engine_bundle(root / "native")
            write_dcvcuf_bundle(root / "pack", drop=artifacts.FX_FP16_PLANS["dcvcuf"], add=("dcvcuf.fp16",))
            artifacts.validate_engine_bundle(root / "pack")
            write_dcvcuf_bundle(root / "partial", drop=("p_display.plan",))
            with self.assertRaisesRegex(artifacts.ValidationError, r"missing=\['p_display.plan'\]"):
                artifacts.validate_engine_bundle(root / "partial")
            (root / "full/normative/p_prior.fxw").write_text("other data")
            with self.assertRaisesRegex(artifacts.ValidationError, "p_prior.fxw is not the data"):
                artifacts.validate_engine_bundle(root / "full")
            (root / "full/normative/p_synthesis.fxprog.json").unlink()
            with self.assertRaisesRegex(artifacts.ValidationError, r"missing=\['p_synthesis.fxprog.json'\]"):
                artifacts.validate_engine_bundle(root / "full")

    def test_cuda_bundles_hold_programs_for_any_size_and_nothing_else(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_dcvcuf_bundle(root / "engine", add=("dcvcuf.fp16",))
            tool = REPOSITORY_ROOT / "scripts/backends/cuda_bundle.py"

            def build(*sources: Path) -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    [sys.executable, str(tool), "--backend", "dcvcuf", "--output", str(root / "cuda"),
                     *map(str, sources)], capture_output=True, text=True, check=False)

            missing = build(root / "engine/normative")
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("dcvcuf.fp16", missing.stderr)
            self.assertEqual(build(root / "engine").returncode, 0)
            bundle = root / "cuda"
            self.assertEqual(artifacts.validate_cuda_bundle(bundle)["shape_profile"], "any")
            self.assertEqual(artifacts.inspect_bundle(bundle)["kind"], "cuda")
            self.assertEqual({path.name for path in bundle.iterdir()},
                             {"cuda_manifest.json", "dcvcuf.fp16", "tables.bin", "normative"})
            self.assertNotIn("native.fp16", artifacts.validate_cuda_bundle(bundle)["files"])
            # The networks for native streams are there if a source has them.
            (root / "native").mkdir()
            (root / "native/native.fp16").write_text("networks")
            self.assertEqual(build(root / "native", root / "engine").returncode, 0)
            self.assertIn("native.fp16", artifacts.validate_cuda_bundle(bundle)["files"])
            manifest = json.loads((bundle / "cuda_manifest.json").read_text())
            for change, error in (({"schema": "other"}, "must use"), ({"shape_profile": "fixed"}, "any size"),
                                  ({"model_profile_id": "mlvc"}, "no model"),
                                  ({"files": {**manifest["files"], "x": "0" * 64}}, r"extra=\['x'\]")):
                (bundle / "cuda_manifest.json").write_text(json.dumps({**manifest, **change}))
                with self.assertRaisesRegex(artifacts.ValidationError, error):
                    artifacts.validate_cuda_bundle(bundle)
            (bundle / "cuda_manifest.json").write_text(json.dumps(manifest))
            # One program for nvcr.fx.v2 makes the bundle one for it, which needs two more programs.
            source = root / "engine/normative/p_synthesis.fxprog.json"
            source.write_text(json.dumps({**json.loads(source.read_text()), "profile": "nvcr.fx.v2"}))
            missing = build(root / "engine")
            self.assertRegex(missing.stderr, "no source has p_(encode|display).fxprog.json")
            for stage in artifacts.FX_V2_STAGES:
                (root / "engine" / f"{stage}.fxw").write_text(stage)
                (root / "engine" / f"{stage}.fxprog.json").write_text(json.dumps(
                    {"profile": "nvcr.fx.v2", "data": {"file": f"{stage}.fxw", "sha256": sha256_bytes(stage.encode())}}))
            self.assertEqual(build(root / "native", root / "engine").returncode, 0)
            manifest = artifacts.validate_cuda_bundle(bundle)
            self.assertEqual(manifest["numerics_profile"], "nvcr.fx.v2")
            self.assertNotIn("native.fp16", manifest["files"])  # which the provider does not run with these programs
            files = {name: digest for name, digest in manifest["files"].items()
                     if name in artifacts.cuda_bundle_files("dcvcuf")}
            (bundle / "cuda_manifest.json").write_text(
                json.dumps({**manifest, "numerics_profile": "nvcr.fx.v1", "files": files}))
            with self.assertRaisesRegex(artifacts.ValidationError, "p_synthesis.fxprog.json is not a program for nvcr.fx.v1"):
                artifacts.validate_cuda_bundle(bundle)
            (bundle / "cuda_manifest.json").write_text(json.dumps(manifest))
            (bundle / "p_encode.fxw").write_text("other data")
            with self.assertRaisesRegex(artifacts.ValidationError, "p_encode.fxw is not the data"):
                artifacts.validate_cuda_bundle(bundle)
            shutil.copyfile(root / "engine/p_encode.fxw", bundle / "p_encode.fxw")
            (bundle / "normative/p_prior.fxw").write_text("other data")
            with self.assertRaisesRegex(artifacts.ValidationError, "p_prior.fxw is not the data"):
                artifacts.validate_cuda_bundle(bundle)
            (bundle / "tables.bin").write_text("other data")
            with self.assertRaisesRegex(artifacts.ValidationError, "SHA-256 mismatch: tables.bin"):
                artifacts.validate_cuda_bundle(bundle)

    def test_dcvcrt_fx_bundles_stay_off_the_legacy_release(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            bundle = Path(temporary) / "dcvcrt"
            bundle.mkdir()
            (bundle / "p_synthesis.plan").write_bytes(b"")
            for release in ("engine-assets", None):
                catalog_helper.check_asset_release(bundle, release)  # native: anywhere
            for add, remove in (((bundle / "p_encode.plan").touch, (bundle / "p_encode.plan").unlink),
                                ((bundle / "normative").mkdir, (bundle / "normative").rmdir)):
                add()
                for release in ("engine-assets", None):
                    with self.assertRaisesRegex(SystemExit, "go to engine-assets-dcvcrt-fx"):
                        catalog_helper.check_asset_release(bundle, release)
                catalog_helper.check_asset_release(bundle, "engine-assets-dcvcrt-fx")
                remove()
            # Every DCVC-UF installer knows nvcr.fx.v1.
            uf = bundle.rename(Path(temporary) / "dcvcuf")
            catalog_helper.check_asset_release(uf, "engine-assets-dcvcuf")

    def test_archive_carries_normative_programs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stem = "nvcr-engines-rtx4070-ubuntu2404-dcvcuf-cvpr2026-hts-1080p"
            asset = root / "stage" / stem
            write_dcvcuf_bundle(asset / "dcvcuf")
            rows = "".join(f"{sha256_bytes(path.read_bytes())}  ./{path.relative_to(asset)}\n"
                           for path in sorted(asset.rglob("*")) if path.is_file())
            (asset / "ENGINE-ASSET-MANIFEST.sha256").write_text(rows, encoding="utf-8")
            archive = root / f"{stem}.tar.gz"
            with tarfile.open(archive, "w:gz") as stream:
                stream.add(asset, arcname=stem)
            extracted = artifacts.extract_engine_archive(archive, root / "extract")
            self.assertEqual(extracted.name, "dcvcuf")
            self.assertEqual(archive.name, artifacts.expected_asset_filename(
                "rtx4070-ubuntu2404", "dcvcuf-cvpr2026-hts", "1080p"))


if __name__ == "__main__":
    unittest.main()
