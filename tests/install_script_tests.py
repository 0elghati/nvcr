#!/usr/bin/env python3
"""Contract tests for profile selection in the native installer."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import tarfile
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
INSTALLER = ROOT / "scripts" / "install.sh"
PACKAGE_FAMILY = (
    "linux-aarch64-jetson-l4t36"
    if platform.machine() in ("aarch64", "arm64")
    else "linux-x86_64-nvidia"
)
PACKAGE = f"nvcr-vtest-{PACKAGE_FAMILY}.tar.gz"


class InstallerTests(unittest.TestCase):
    def run_installer(
        self, *arguments: str, tag: str = "vtest", releases: list[dict] | None = None,
        damaged: bool = False, package: str = PACKAGE,
    ) -> tuple[subprocess.CompletedProcess[str], list[str]]:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixtures = root / "fixtures"
            mock_bin = root / "bin"
            fixtures.mkdir()
            mock_bin.mkdir()
            capture = root / "artifact-arguments.txt"
            (fixtures / "releases.json").write_text(json.dumps(releases or []), encoding="utf-8")
            archive = fixtures / package

            artifact_script = (
                "#!/usr/bin/env bash\n"
                "printf '%s\\n' \"$@\" > \"$NVCR_TEST_CAPTURE\"\n"
            ).encode()
            with tarfile.open(archive, "w:gz") as output:
                info = tarfile.TarInfo("nvcr-vtest/bin/nvcr-artifacts")
                info.mode = 0o755
                info.size = len(artifact_script)
                output.addfile(info, io.BytesIO(artifact_script))

            content = archive.read_bytes()
            digest = hashlib.sha256(content + b"x" * damaged).hexdigest()
            for name in {package} | {
                asset["name"].removesuffix(".sha256")
                for release in releases or [] for asset in release["assets"]
            }:
                (fixtures / name).write_bytes(content)
                (fixtures / f"{name}.sha256").write_text(f"{digest}  {name}\n", encoding="utf-8")

            mock_curl = mock_bin / "curl"
            mock_curl.write_text(
                """#!/usr/bin/env bash
set -euo pipefail
destination=""
url=""
while (($#)); do
    case "$1" in
        -o) destination="$2"; shift 2 ;;
        -*) shift ;;
        *) url="$1"; shift ;;
    esac
done
case "$url" in
    */releases/tags/vtest)
        printf '{"tag_name":"vtest","assets":[' > "$destination"
        printf '{"name":"%s","browser_download_url":"fixture://%s"},' "$NVCR_TEST_PACKAGE" "$NVCR_TEST_PACKAGE" >> "$destination"
        printf '{"name":"%s.sha256","browser_download_url":"fixture://%s.sha256"}]}' "$NVCR_TEST_PACKAGE" "$NVCR_TEST_PACKAGE" >> "$destination"
        ;;
    */releases\\?per_page=100) cp "$NVCR_TEST_FIXTURES/releases.json" "$destination" ;;
    fixture://*) cp "$NVCR_TEST_FIXTURES/${url#fixture://}" "$destination" ;;
    *) echo "unexpected URL: $url" >&2; exit 1 ;;
esac
""",
                encoding="utf-8",
            )
            mock_curl.chmod(0o755)

            environment = os.environ.copy()
            environment.update(
                PATH=f"{mock_bin}:{environment['PATH']}",
                NVCR_PREFIX=str(root / "install"),
                NVCR_ENGINE_ROOT=str(root / "engines"),
                NVCR_TEST_CAPTURE=str(capture),
                NVCR_TEST_FIXTURES=str(fixtures),
                NVCR_TEST_PACKAGE=package,
            )
            result = subprocess.run(
                ["bash", str(INSTALLER), "--tag", tag, *arguments],
                cwd=ROOT,
                env=environment,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            captured = capture.read_text(encoding="utf-8").splitlines() if capture.exists() else []
            return result, captured

    @staticmethod
    def profiles_from_arguments(arguments: list[str]) -> list[str]:
        return [arguments[index + 1] for index, value in enumerate(arguments) if value == "--profile"]

    def test_default_forwards_no_profile_filter(self) -> None:
        result, arguments = self.run_installer()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.profiles_from_arguments(arguments), [])

    def test_profile_accepts_multiple_values_and_repetition(self) -> None:
        result, arguments = self.run_installer(
            "--profile", "qcif", "720p", "--profile", "1080p"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.profiles_from_arguments(arguments), ["qcif", "720p", "1080p"])

    def test_each_backend_uses_its_own_engine_release(self) -> None:
        result, arguments = self.run_installer("--backend", "dcvcuf", "--profile", "1080p")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("--asset-release", arguments)
        self.assertIn("profiles/dcvcuf/PROFILE", result.stdout)
        _, arguments = self.run_installer("--asset-release", "engine-assets-dcvcrt-fx")
        self.assertEqual(arguments[arguments.index("--asset-release") + 1], "engine-assets-dcvcrt-fx")

    @unittest.skipUnless(platform.machine() == "x86_64", "there is no such package for Jetson")
    def test_the_cuda_provider_has_its_own_package(self) -> None:
        for backend in ("dcvcrt", "dcvcuf"):
            result, arguments = self.run_installer(
                "--provider", "cuda", "--backend", backend, package="nvcr-vtest-linux-x86_64-cuda.tar.gz")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(arguments[arguments.index("--provider") + 1], "cuda")
            self.assertIn("for every resolution", result.stdout)
        _, arguments = self.run_installer()
        self.assertNotIn("--provider", arguments)  # packages up to 1.9 do not know it

    def test_provider_mistakes_are_explained(self) -> None:
        for arguments, message in ((("--provider", "other"), "must be tensorrt or cuda"),
                                   (("--provider", "cuda", "--profile", "qcif"), "leave out --profile")):
            result, forwarded = self.run_installer(*arguments)
            self.assertEqual(result.returncode, 2)
            self.assertIn(message, result.stderr)
            self.assertEqual(forwarded, [])

    def test_damaged_package_is_explained(self) -> None:
        result, arguments = self.run_installer(damaged=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("is damaged or incomplete; nothing was installed", result.stderr)
        self.assertEqual(arguments, [])

    def test_profile_requires_a_value(self) -> None:
        result, _ = self.run_installer("--profile")
        self.assertEqual(result.returncode, 2)
        self.assertIn("requires at least one profile", result.stderr)

    @staticmethod
    def release(tag: str, packaged: bool, **fields: bool) -> dict:
        """A release that has, or lacks, this platform's package."""
        name = f"nvcr-{tag}-{PACKAGE_FAMILY}.tar.gz"
        assets = [
            {"name": name + suffix, "browser_download_url": f"fixture://{name}{suffix}"}
            for suffix in ("", ".sha256") if packaged
        ]
        return {"tag_name": tag, "draft": False, "prerelease": False, "assets": assets} | fields

    def test_latest_skips_releases_without_this_platform(self) -> None:
        result, arguments = self.run_installer(tag="latest", releases=[
            self.release("engine-assets", True),
            self.release("v1.9.0", False),
            self.release("v1.10.0", False),
            self.release("v1.8.0", True, draft=True),
            self.release("v1.7.1", True, prerelease=True),
            self.release("v1.0.6", True),
            self.release("v1.0.7", True),
        ])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("install", arguments)
        self.assertIn(f"v1.10.0 has no {PACKAGE_FAMILY} package; using v1.0.7", result.stderr)
        self.assertIn("Installing NVCR v1.0.7", result.stdout)

    def test_latest_uses_the_newest_release_when_it_is_complete(self) -> None:
        result, arguments = self.run_installer(tag="latest", releases=[
            self.release("v1.0.7", True), self.release("v1.7.0", True)])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("install", arguments)
        self.assertNotIn("has no", result.stderr)
        self.assertIn("Installing NVCR v1.7.0", result.stdout)

    def test_latest_without_any_package_fails(self) -> None:
        result, _ = self.run_installer(tag="latest", releases=[self.release("v1.7.0", False)])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(f"no release has a {PACKAGE_FAMILY} package", result.stderr)


if __name__ == "__main__":
    unittest.main()
