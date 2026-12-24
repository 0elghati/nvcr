#!/usr/bin/env python3
"""Tests for the rules of the first-run acceptance check; the check itself needs a GPU."""

from __future__ import annotations

from pathlib import Path
import struct
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import first_run_acceptance as check  # noqa: E402

NVCR = f"{check.PREFIX}/bin/nvcr"


class TraceTests(unittest.TestCase):
    def violations(self, *lines: str) -> list[str]:
        return check.trace_violations("\n".join(lines), only_program=NVCR)

    def test_an_installed_run_is_clean(self) -> None:
        self.assertEqual(self.violations(
            f'12 execve("{NVCR}", ["nvcr", "encode"], 0x7ffd /* 9 vars */) = 0',
            '12 openat(AT_FDCWD</home/user>, "/lib/x86_64-linux-gnu/libc.so.6", O_RDONLY|O_CLOEXEC) = 3</usr/lib>',
            f'12 openat(AT_FDCWD</home/user>, "{check.ENGINES}/profiles/dcvcrt/qcif/p_prior.plan", O_RDONLY) = 4',
            f'12 openat(AT_FDCWD</home/user>, "{check.WORK}/output.nvcr", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 5',
            '12 readlink("/home/user", 0x7ffd, 1023) = -1 EINVAL (Invalid argument)',
            '12 symlink("../nvidia0", "/dev/char/195:0") = -1 EEXIST (File exists)',
            '12 socket(AF_UNIX, SOCK_SEQPACKET|SOCK_CLOEXEC, 0) = 6',
            '12 bind(6<socket:[1]>, {sa_family=AF_UNIX, sun_path=@"cuda-uvmfd-1-2"}, 20) = 0',
            '12 +++ exited with 0 +++'), [])

    def test_each_kind_of_violation_is_found(self) -> None:
        for line, kind in (
            ('9 connect(3<TCP:[1]>, {sa_family=AF_INET, sin_port=htons(443)}, 16) = -1 ENETUNREACH', "network"),
            ('9 socket(AF_INET6, SOCK_DGRAM, IPPROTO_IP) = 3', "network"),
            ('9 openat(AT_FDCWD</home/user>, "/home/dev/NVCR/build/engines/x.plan", O_RDONLY) = -1 ENOENT',
             "path outside"),
            ('9 openat(AT_FDCWD</home/dev>, "models/x.bin", O_RDONLY <unfinished ...>', "path outside"),
            ('9 openat(AT_FDCWD</>, "/usr/lib/x86_64-linux-gnu/libnvinfer_builder_resource.so.10.9.0", O_RDONLY) = 3',
             "engine build"),
            (f'9 openat(AT_FDCWD</>, "{check.WORK}/i_analysis.onnx", O_WRONLY|O_CREAT, 0666) = 3', "model export"),
            ('9 execve("/usr/src/tensorrt/bin/trtexec", ["trtexec"], 0x0 /* 9 vars */) = 0', "build or download tool"),
            ('9 execve("/usr/bin/python3", ["python3"], 0x0 /* 9 vars */) = 0', "unexpected program"),
            (f'9 openat(AT_FDCWD</>, "{check.PREFIX}/bin/x", O_WRONLY|O_CREAT, 0666) = 3', "installation changed"),
            (f'9 rename("{check.WORK}/x", "{check.ENGINES}/profiles/x") = 0', "installation changed"),
        ):
            with self.subTest(line=line):
                self.assertTrue(any(kind in found for found in self.violations(line)), self.violations(line))


    def test_the_driver_may_compile_the_portable_kernels_only(self) -> None:
        def opened(library: str) -> list[str]:
            trace = f'openat(AT_FDCWD</home/user>, "/usr/lib/x86_64-linux-gnu/{library}", O_RDONLY) = 3</x>'
            return check.trace_violations(trace, driver_compiles=True)
        self.assertEqual(opened("libnvidia-ptxjitcompiler.so.1"), [])
        self.assertEqual(self.violations('openat(AT_FDCWD</home/user>, "/usr/lib/libnvidia-ptxjitcompiler.so.1", '
                                         'O_RDONLY) = 3</x>'),
                         ["model export or engine build: openat /usr/lib/libnvidia-ptxjitcompiler.so.1"])
        self.assertTrue(opened("libnvrtc.so.12"))


class ReadmeTests(unittest.TestCase):
    README = (ROOT / "README.md").read_text(encoding="utf-8")

    def test_the_quick_start_installs_encodes_and_decodes(self) -> None:
        script = check.quick_start(self.README, ["Run NVCR on Linux"])
        for command in ("scripts/install.sh", "nvcr encode", "nvcr decode", "152064"):
            self.assertIn(command, script)
        self.assertNotIn("sudo", script)
        self.assertEqual(check.wanted_engines(script), [("engine-assets", "qcif")])

    def test_the_driver_alone_is_enough_for_both_codecs(self) -> None:
        script = check.quick_start(self.README, [check.CudaCheck.section])
        for command in ("--provider cuda", "install --backend dcvcuf", "nvcr encode -i", "nvcr encode --codec dcvc-uf"):
            self.assertIn(command, script)
        self.assertNotIn("sudo", script)
        self.assertNotIn("--profile", script)

    def test_later_sections_name_their_engines(self) -> None:
        self.assertEqual(check.wanted_engines(check.quick_start(self.README, ["Exact streams", "DCVC-UF"])),
                         [("engine-assets-dcvcrt-fx", "qcif"), ("engine-assets-dcvcuf", "1080p")])

    def test_shell_comments_do_not_end_a_section(self) -> None:
        text = "## A\n```bash\n# note\necho 1\n```\ntext\n## B\n```bash\necho 2\n```\n"
        self.assertEqual(check.quick_start(text, ["A"]), "# note\necho 1\n")
        with self.assertRaises(SystemExit):
            check.quick_start(text, ["C"])


class StreamTests(unittest.TestCase):
    def test_header_is_described(self) -> None:
        unit = b"NVAU" + struct.pack("<HBBHHIIIQ", 1, 0, 1, 6, 0, 176, 144, 32, 3) + b"dcvcrt" + b"abc"
        found = check.describe_stream(b"NVCS\2\0\0\0" + bytes([len(unit), 0, 0]) + unit)
        self.assertEqual((found["width"], found["height"], found["qp"], found["model"], found["numerics"]),
                         (176, 144, 32, "dcvcrt", "native"))
        with self.assertRaises(ValueError):
            check.describe_stream(b"RIFF\2\0\0\0")


if __name__ == "__main__":
    unittest.main()
