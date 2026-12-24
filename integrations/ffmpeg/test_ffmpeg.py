#!/usr/bin/env python3
"""End-to-end checks of FFmpeg's libnvcr encoder and decoder through Matroska.

Needs a GPU with an engine bundle, an FFmpeg built with the patch next to this
file, and the nvcr command from the same NVCR build:

    test_ffmpeg.py --ffmpeg-dir DIR --nvcr NVCR --engine-dir BUNDLE \
                   --input CLIP.yuv --size 176x144
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

FRAMES = 48
GOP = 12
ARGS: argparse.Namespace


def run(*command: object, ok: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run([str(part) for part in command], text=True, capture_output=True, check=False)
    if ok and result.returncode != 0:
        raise AssertionError(f"{' '.join(map(str, command))}\n{result.stderr[-2000:]}")
    return result


def ffmpeg(*arguments: object, ok: bool = True) -> subprocess.CompletedProcess[str]:
    return run(ARGS.ffmpeg_dir / "ffmpeg", "-hide_banner", "-nostdin", "-y", *arguments, ok=ok)


def raw_input(frames: int = FRAMES) -> list[object]:
    return ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", ARGS.size, "-r", "25", "-t", frames / 25,
            "-i", ARGS.input]


def encoder(*extra: object) -> list[object]:
    return ["-c:v", "libnvcr", "-engine_dir", ARGS.engine_dir, "-g", GOP, *extra]


def hashes(path: Path, *before: object, ok: bool = True) -> tuple[dict[float, str], str]:
    """MD5 of every decoded picture by its time in seconds, and what FFmpeg logged."""
    result = ffmpeg("-c:v", "libnvcr", "-engine_dir", ARGS.engine_dir, *before, "-copyts", "-i", path,
                    "-map", "0:v", "-fps_mode", "passthrough", "-f", "framemd5", "-", ok=ok)
    base = 1.0
    pictures = {}
    for line in result.stdout.splitlines():
        if line.startswith("#tb 0:"):
            numerator, denominator = line.split(":")[1].strip().split("/")
            base = int(numerator) / int(denominator)
        elif not line.startswith("#"):
            fields = [field.strip() for field in line.split(",")]
            pictures[round(int(fields[2]) * base, 3)] = fields[5]
    return pictures, result.stderr


def packets(path: Path) -> list[dict]:
    probe = run(ARGS.ffmpeg_dir / "ffprobe", "-v", "error", "-select_streams", "v", "-show_packets",
                "-of", "json", path)
    return json.loads(probe.stdout)["packets"]


class FFmpegTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.clip = cls.root / "clip.mkv"
        ffmpeg(*raw_input(), *encoder(), cls.clip)
        cls.pictures, _ = hashes(cls.clip)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    def cli_pictures(self, *options: object) -> list[str]:
        stream, decoded = self.root / "cli.nvcr", self.root / "cli.yuv"
        run(ARGS.nvcr, "encode", "-i", ARGS.input, "-o", stream, "-s", ARGS.size, "--frames", FRAMES,
            "--gop-size", GOP, "--engine-dir", ARGS.engine_dir, *options)
        run(ARGS.nvcr, "decode", "-i", stream, "-o", decoded, "--engine-dir", ARGS.engine_dir)
        listing = ffmpeg("-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", ARGS.size, "-i", decoded,
                         "-f", "framemd5", "-")
        return [line.split(",")[5].strip() for line in listing.stdout.splitlines() if not line.startswith("#")]

    def test_pictures_equal_the_nvcr_command(self) -> None:
        self.assertEqual(len(self.pictures), FRAMES)
        self.assertEqual(list(self.pictures.values()), self.cli_pictures())

    def test_exact_numerics_equal_the_nvcr_command(self) -> None:
        clip = self.root / "exact.mkv"
        ffmpeg(*raw_input(), *encoder("-numerics", "nvcr.fx.v1", "-qp", 40), clip)
        pictures, _ = hashes(clip)  # the decoder takes the profile from the stream
        self.assertEqual(list(pictures.values()), self.cli_pictures("--numerics", "nvcr.fx.v1", "--qp", 40))

    def test_timestamps_durations_and_keyframes(self) -> None:
        found = packets(self.clip)
        self.assertEqual([round(float(packet["pts_time"]), 3) for packet in found],
                         [round(index / 25, 3) for index in range(FRAMES)])
        self.assertEqual({packet["duration_time"] for packet in found}, {"0.040000"})
        self.assertEqual([index for index, packet in enumerate(found) if "K" in packet["flags"]],
                         list(range(0, FRAMES, GOP)))

    def test_irregular_timestamps_survive(self) -> None:
        clip = self.root / "vfr.mkv"
        ffmpeg(*raw_input(), "-vf", "select='not(eq(mod(n,5),3))'", "-fps_mode", "passthrough", *encoder(), clip)
        expected = [round(index / 25, 3) for index in range(FRAMES) if index % 5 != 3]
        self.assertEqual([round(float(packet["pts_time"]), 3) for packet in packets(clip)], expected)
        self.assertEqual(list(hashes(clip)[0]), expected)

    def test_probe_describes_the_stream_without_an_engine(self) -> None:
        probe = run(ARGS.ffmpeg_dir / "ffprobe", "-v", "error", "-show_streams", "-of", "json", self.clip)
        stream = json.loads(probe.stdout)["streams"][0]
        self.assertEqual((stream["codec_name"], stream["pix_fmt"], f"{stream['width']}x{stream['height']}"),
                         ("nvcr", "yuv420p", ARGS.size))

    def test_seek_decodes_the_same_pictures(self) -> None:
        for start in (0.48, 1.0):  # a keyframe, and between two
            pictures, _ = hashes(self.clip, "-ss", start)
            self.assertEqual(pictures, {time: digest for time, digest in self.pictures.items() if time >= start})

    def test_stream_copy_and_audio(self) -> None:
        both, copied = self.root / "both.mkv", self.root / "copied.mkv"
        ffmpeg(*raw_input(), "-f", "lavfi", "-t", FRAMES / 25, "-i", "sine", *encoder(), "-c:a", "flac",
               "-map", "0:v", "-map", "1:a", both)
        ffmpeg("-i", both, "-c", "copy", copied)
        self.assertEqual(hashes(copied)[0], self.pictures)

    def test_lost_and_damaged_packets_cost_only_their_gop(self) -> None:
        for filters in ("noise=drop=eq(n\\,17)", "noise=amount=if(eq(n\\,17)\\,20\\,0)"):
            with self.subTest(filters):
                broken = self.root / "broken.mkv"
                ffmpeg("-i", self.clip, "-c", "copy", "-bsf:v", filters, broken)
                pictures, log = hashes(broken, ok=False)
                self.assertIn("Invalid data", log)
                self.assertEqual(pictures, {time: digest for time, digest in self.pictures.items()
                                            if not 17 / 25 <= time < 2 * GOP / 25})

    def test_truncated_file_decodes_up_to_the_cut(self) -> None:
        cut = self.root / "cut.mkv"
        cut.write_bytes(self.clip.read_bytes()[: self.clip.stat().st_size // 2])
        pictures, _ = hashes(cut, ok=False)
        self.assertTrue(0 < len(pictures) < FRAMES)
        self.assertEqual(pictures, dict(list(self.pictures.items())[: len(pictures)]))

    def test_two_encoders_in_one_process(self) -> None:
        low, high = self.root / "low.mkv", self.root / "high.mkv"
        ffmpeg(*raw_input(), "-map", "0:v", *encoder("-qp", 10), low, "-map", "0:v", *encoder(), high)
        self.assertEqual(hashes(high)[0], self.pictures)
        self.assertLess(low.stat().st_size, high.stat().st_size)

    def test_unsupported_requests_are_explained(self) -> None:
        output = self.root / "refused.mkv"
        for arguments, message in (
                (["-vf", "scale=99:100", *encoder()], "must be even"),
                ([*encoder("-engine_dir", self.root)], "no installed TensorRT engine bundle"),
                ([*encoder("-numerics", "no.such.profile")], "no.such.profile")):
            with self.subTest(message):
                result = ffmpeg(*raw_input(2), *arguments, output, ok=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
        warned = ffmpeg(*raw_input(4), *encoder("-b:v", "1M", "-force_key_frames", "0.04"), output)
        self.assertIn("no rate control", warned.stderr)
        self.assertIn("Keyframes cannot be forced", warned.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ffmpeg-dir", type=Path, required=True, help="directory with ffmpeg and ffprobe")
    parser.add_argument("--nvcr", type=Path, required=True)
    parser.add_argument("--engine-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help=f"YUV420P8 clip of at least {FRAMES} frames")
    parser.add_argument("--size", required=True)
    ARGS, rest = parser.parse_known_args()
    unittest.main(argv=[sys.argv[0], *rest])
