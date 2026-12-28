#!/usr/bin/env python3
"""End-to-end checks of FFmpeg's libnvcr encoder and decoder through Matroska.

Needs a GPU with an engine bundle, and nvcr, nvcr-ffmpeg and nvcr-ffprobe in one
directory, as build.sh puts them. test.sh runs it with a generated clip. For
another clip or size, once per codec:

    test_ffmpeg.py --bin-dir DIR --engine-dir BUNDLE --input CLIP.yuv --size 176x144 \
                   [--codec dcvc-uf-edge] [--provider cuda]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

FRAMES = 47  # leaves DCVC-UF an unfinished group
GOP = 16
STREAMS = Path(__file__).resolve().parents[2] / "tests/streams"
ARGS: argparse.Namespace


def groups() -> bool:
    """Whether the codec is DCVC-UF, which codes groups of eight pictures after a keyframe."""
    return ARGS.codec.startswith("dcvc-uf")


def edge() -> bool:
    return ARGS.codec.endswith("-edge")


def run(*command: object, ok: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run([str(part) for part in command], text=True, capture_output=True, check=False)
    if ok and result.returncode != 0:
        raise AssertionError(f"{' '.join(map(str, command))}\n{result.stderr[-2000:]}")
    return result


def ffmpeg(*arguments: object, ok: bool = True) -> subprocess.CompletedProcess[str]:
    return run(ARGS.bin_dir / "nvcr-ffmpeg", "-hide_banner", "-nostdin", "-y", *arguments, ok=ok)


def keyframes() -> list[int]:
    """The first picture of every GOP. DCVC-UF counts only the pictures after the keyframe."""
    return list(range(0, FRAMES, GOP + groups()))


def packet_starts() -> list[int]:
    """The first picture of every packet."""
    if not groups():
        return list(range(FRAMES))
    return [first for key in keyframes()
            for first in (key, *range(key + 1, min(key + 1 + GOP, FRAMES), 8))]


def raw_input(frames: int = FRAMES) -> list[object]:
    return ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", ARGS.size, "-r", "25", "-t", frames / 25,
            "-i", ARGS.input]


def engine() -> list[object]:
    return ["-c:v", "libnvcr", "-engine_dir", ARGS.engine_dir,
            *(["-provider", ARGS.provider] if ARGS.provider else [])]


def encoder(*extra: object) -> list[object]:
    return [*engine(), "-nvcr_codec", ARGS.codec, "-g", GOP, *extra]


def decode(path: Path, *before: object, ok: bool = True) -> tuple[dict[float, tuple[str, float]], str]:
    """MD5 and duration of every decoded picture by its time in seconds, and what FFmpeg logged."""
    result = ffmpeg(*engine(), *before, "-copyts", "-i", path,
                    "-map", "0:v", "-fps_mode", "passthrough", "-f", "framemd5", "-", ok=ok)
    base = 1.0
    pictures = {}
    for line in result.stdout.splitlines():
        if line.startswith("#tb 0:"):
            numerator, denominator = line.split(":")[1].strip().split("/")
            base = int(numerator) / int(denominator)
        elif not line.startswith("#"):
            fields = [field.strip() for field in line.split(",")]
            pictures[round(int(fields[2]) * base, 3)] = fields[5], round(int(fields[3]) * base, 3)
    return pictures, result.stderr


def packets(path: Path) -> list[dict]:
    probe = run(ARGS.bin_dir / "nvcr-ffprobe", "-v", "error", "-select_streams", "v", "-show_packets",
                "-of", "json", path)
    return json.loads(probe.stdout)["packets"]


class FFmpegTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.clip = cls.root / "clip.mkv"
        cls.log = ffmpeg(*raw_input(), *encoder(), cls.clip).stderr
        cls.pictures, _ = decode(cls.clip)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    def cli_pictures(self, *options: object) -> list[str]:
        stream, decoded = self.root / "cli.nvcr", self.root / "cli.yuv"
        codec = ["--codec", ARGS.codec, "--engine-dir", ARGS.engine_dir,
                 *(["--provider", ARGS.provider] if ARGS.provider else [])]
        run(ARGS.bin_dir / "nvcr", "encode", "-i", ARGS.input, "-o", stream, "-s", ARGS.size, "--frames", FRAMES,
            "--gop-size", GOP, *codec, *options)
        run(ARGS.bin_dir / "nvcr", "decode", "-i", stream, "-o", decoded, *codec[2 if edge() else 0:])
        listing = ffmpeg("-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", ARGS.size, "-i", decoded,
                         "-f", "framemd5", "-")
        return [line.split(",")[5].strip() for line in listing.stdout.splitlines() if not line.startswith("#")]

    def test_pictures_equal_the_nvcr_command(self) -> None:
        self.assertEqual(len(self.pictures), FRAMES)
        default = ["--numerics", "nvcr.fx.v1"] if ARGS.codec in ("dcvc-rt", "dcvc-uf") else []
        self.assertEqual([digest for digest, _ in self.pictures.values()], self.cli_pictures(*default))

    def test_only_a_format_that_can_change_warns(self) -> None:
        final = ARGS.codec in ("dcvc-rt", "dcvc-uf")
        self.assertEqual("can still change" in self.log, not final)
        if edge():  # its packets name their numerics, but the file promises nothing
            self.assertEqual(self.clip.read_bytes().count(b"nvcr.fx.v2"), len(keyframes()))

    def test_native_numerics_on_request(self) -> None:
        if ARGS.codec == "mlvc" or edge() or ARGS.provider == "cuda":
            self.skipTest("native is the default, or there is none")
        clip = self.root / "native.mkv"
        self.assertIn("can still change", ffmpeg(*raw_input(), *encoder("-numerics", "native"), clip).stderr)
        self.assertNotIn(f"{ARGS.codec}.v1".encode(), clip.read_bytes())
        self.assertEqual([digest for digest, _ in decode(clip)[0].values()], self.cli_pictures())

    def test_a_stable_file_says_so_and_a_newer_one_is_refused(self) -> None:
        if ARGS.codec == "mlvc" or edge():
            self.skipTest("no stable format")
        content = self.clip.read_bytes()
        this, later = f"{ARGS.codec}.v1".encode(), f"{ARGS.codec}.v2".encode()
        self.assertEqual(content.count(this), 1 + len(keyframes()))  # in the header and every keyframe
        newer = self.root / "newer.mkv"
        for name, changed in (("header", content.replace(this, later, 1)),
                              ("keyframes", content.replace(this, later).replace(later, this, 1))):
            with self.subTest(name):
                newer.write_bytes(changed)
                pictures, log = decode(newer, ok=False)
                self.assertEqual(pictures, {})
                self.assertIn("needs a newer NVCR" if name == "header" else "unsupported format", log)

    def test_a_stored_file_still_plays(self) -> None:
        if ARGS.codec == "mlvc" or edge():
            self.skipTest("no stable format")
        streams = STREAMS / f"{ARGS.codec}-v1"
        name, count, expected = next(line.split() for line in (streams / "pictures.txt").read_text().splitlines()
                                     if line.startswith("matroska.mkv"))
        shown = self.root / "stored.yuv"
        ffmpeg(*engine(), "-i", streams / name, "-fps_mode", "passthrough", "-f", "rawvideo", shown)
        self.assertEqual(shown.stat().st_size, int(count) * 176 * 144 * 3 // 2)
        self.assertEqual(hashlib.sha256(shown.read_bytes()).hexdigest(), expected)

    def test_exact_numerics_equal_the_nvcr_command(self) -> None:
        if ARGS.codec == "mlvc":
            self.skipTest("MLVC has no exact profile")
        clip, numerics = self.root / "exact.mkv", "nvcr.fx.v2" if edge() else "nvcr.fx.v1"
        ffmpeg(*raw_input(), *encoder("-numerics", numerics, "-qp", 40), clip)
        pictures, _ = decode(clip)  # the decoder takes the profile from the stream
        self.assertEqual([digest for digest, _ in pictures.values()],
                         self.cli_pictures("--numerics", numerics, "--qp", 40))

    def test_timestamps_durations_and_keyframes(self) -> None:
        self.assertEqual([(time, duration) for time, (_, duration) in self.pictures.items()],
                         [(round(index / 25, 3), 0.04) for index in range(FRAMES)])
        starts = packet_starts()
        self.assertEqual([(round(float(packet["pts_time"]), 3), round(float(packet["duration_time"]), 3),
                           "K" in packet["flags"]) for packet in packets(self.clip)],
                         [(round(start / 25, 3), round((end - start) / 25, 3), start in keyframes())
                          for start, end in zip(starts, [*starts[1:], FRAMES])])

    def test_forced_keyframes_start_a_gop(self) -> None:
        clip, forced = self.root / "forced.mkv", 12  # inside DCVC-UF's second group
        ffmpeg(*raw_input(), *encoder("-g", 80, "-force_key_frames", f"expr:eq(n,{forced})"), clip)
        size = 8 if groups() else 1
        starts = [first for key, end in ((0, forced), (forced, FRAMES)) for first in (key, *range(key + 1, end, size))]
        self.assertEqual([(round(float(packet["pts_time"]), 3), round(float(packet["duration_time"]), 3),
                           "K" in packet["flags"]) for packet in packets(clip)],
                         [(round(start / 25, 3), round((end - start) / 25, 3), start in (0, forced))
                          for start, end in zip(starts, [*starts[1:], FRAMES])])
        pictures, _ = decode(clip)
        self.assertEqual(len(pictures), FRAMES)
        late, _ = decode(clip, "-ss", forced / 25)
        self.assertEqual(late, {time: picture for time, picture in pictures.items() if time >= forced / 25})

    def test_bit_rate(self) -> None:
        width, height = map(int, ARGS.size.split("x"))
        sizes = []
        for bits_per_pixel in (0.02, 0.04):  # in reach of every clip
            clip = self.root / "rate.mkv"
            rate = bits_per_pixel * width * height * 25
            ffmpeg(*raw_input(), *encoder("-b:v", round(rate), "-g", 80), clip)
            coded = [8 * int(packet["size"]) for packet in packets(clip)]
            self.assertLess(coded[0], 1.5 * 0.5 * rate)  # a keyframe takes half a second of the rate, by estimate
            self.assertLess(abs(sum(coded) / (rate * FRAMES / 25) - 1), 0.35)  # two seconds, with a keyframe
            sizes.append(sum(coded))
        self.assertLess(1.4 * sizes[0], sizes[1])

    def test_irregular_timestamps_survive(self) -> None:
        clip = self.root / "vfr.mkv"
        ffmpeg(*raw_input(), "-vf", "select='not(eq(mod(n,5),3))'", "-fps_mode", "passthrough", *encoder(), clip)
        expected = [round(index / 25, 3) for index in range(FRAMES) if index % 5 != 3]
        self.assertEqual(list(decode(clip)[0]), expected)

    def test_probe_describes_the_stream_without_an_engine(self) -> None:
        probe = run(ARGS.bin_dir / "nvcr-ffprobe", "-v", "error", "-show_streams", "-of", "json", self.clip)
        stream = json.loads(probe.stdout)["streams"][0]
        self.assertEqual((stream["codec_name"], stream["pix_fmt"], f"{stream['width']}x{stream['height']}"),
                         ("nvcr", "yuv420p", ARGS.size))

    def test_seek_decodes_the_same_pictures(self) -> None:
        for index in (keyframes()[1], keyframes()[1] + 5):  # a keyframe, and between two
            start = round(index / 25, 3)
            pictures, _ = decode(self.clip, "-ss", start)
            self.assertEqual(pictures, {time: picture for time, picture in self.pictures.items() if time >= start})

    def test_stream_copy_and_audio(self) -> None:
        both, copied = self.root / "both.mkv", self.root / "copied.mkv"
        ffmpeg(*raw_input(), "-f", "lavfi", "-t", FRAMES / 25, "-i", "sine", *encoder(), "-c:a", "flac",
               "-map", "0:v", "-map", "1:a", both)
        ffmpeg("-i", both, "-c", "copy", copied)
        self.assertEqual(decode(copied)[0], self.pictures)

    def test_lost_and_damaged_packets_cost_only_their_gop(self) -> None:
        if ARGS.codec == "mlvc":
            self.skipTest("MLVC cannot notice a lost packet")
        first, after = keyframes()[1] + 1, keyframes()[2]
        packet = packet_starts().index(first)
        for filters in (f"noise=drop=eq(n\\,{packet})", f"noise=amount=if(eq(n\\,{packet})\\,20\\,0)"):
            with self.subTest(filters):
                broken = self.root / "broken.mkv"
                ffmpeg("-i", self.clip, "-c", "copy", "-bsf:v", filters, broken)
                pictures, log = decode(broken, ok=False)
                self.assertIn("Invalid data", log)
                self.assertEqual(pictures, {time: picture for time, picture in self.pictures.items()
                                            if not first / 25 <= time < after / 25})

    def test_truncated_file_decodes_up_to_the_cut(self) -> None:
        cut = self.root / "cut.mkv"
        cut.write_bytes(self.clip.read_bytes()[: self.clip.stat().st_size // 2])
        pictures, _ = decode(cut, ok=False)
        self.assertTrue(0 < len(pictures) < FRAMES)
        self.assertEqual(pictures, dict(list(self.pictures.items())[: len(pictures)]))

    def test_two_encoders_in_one_process(self) -> None:
        low, high = self.root / "low.mkv", self.root / "high.mkv"
        ffmpeg(*raw_input(), "-map", "0:v", *encoder("-qp", 10), low, "-map", "0:v", *encoder(), high)
        self.assertEqual(decode(high)[0], self.pictures)
        self.assertLess(low.stat().st_size, high.stat().st_size)

    def test_unsupported_requests_are_explained(self) -> None:
        output = self.root / "refused.mkv"
        missing = ("needs an engine directory" if groups() else
                   "cuda_manifest.json" if ARGS.provider == "cuda" or edge() else
                   "bundle_manifest.json" if ARGS.codec == "mlvc" and ARGS.provider != "tensorrt" else
                   "no installed TensorRT engine bundle")
        for arguments, message in (
                (["-vf", "scale=99:100", *encoder()], "must be even"),
                (encoder("-engine_dir", self.root), missing),
                (encoder("-numerics", "no.such.profile"), "no.such.profile"),
                (encoder("-nvcr_codec", "no-such-codec"), "no-such-codec"),
                *([(encoder("-numerics", "nvcr.fx.v1"), "runs under nvcr.fx.v2, not nvcr.fx.v1")] if edge() else []),
                *([(encoder("-g", 12), "multiple of 8")] if groups() else [])):
            with self.subTest(message):
                result = ffmpeg(*raw_input(2), *arguments, output, ok=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
                self.assertNotIn("numerics native", result.stderr)  # advice for engines without exact programs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bin-dir", type=Path, required=True,
                        help="directory with nvcr, nvcr-ffmpeg and nvcr-ffprobe")
    parser.add_argument("--engine-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help=f"YUV420P8 clip of at least {FRAMES} frames")
    parser.add_argument("--size", required=True)
    parser.add_argument("--codec", default="dcvc-rt", choices=("dcvc-rt", "dcvc-uf", "dcvc-rt-edge", "dcvc-uf-edge", "mlvc"))
    parser.add_argument("--provider", help="default: the codec's own")
    ARGS, rest = parser.parse_known_args()
    unittest.main(argv=[sys.argv[0], *rest])
