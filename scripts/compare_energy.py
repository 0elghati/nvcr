#!/usr/bin/env python3
"""Compare the energy of NVCR builds, or show where one build spends its time.

    compare_energy.py measure --build old=PATH/nvcr --build new=PATH/nvcr --codec dcvc-rt --engine-dir DIR \\
        --source clip.yuv --size 1920x1080 --work DIR --output result.json
    compare_energy.py stages --build new=PATH/nvcr ...   (the same options)

`measure` first checks that every build writes the same streams and pictures as the first one, then measures encoding and
decoding in random order with measure_energy.py (GPU board from NVML, CPU package from RAPL). Two clip lengths separate
start-up from the energy per frame. `stages` runs the command line's --profile. Profiling adds waits, so its times show
shares, not speed, and no energy is measured during it. Native streams only.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

UNIT = 97  # one keyframe and 96 predicted frames, which DCVC-UF codes as 12 whole groups of 8
STAGE = re.compile(r"^\[nvcr\.profile\] stage (\S+)(?: cpu_ms=([\d.]+))?(?: cuda_ms=([\d.]+))?\s*$")
COPIES = re.compile(r"^\[nvcr\.profile\] \w+ frame=.* h2d=\d+/(\d+) d2h=\d+/(\d+) ")


def parse_stages(log: str, frames: int) -> dict:
    """Milliseconds and copied bytes per frame, over all frames of the run."""
    gpu, cpu, copied = collections.Counter(), collections.Counter(), collections.Counter()
    for line in log.splitlines():
        if found := STAGE.match(line):
            name, cpu_ms, gpu_ms = found.groups()
            if cpu_ms:
                cpu[name] += float(cpu_ms)
            if gpu_ms:
                gpu[name] += float(gpu_ms)
        elif found := COPIES.match(line):
            copied["to_gpu"] += int(found[1])
            copied["to_cpu"] += int(found[2])
    if not gpu:
        raise SystemExit("the build reported no GPU stages")
    per_frame = lambda sums: {name: value / frames for name, value in sums.most_common()}
    return {"gpu_ms": per_frame(gpu), "cpu_ms": per_frame(cpu), "bytes": per_frame(copied)}


def line(energies: dict[int, list[float]]) -> tuple[float, float]:
    """(start-up, per frame) through the means of the two lengths."""
    (short, a), (long, b) = sorted((n, statistics.mean(v)) for n, v in energies.items())
    per_frame = (b - a) / (long - short)
    return a - short * per_frame, per_frame


def command(a, program, operation, source, output, qp=None, frames=None) -> list[str]:
    common = [str(program), operation, "--codec", a.codec, "--engine-dir", str(a.engine_dir), "-i", str(source), "-o", str(output)]
    if operation == "decode":
        return common
    gop = UNIT - 1 if a.codec == "dcvc-uf" else UNIT  # DCVC-UF counts the frames between keyframes
    return common + ["--numerics", "native", "-s", a.size, "-r", "50", "--qp", str(qp), "--gop-size", str(gop), "--frames", str(frames)]


def run(arguments: list[str]) -> str:
    done = subprocess.run(arguments, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace")
    if done.returncode:
        raise SystemExit(f"exit code {done.returncode}: {' '.join(arguments)}\n{done.stderr[-2000:]}")
    return done.stdout + done.stderr


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def prepare(a) -> tuple[Path, dict]:
    """The source, its first 97 frames repeated, and the streams to decode. Stops if a build's output differs."""
    width, height = (int(v) for v in a.size.split("x"))
    with a.source.open("rb") as file:
        unit = file.read(width * height * 3 // 2 * UNIT)
    if len(unit) != width * height * 3 // 2 * UNIT:
        raise SystemExit(f"{a.source} has fewer than {UNIT} frames")
    source, pictures, streams = a.work / "source.yuv", a.work / "pictures.yuv", {}
    with source.open("wb") as file:
        for _ in range(max(a.lengths) // UNIT):
            file.write(unit)
    first = next(iter(a.build))
    for name, program in a.build.items():
        for qp in a.qp:
            for frames in a.lengths:
                stream = a.work / f"{name}_{qp}_{frames}.nvcr"
                run(command(a, program, "encode", source, stream, qp, frames))
                if name == first:
                    streams[qp, frames] = stream
                elif digest(stream) != digest(streams[qp, frames]):
                    raise SystemExit(f"{name} writes another stream than {first}: QP {qp}, {frames} frames")
            shown = digest_of_pictures(a, program, streams[qp, min(a.lengths)], pictures)
            if name == first:
                streams["pictures", qp] = shown
            elif shown != streams["pictures", qp]:
                raise SystemExit(f"{name} decodes other pictures than {first}: QP {qp}")
    return source, streams


def digest_of_pictures(a, program, stream, pictures) -> str:
    run(command(a, program, "decode", stream, pictures))
    return digest(pictures)


def jobs(a, source, streams):
    for name, program in a.build.items():
        for qp in a.qp:
            for frames in a.lengths:
                yield name, "encode", qp, frames, command(a, program, "encode", source, a.work / "output.nvcr", qp, frames)
                yield name, "decode", qp, frames, command(a, program, "decode", streams[qp, frames], "/dev/null")


def measure(a, source, streams) -> list[dict]:
    import measure_energy
    sources, missing = measure_energy.open_sources()
    if absent := {"gpu_board", "cpu_package"} - sources.keys():
        raise SystemExit("; ".join(f"{n}: {missing[n]}" for n in absent))
    todo = [job for job in jobs(a, source, streams) for _ in range(a.repetitions)]
    random.Random(0).shuffle(todo)
    rows = []
    for number, (name, operation, qp, frames, arguments) in enumerate(todo, 1):
        row = measure_energy.measure(arguments, sources, missing, min_seconds=5.0, timeout_s=600)
        if row["exit_code"]:
            raise SystemExit(f"exit code {row['exit_code']}: {' '.join(arguments)}")
        row.pop("command")
        rows.append({"build": name, "operation": operation, "qp": qp, "frames": frames, **row})
        print(f"{number}/{len(todo)} {name} {operation} QP {qp}, {frames} frames: "
              f"{row['total']['gross_j'] / row['launches']:.1f} J", flush=True)
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    """Start-up and per-frame figures of each build, as means over the QPs."""
    of = {"J": lambda r: r["total"]["gross_j"], "GPU J": lambda r: r["readings"]["gpu_board"]["gross_j"],
          "CPU J": lambda r: r["readings"]["cpu_package"]["gross_j"], "s": lambda r: r["seconds"]}
    out = []
    for name, operation in dict.fromkeys((r["build"], r["operation"]) for r in rows):
        mine = [r for r in rows if (r["build"], r["operation"]) == (name, operation)]
        result = {"build": name, "operation": operation}
        for unit, value in of.items():
            fits = []
            for qp in sorted({r["qp"] for r in mine}):
                energies = collections.defaultdict(list)
                for r in mine:
                    if r["qp"] == qp:
                        energies[r["frames"]].append(value(r) / r["launches"])
                fits.append(line(energies))
            result[unit] = {"start_up": statistics.mean(f[0] for f in fits), "per_frame": statistics.mean(f[1] for f in fits)}
        out.append(result)
    return sorted(out, key=lambda r: r["operation"])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("measure", "stages"))
    p.add_argument("--build", action="append", required=True, metavar="NAME=NVCR", help="the first one is the reference")
    p.add_argument("--codec", choices=("dcvc-rt", "dcvc-uf"), required=True)
    p.add_argument("--engine-dir", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True, help="raw 8-bit 4:2:0")
    p.add_argument("--size", required=True, help="WIDTHxHEIGHT")
    p.add_argument("--qp", type=int, nargs="+", default=[21, 42])
    p.add_argument("--lengths", type=int, nargs=2, default=[97, 970])
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument("--work", type=Path, required=True, help="an existing directory for clips and streams, best in memory")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.build = dict(b.split("=", 1) for b in a.build)
    if any(n < UNIT or n % UNIT for n in a.lengths) or a.lengths[0] == a.lengths[1]:
        p.error(f"--lengths needs two different multiples of {UNIT}")
    source, streams = prepare(a)
    if a.action == "stages":
        frames = max(a.lengths)
        result = [{"build": name, "operation": operation, "qp": qp, **parse_stages(run([*arguments, "--profile"]), frames)}
                  for name, operation, qp, length, arguments in jobs(a, source, streams) if length == frames]
        for r in result:
            print(f"{r['build']} {r['operation']} QP {r['qp']}, ms per frame")
            for kind in ("gpu_ms", "cpu_ms"):
                for stage, value in r[kind].items():
                    print(f"  {kind[:3].upper()} {stage:32s} {value:8.3f}")
    else:
        rows = measure(a, source, streams)
        result = {"summary": summarize(rows), "runs": rows}
        for r in result["summary"]:
            print(f"{r['operation']} {r['build']:12s} {r['J']['per_frame']:.3f} J per frame (GPU {r['GPU J']['per_frame']:.3f}, "
                  f"CPU {r['CPU J']['per_frame']:.3f}), {1 / r['s']['per_frame']:.1f} frames/s, start-up {r['J']['start_up']:.1f} J")
    a.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
