#!/usr/bin/env python3
"""Disposable OCI prototype for engine bundles (issue #284): builds two layouts, measures both on localhost.

usage: oci_prototype.py --oras BIN --registry BIN --work NEW_DIR --model DIR [--old-model DIR] ARCHIVE ARCHIVE

ARCHIVE is an output of package_engine_bundle.sh, which is what the releases hold, for two picture sizes of one codec.
DIR is that codec's model directory for all GPUs and sizes (scripts/backends/cuda_bundle.py); --old-model is an
earlier version of it. A second run must print the same digests. Nothing leaves the machine, and nothing is
written outside NEW_DIR.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nvcr_artifacts as artifacts  # noqa: E402

MANIFEST = "application/vnd.oci.image.manifest.v1+json"
INDEX = "application/vnd.oci.image.index.v1+json"
NVCR = "application/vnd.nvcr."
KEY = "io.github.0elghati.nvcr."
TABLES = ("_entropy.bin", "_quant.bin", "_frame_manifest.json", "tables.bin")
UPSTREAM = {"dcvcrt": "1feb52a592a9ff2c4e4ba2e5122e2da49a211466", "dcvcuf": "cbdae87a5445114cdc7f48816da63ea80bdeac40"}
TAR = ["tar", "--sort=name", "--mtime=UTC 1970-01-01", "--owner=0", "--group=0", "--numeric-owner", "--mode=u=rwX,go=rX"]


def run(*command, **options) -> str:
    result = subprocess.run([str(part) for part in command], capture_output=True, text=True, **options)
    if result.returncode:
        raise RuntimeError(f"{command[0]} failed: {result.stderr.strip()[-400:]}")
    return result.stdout


def du(path: Path) -> int:
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def tree(root: Path) -> dict[str, str]:
    files = [file for file in root.rglob("*") if file.is_file()]
    with ThreadPoolExecutor(4) as pool:
        return dict(zip((file.relative_to(root).as_posix() for file in files), pool.map(artifacts.sha256, files)))


def layer_of(name: str) -> str:
    """The layer of a file. Only plans and manifest depend on the GPU and the picture size."""
    file = name.rsplit("/", 1)[-1]
    if ".det" in file:
        return "native-programs"  # of an older exact path; the model directory has none
    if "/normative/" in name:
        return "programs"
    if file.endswith(".fp16"):
        return "fp16"
    if file.endswith(TABLES):
        return "tables"
    if "/third_party/" in name or file == "LICENSE":
        return "licenses"
    # The lists of digests change with any file, so they must not drag the plans along.
    return "plans" if ".plan" in file or file == "stages.json" else "manifest"


class Layout:
    """An OCI image layout folder with stable bytes: no times, sorted keys."""

    def __init__(self, path: Path):
        self.path, self.refs = path, {}
        (path / "blobs/sha256").mkdir(parents=True)
        (path / "oci-layout").write_text('{"imageLayoutVersion":"1.0.0"}')

    def blob(self, source: bytes | Path, media_type: str, **annotations: str) -> dict:
        data = isinstance(source, bytes)
        digest = hashlib.sha256(source).hexdigest() if data else artifacts.sha256(source)
        target = self.path / "blobs/sha256" / digest
        if not target.exists():
            target.write_bytes(source) if data else os.link(source, target)
        size = len(source) if data else source.stat().st_size
        titled = {f"org.opencontainers.image.{key}": value for key, value in annotations.items()}
        return {"mediaType": media_type, "digest": f"sha256:{digest}", "size": size,
                **({"annotations": titled} if titled else {})}

    def json(self, document: dict, media_type: str) -> dict:
        return self.blob(json.dumps(document, sort_keys=True, separators=(",", ":")).encode(), media_type)

    def artifact(self, tag: str, kind: str, config: dict, layers: list[dict], annotations: dict, **extra) -> None:
        config = self.json(config, f"{NVCR}{kind}.config.v1+json")
        entry = self.json({"schemaVersion": 2, "mediaType": MANIFEST, "artifactType": f"{NVCR}{kind}.v1",
                           "config": config, "layers": layers, "annotations": annotations, **extra}, MANIFEST)
        self.refs[tag] = {**entry, "artifactType": f"{NVCR}{kind}.v1", "annotations": annotations}

    def finish(self) -> None:
        """Adds the catalogue: one index that repeats every artifact's annotations."""
        catalog = self.json({"schemaVersion": 2, "mediaType": INDEX, "artifactType": f"{NVCR}catalog.v1",
                             "manifests": [entry for tag, entry in self.refs.items() if not tag.startswith("provenance")]}, INDEX)
        self.refs["catalog"] = catalog
        tagged = [{**entry, "annotations": {**entry.get("annotations", {}), "org.opencontainers.image.ref.name": tag}}
                  for tag, entry in self.refs.items()]
        (self.path / "index.json").write_text(json.dumps(
            {"schemaVersion": 2, "mediaType": INDEX, "manifests": tagged}, sort_keys=True))


def pack(source: Path, files: list[str], target: Path) -> Path:
    listing = target.with_suffix(".list")
    listing.write_text("".join(f"{name}\n" for name in sorted(files)))
    with target.open("wb") as output:
        tar = subprocess.Popen([*TAR, "-C", source, "-T", listing, "-cf", "-"], stdout=subprocess.PIPE)
        subprocess.run(["gzip", "-n", "-6"], stdin=tar.stdout, stdout=output, check=True)
        if tar.wait():
            raise RuntimeError(f"tar failed for {target}")
    return target


def build(work: Path, trees: dict[str, Path], hashes: dict[str, dict[str, str]], archives: dict[str, Path]) -> dict:
    """Writes the layout folders 'single' (one archive as one layer) and 'layered' (shared content apart)."""
    jobs: dict[str, object] = {}
    (work / "layers").mkdir(parents=True)
    with ThreadPoolExecutor(4) as pool:
        def submit(tag: str, names: list[str], label: str) -> str:
            content = hashlib.sha256(json.dumps([(name, hashes[tag][name]) for name in sorted(names)]).encode()).hexdigest()
            key = f"{label}-{content[:12]}"
            if key not in jobs:
                jobs[key] = pool.submit(pack, trees[tag], names, work / "layers" / f"{key}.tar.gz")
            return key
        parts: dict[str, dict[str, str]] = {}
        for tag in trees:
            groups: dict[str, list[str]] = {}
            for name in hashes[tag]:
                groups.setdefault(layer_of(name), []).append(name)
            parts[tag] = {label: submit(tag, names, label) for label, names in sorted(groups.items())}
            if tag not in archives:
                parts[tag]["archive"] = submit(tag, list(hashes[tag]), "archive")
    layouts = {"single": Layout(work / "single"), "layered": Layout(work / "layered")}
    for tag, tree_root in trees.items():
        path = next(file for file in tree_root.glob("*/*") if file.name in ("engine_manifest.json", "cuda_manifest.json"))
        manifest, codec = json.loads(path.read_text()), path.parent.name
        about = {"org.opencontainers.image.licenses": "MIT",
                 "org.opencontainers.image.source": "https://github.com/0elghati/nvcr",
                 KEY + "codec": codec, KEY + "model": manifest["model_profile_id"]}
        if tag in archives:
            kind = "engine"
            about |= {KEY + "numerics": "native,nvcr.fx.v1", KEY + "target": manifest["target_profile_id"],
                      KEY + "hardware": manifest.get("hardware_compatibility", "exact"),
                      KEY + "compute-capability": f"{manifest['compute_capability_major']}.{manifest['compute_capability_minor']}",
                      KEY + "cuda": str(manifest["cuda_runtime_version"]),
                      KEY + "tensorrt": ".".join(str(manifest[f"tensorrt_version_{part}"]) for part in ("major", "minor", "patch")),
                      KEY + "profile": manifest["optimization_point"],
                      **{KEY + f"visible-{end}": "x".join(map(str, manifest["visible_dimensions"][end])) for end in ("minimum", "maximum")}}
        else:
            kind = "model"
            about |= {KEY + "numerics": manifest["numerics_profile"], KEY + "target": "nvidia-ampere-plus",
                      KEY + "shape": manifest["shape_profile"]}
        files = {label: jobs[key].result() for label, key in parts[tag].items()}
        archive = archives.get(tag) or files.pop("archive")
        single, layered = layouts["single"], layouts["layered"]
        single.artifact(tag, kind, manifest, [single.blob(archive, f"{NVCR}bundle.v1.tar+gzip", title=f"{tag}.tar.gz")], about)
        layered.artifact(tag, kind, manifest, [layered.blob(file, f"{NVCR}{label}.v1.tar+gzip", title=f"{label}.tar.gz")
                                               for label, file in files.items()], about)
        # Attached, not a layer: a client finds it from the artifact's digest and can skip it.
        record = {"upstream": "https://github.com/microsoft/DCVC", "commit": UPSTREAM[codec], "files": hashes[tag]}
        for layout in layouts.values():
            subject = {key: layout.refs[tag][key] for key in ("mediaType", "digest", "size")}
            layout.artifact(f"provenance-{tag}", "provenance", {}, [layout.json(record, f"{NVCR}provenance.v1+json")], {}, subject=subject)
    for layout in layouts.values():
        layout.finish()
    return layouts


class Link:
    """A proxy on localhost that counts bytes both ways and limits the speed of what the client receives."""

    def __init__(self, port: int, bytes_per_second: float):
        self.rate, self.port, self.up, self.down, self.free, self.lock = bytes_per_second, port, 0, 0, 0.0, threading.Lock()
        self.swap: tuple[bytes, bytes] | None = None  # what a dishonest registry would change
        self.server = socket.create_server(("127.0.0.1", 0))
        self.address = f"localhost:{self.server.getsockname()[1]}"
        threading.Thread(target=self.accept, daemon=True).start()

    def accept(self) -> None:
        while True:
            client = self.server.accept()[0]
            upstream = socket.create_connection(("127.0.0.1", self.port))
            threading.Thread(target=self.copy, args=(client, upstream, "up"), daemon=True).start()
            threading.Thread(target=self.copy, args=(upstream, client, "down"), daemon=True).start()

    def copy(self, source: socket.socket, target: socket.socket, way: str) -> None:
        try:
            while data := source.recv(1 << 18):
                with self.lock:
                    setattr(self, way, getattr(self, way) + len(data))
                    self.free = max(self.free, time.monotonic()) + (len(data) / self.rate if way == "down" else 0)
                    wait = self.free - time.monotonic()
                if self.swap and way == "down":
                    data = data.replace(*self.swap)
                if way == "down" and wait > 0:
                    time.sleep(wait)
                target.sendall(data)
        except OSError:
            pass
        for end in (source, target):
            try:
                end.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class Bench:
    def __init__(self, args: argparse.Namespace, layout: Layout, name: str):
        self.oras, self.layout, self.name = args.oras, layout, name
        self.work = args.work / f"run-{name}"
        self.storage = self.work / "registry"
        self.storage.mkdir(parents=True)
        with socket.create_server(("127.0.0.1", 0)) as probe:
            port = probe.getsockname()[1]
        config = self.work / "registry.yml"
        config.write_text(f"version: 0.1\nlog: {{level: error}}\nstorage: {{filesystem: {{rootdirectory: {self.storage}}}}}\n"
                          f"http: {{addr: '127.0.0.1:{port}'}}\n")
        self.process = subprocess.Popen([args.registry, "serve", config], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                        env={**os.environ, "OTEL_TRACES_EXPORTER": "none"})
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port)).close()
                break
            except OSError:
                time.sleep(0.05)
        self.link = Link(port, args.mbit * 125000)
        self.repository = f"{self.link.address}/nvcr/bundles"

    def measured(self, action) -> dict:
        self.link.up = self.link.down = 0
        start = time.monotonic()
        action()
        return {"seconds": round(time.monotonic() - start, 2), "sent": self.link.up, "received": self.link.down}

    def digest(self, tag: str) -> str:
        return self.layout.refs[tag]["digest"]

    def pull(self, tag: str, cache: Path, target: Path, *options: str, wait: bool = True):
        command = [self.oras, "pull", "--no-tty", *options, "-o", target, f"{self.repository}@{self.digest(tag)}"]
        env = {**os.environ, "ORAS_CACHE": str(cache)}
        if wait:
            return run(*command, env=env)
        return subprocess.Popen(command, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def push_all(self) -> dict:
        result = {}
        for tag in self.layout.refs:
            before = du(self.storage)
            result[tag] = self.measured(lambda: run(self.oras, "cp", "--no-tty", "--from-oci-layout",
                                                    f"{self.layout.path}:{tag}", f"{self.repository}:{tag}"))
            result[tag] = {"seconds": result[tag]["seconds"], "sent": result[tag]["sent"], "stored": du(self.storage) - before}
        return result

    def refused(self, action, path: Path | None = None, swap: tuple[bytes, bytes] | None = None) -> str:
        """The error of an action that must fail: one byte of path is wrong, or the registry's answers are changed."""
        original = path.read_bytes() if path else b""
        if path:
            path.chmod(0o644)
            path.unlink()  # the blob may be a hard link
            path.write_bytes(original[:-9] + bytes([original[-9] ^ 1]) + original[-8:])
        self.link.swap = swap
        try:
            action()
        except RuntimeError as error:
            return " ".join(str(error).replace(str(self.work), "").split())[-300:]
        finally:
            self.link.swap = None
            if path:
                path.write_bytes(original)
        raise AssertionError(f"changed content was accepted: {path or swap}")


def unpack(pulled: Path, target: Path) -> Path:
    target.mkdir(parents=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda file: run("tar", "-xzf", file, "-C", target), pulled.glob("*.tar.gz")))
    return target


def measure(bench: Bench, archives: dict[str, Path], hashes: dict[str, dict[str, str]]) -> dict:
    result = {"push": bench.push_all()}
    first, second = archives
    catalog = f"http://{bench.link.address}/v2/nvcr/bundles/manifests/catalog"

    def fetch() -> bytes:
        with urllib.request.urlopen(urllib.request.Request(catalog, headers={"Accept": INDEX})) as response:
            return response.read()
    starts = [bench.measured(lambda: run(bench.oras, "manifest", "fetch", f"{bench.repository}:catalog")) for _ in range(5)]
    received = bench.measured(fetch)["received"]
    listed = json.loads(fetch())["manifests"]
    assert all(KEY + "codec" in entry["annotations"] for entry in listed), "the catalogue lacks capabilities"
    result["inspect"] = {"catalog_bytes": len(fetch()), "entries": len(listed),
                         "oras_seconds": statistics.median(item["seconds"] for item in starts),
                         "received": received}

    pulls, caches, folders, unpacked = {}, bench.work / "cache", {}, set()

    def layers(tag: str) -> list[dict]:
        return json.loads((bench.layout.path / "blobs/sha256" / bench.digest(tag)[7:]).read_text())["layers"]

    def step(label: str, tag: str, cache: str) -> None:
        folders[label] = tag, bench.work / "pulled" / str(len(folders))
        pulls[label] = bench.measured(lambda: bench.pull(tag, caches / cache, folders[label][1]))

    def install(label: str) -> Path:
        tag, pulled = folders[label]
        root = unpack(pulled, bench.work / "installed" / pulled.name)
        return next(root.iterdir()) if bench.name == "single" and tag in archives else root

    def check(label: str, root: Path | None = None) -> None:
        """What was pulled must be the packed layers, and unpack to the source's files."""
        tag, pulled = folders[label]
        assert {f"sha256:{digest}" for digest in tree(pulled).values()} == {layer["digest"] for layer in layers(tag)}, label
        if tag not in unpacked:
            unpacked.add(tag)
            assert tree(root or install(label)) == hashes[tag], f"{label}: installed files differ from the source"
            shutil.rmtree(bench.work / "installed" / pulled.name)
        shutil.rmtree(pulled)

    step("model, empty cache", "model", "model")
    step("bundle, empty cache", first, "main")
    step("same bundle again", first, "main")
    step("second size", second, "main")
    result["cache_bytes"] = du(caches / "main")
    step("bundle after the model", first, "model")
    if "model-old" in hashes:
        step("(old model)", "model-old", "update")
        step("model update", "model", "update")
    start = time.monotonic()
    root = install("bundle, empty cache")
    artifacts.validate_engine_bundle(next(root.glob("*/engine_manifest.json")).parent)
    pulls["bundle, empty cache"]["unpack_validate_seconds"] = round(time.monotonic() - start, 2)
    check("bundle, empty cache", root)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(check, list(folders)[:1] + list(folders)[2:]))
    result["pull"] = pulls

    # Stop a pull after 60 % of its bytes, then repeat it: with ORAS's default of parallel layers, and one by one.
    total = pulls["bundle, empty cache"]["received"]
    result["resume"] = {"full": total}
    for label, options in (("parallel", ()), ("one by one", ("--concurrency", "1"))):
        cache, target = caches / f"resume-{label}", bench.work / "pulled" / f"resume-{label}"
        bench.link.down = 0
        process = bench.pull(first, cache, target, *options, wait=False)
        while bench.link.down < 0.6 * total:
            assert process.poll() is None, "the pull ended before it could be stopped"
            time.sleep(0.02)
        process.kill()
        process.wait()
        time.sleep(0.3)
        stopped = bench.link.down
        again = bench.measured(lambda: bench.pull(first, cache, target, *options))
        result["resume"][label] = {"stopped_at": stopped, "second_try": again["received"]}
        shutil.rmtree(cache), shutil.rmtree(target)

    if bench.name == "single":  # today's client and curl, with the same archive over the same link
        digest = artifacts.sha256(archives[first])
        url, file = f"http://{bench.link.address}/v2/nvcr/bundles/blobs/sha256:{digest}", bench.work / archives[first].name
        today = bench.measured(lambda: artifacts.download_file(url, file))
        start = time.monotonic()
        assert artifacts.sha256(file) == digest
        artifacts.extract_engine_archive(file, bench.work / "today")
        today["unpack_validate_seconds"] = round(time.monotonic() - start, 2)
        with file.open("r+b") as stream:
            stream.truncate(int(0.6 * file.stat().st_size))
        resumed = bench.measured(lambda: run("curl", "-sfL", "-C", "-", "-o", file, url))
        assert artifacts.sha256(file) == digest
        result["today"] = {**today, "curl_resume_received": resumed["received"]}

    folder = bench.work / "export"
    exported = bench.measured(lambda: run(bench.oras, "cp", "--no-tty", "-r", f"{bench.repository}@{bench.digest(first)}",
                                          "--to-oci-layout", f"{folder}:{first}"))
    subjects = [run(bench.oras, "discover", "--format", "json", *place, f"{where}@{bench.digest(first)}")
                for place, where in ((["--oci-layout"], folder), ([], bench.repository))]
    assert all(bench.digest(f"provenance-{first}") in found for found in subjects), "provenance is not found from the bundle"
    offline = lambda: run(bench.oras, "pull", "--no-tty", "--oci-layout", "-o", bench.work / "offline",
                          f"{folder}@{bench.digest(first)}")
    imported = bench.measured(offline)
    assert imported["received"] == 0, "the offline import used the network"
    assert {f"sha256:{digest}" for digest in tree(bench.work / "offline").values()} == {layer["digest"] for layer in layers(first)}
    result["folder"] = {"export_seconds": exported["seconds"], "received": exported["received"], "bytes": du(folder),
                        "import_seconds": imported["seconds"]}

    small = min(layers(first), key=lambda item: item["size"])["digest"][7:]
    stored = lambda digest: bench.storage / "docker/registry/v2/blobs/sha256" / digest[:2] / digest / "data"
    empty = lambda: bench.pull(first, bench.work / f"cache-{time.monotonic_ns()}", bench.work / "refused")
    result["refused"] = {
        "layer in the registry": bench.refused(empty, stored(small)),
        "manifest in the registry": bench.refused(empty, stored(bench.digest(first)[7:])),
        "manifest on the way": bench.refused(empty, swap=(b"-ubuntu2404", b"-ubuntu2405")),
        "layer in the folder": bench.refused(offline, folder / "blobs/sha256" / small),
        "layer in the cache": bench.refused(lambda: bench.pull(first, caches / "main", bench.work / "refused"),
                                            next((caches / "main").rglob(small))),
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--oras", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True, help="CNCF Distribution registry 3")
    parser.add_argument("--work", type=Path, required=True, help="new folder; needs about 20 times the size of an archive")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--old-model", type=Path)
    parser.add_argument("--mbit", type=float, default=2000, help="speed of the simulated link")
    parser.add_argument("archives", type=Path, nargs=2)
    args = parser.parse_args()
    args.work.mkdir(parents=True)
    archives = {path.name.removesuffix(".tar.gz").removeprefix("nvcr-engines-"): path for path in args.archives}
    with ThreadPoolExecutor(4) as pool:
        extracted = pool.map(lambda item: artifacts.extract_engine_archive(item[1], args.work / "extract" / item[0]).parent,
                             archives.items())
        trees = dict(zip(archives, extracted))
        codec = next(next(iter(trees.values())).glob("*/engine_manifest.json")).parent
        models = {"model": args.model} | ({"model-old": args.old_model} if args.old_model else {})
        for tag, source in models.items():
            target = args.work / "extract" / tag / codec.name
            shutil.copytree(source, target)
            shutil.copy2(codec / "LICENSE", target)
            shutil.copytree(codec / "third_party", target / "third_party")
        trees = {tag: args.work / "extract" / tag for tag in models} | trees
        hashes = dict(zip(trees, pool.map(tree, trees.values())))
    layouts = build(args.work / "build", trees, hashes, archives)
    layers = sorted((args.work / "build/layers").glob("*.tar.gz"))
    report = {"archives": {tag: path.stat().st_size for tag, path in archives.items()},
              "files": {tag: sum((trees[tag] / name).stat().st_size for name in hashes[tag]) for tag in trees},
              "layers": {path.name.removesuffix(".tar.gz"): path.stat().st_size for path in layers},
              "digests": {name: {tag: entry["digest"] for tag, entry in layouts[name].refs.items()} for name in layouts}}
    sample = next(path for path in layers if path.name.startswith("tables-")).read_bytes()
    report["same_digest_with_other_gzip"] = gzip.compress(gzip.decompress(sample), 6, mtime=0) == sample
    for name in layouts:
        bench = Bench(args, layouts[name], name)
        try:
            report[name] = measure(bench, archives, hashes)
        finally:
            bench.process.terminate()
            bench.process.wait()
            shutil.rmtree(bench.work)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
