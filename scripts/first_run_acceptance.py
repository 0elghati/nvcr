#!/usr/bin/env python3
"""Prove that a new user can install a release package and use it offline.

Installs a local release archive in a clean Ubuntu 24.04 container by running
the README quick start as written, cuts the container's network, and encodes and
decodes again under strace. The run fails on network access, on paths outside
the installed package and its engines, and on any model export or engine build.
Cases that must fail are checked for their message.

The container reaches GitHub's host names, but a second container answers them:
the release under test is not published yet, and nothing else may be reached.
Engine catalogs are the live ones; an engine archive must match its catalog
digest.

Needs Docker with the NVIDIA runtime, and CUDA 12.8 and TensorRT 10.9 on the
host. Those two are the quick start's stated prerequisites, so their libraries
are the only host files the container sees. The linux-x86_64-cuda package needs
neither, and the container then has nothing of NVIDIA's but the driver. FFmpeg is in
that package, and its pictures must be those of nvcr. The model files can come from a folder that is not published yet (--model-release).
Exit status: 0 pass, 1 fail.
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import re
import shutil
import ssl
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "nvcr.first-run-acceptance.v1"
REPOSITORY = "0elghati/nvcr"
IMAGE = "nvcr-first-run:ubuntu24.04"
# The first four packages are the quick start's prerequisites; openssl and strace
# serve this check.
DOCKERFILE = """FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends \\
    ca-certificates curl python3 tar openssl strace && rm -rf /var/lib/apt/lists/* \\
    && useradd --create-home --shell /bin/bash user
"""
CUDA_LIBRARIES = "/usr/local/cuda-12.8/targets/x86_64-linux/lib"
TENSORRT_LIBRARIES = "/usr/lib/x86_64-linux-gnu"
HOME = "/home/user"
PREFIX = f"{HOME}/.local/nvcr"
ENGINES = f"{HOME}/.local/share/nvcr/engines"
WORK = f"{HOME}/nvcr-example"
CASES = f"{HOME}/cases"
DRIVER_CACHE = f"{HOME}/.nv"
SYSTEM = ("/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc", "/proc", "/sys", "/dev", "/run", "/var/run")
# What the NVIDIA driver and Python look for in every program: the driver's settings
# and kernel cache (checked to be empty), its multi-process service, and the user's
# own Python packages.
SYSTEM_LOOKUPS = (DRIVER_CACHE, "/tmp/nvidia-mps/control", f"{HOME}/.local/lib/python3.12/site-packages")
CATALOG = "nvcr-engine-catalog.json"
HOSTS = ("api.github.com", "raw.githubusercontent.com", "github.com")

BUILD_TOOLS = {
    "trtexec", "nvcc", "ptxas", "cc", "c++", "gcc", "g++", "clang", "ld", "as", "make", "ninja",
    "cmake", "git", "pip", "pip3", "curl", "wget", "apt", "apt-get",
}
# TensorRT opens its builder resource only to build an engine; the others compile
# kernels or read exported models.
BUILD_FILES = re.compile(
    r"libnvinfer_builder_resource|libnvonnxparser|libnvrtc|ptxjitcompiler|"
    r"/scripts/backends/|\.onnx$|\.pth(\.tar)?$")
MODIFYING_CALLS = {
    "mkdir", "mkdirat", "rmdir", "unlink", "unlinkat", "rename", "renameat", "renameat2", "link",
    "linkat", "symlink", "symlinkat", "truncate", "chmod", "fchmodat", "mknod", "mknodat", "creat",
}
TWO_PATH_CALLS = {"rename", "renameat", "renameat2", "link", "linkat"}
SOCKET_CALLS = {"socket", "connect", "bind", "sendto", "sendmsg"}
CALL = re.compile(r"^(?:\d+\s+)?(\w+)\((.*)$")
PATH = re.compile(r'(?:(?:AT_FDCWD|\d+)<([^>]*)>, )?"((?:[^"\\]|\\.)*)"')


# ---------------------------------------------------------------- pure helpers

def quick_start(readme: str, sections: list[str]) -> str:
    """The bash blocks of the named README sections, in order, as one session."""
    script = []
    for section in sections:
        parts = re.split(rf"^#+ {re.escape(section)}$", readme, flags=re.M)
        if len(parts) != 2:
            raise SystemExit(f"first-run: README has no single section '{section}'")
        blocks = re.findall(r"^```bash\n(.*?)^```$", re.split(r"^#+ ", _hide_code_comments(parts[1]),
                                                             flags=re.M)[0], flags=re.M | re.S)
        if not blocks:
            raise SystemExit(f"first-run: README section '{section}' has no bash commands")
        script += [block.replace("\0", "#") for block in blocks]
    return "\n".join(script)


def _hide_code_comments(text: str) -> str:
    """Keep shell comments in code blocks from looking like headings."""
    return re.sub(r"^```.*?^```$", lambda match: re.sub(r"^#", "\0", match[0], flags=re.M), text,
                  flags=re.M | re.S)


def wanted_engines(script: str) -> list[tuple[str, str]]:
    """The (engine release, profile) pairs that a script's install commands ask for."""
    releases = {"dcvcrt": "engine-assets", "dcvcuf": "engine-assets-dcvcuf",
                "mlvc": "engine-assets-mlvc"}
    wanted = []
    for line in script.replace("\\\n", " ").splitlines():
        profiles = re.search(r"--profile((?: +[\w.]+)+)", line)
        if "install" not in line or not profiles:
            continue
        backend = re.search(r"--backend +([\w-]+)", line)
        release = re.search(r"--asset-release +([\w-]+)", line)
        name = release[1] if release else releases[backend[1] if backend else "dcvcrt"]
        wanted += [(name, profile) for profile in profiles[1].split()]
    return wanted


def under(path: str, roots: tuple[str, ...]) -> bool:
    return any(path == root or path.startswith(root + "/") for root in roots)


def trace_violations(trace: str, *, only_program: str | None = None, driver_compiles: bool = False) -> list[str]:
    """What a traced offline command did that an installed NVCR must not do.

    only_program: the one program the command may execute (NVCR itself starts none).
    driver_compiles: the model files have portable kernels, which the driver compiles for its GPU.
    """
    allowed = (*SYSTEM, PREFIX, ENGINES, WORK, CASES, *SYSTEM_LOOKUPS)
    found: list[str] = []
    for line in trace.splitlines():
        call = CALL.match(line)
        if not call:
            continue
        name, arguments = call.groups()
        if name in SOCKET_CALLS:
            if "AF_INET" in arguments:
                found.append(f"network: {name}({arguments[:120]}")
            if 'sun_path="' not in arguments:  # not a socket file
                continue
        paths = [os.path.normpath(os.path.join(directory or HOME, path))
                 for directory, path in PATH.findall(arguments) if path]
        if name.startswith("symlink"):  # its first argument is text, not a path that is opened
            paths = paths[1:]
        for path in paths[:2 if name in TWO_PATH_CALLS else 1]:
            path = path if not path.startswith("//") else path[1:]
            # Resolving a path visits the folders above it.
            if not under(path, allowed) and not any(under(root, (path,)) for root in allowed) \
                    and path != "/":
                found.append(f"path outside the installation: {name} {path}")
            built = BUILD_FILES.search(path)
            if built and not (driver_compiles and built[0] == "ptxjitcompiler") and not name.startswith(("readlink", "stat", "newfstatat")):
                found.append(f"model export or engine build: {name} {path}")
            writes = name in MODIFYING_CALLS or re.search(r"O_WRONLY|O_RDWR|O_CREAT", arguments)
            if writes and under(path, (PREFIX, ENGINES)):
                found.append(f"installation changed: {name} {path}")
            if name.startswith("execve"):
                if os.path.basename(path) in BUILD_TOOLS:
                    found.append(f"build or download tool: {path}")
                elif only_program and path != only_program:
                    found.append(f"unexpected program: {path}")
    return list(dict.fromkeys(found))


def describe_stream(data: bytes) -> dict[str, Any]:
    """Header of a .nvcr file and of its first access unit (docs/bitstream.md)."""
    if data[:4] != b"NVCS" or data[4] != 2:
        raise ValueError("not an NVCS version 2 file")

    def varint(offset: int) -> tuple[int, int]:
        value = shift = 0
        while True:
            byte = data[offset]
            offset += 1
            value |= (byte & 0x7F) << shift
            shift += 7
            if byte < 0x80:
                return value, offset

    size, offset = varint(8)
    _, offset = varint(offset + 1)
    unit = data[offset:offset + size]
    if unit[:4] != b"NVAU":
        raise ValueError("the first record is not an NVAU access unit")
    description: dict[str, Any] = {"container": "NVCS 2", "bytes": len(data),
                                   "access_unit": f"NVAU {struct.unpack_from('<H', unit, 4)[0]}"}
    if description["access_unit"] == "NVAU 1":
        model_size, _, width, height, qp = struct.unpack_from("<HHIII", unit, 8)
        description |= {"width": width, "height": height, "qp": qp,
                        "model": unit[32:32 + model_size].decode("ascii"), "numerics": "native"}
    else:
        profile = re.search(rb"nvcr\.\w+\.v\d+", unit)
        description["numerics"] = profile[0].decode() if profile else "unknown"
    return description


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# --------------------------------------------------- the stand-in for GitHub

class Mirror(http.server.BaseHTTPRequestHandler):
    routes: dict[str, dict[str, Any]] = {}

    def do_GET(self) -> None:
        url = f"https://{self.headers['Host']}{self.path}"
        route = self.routes.get(url)
        print(json.dumps({"url": url, "known": route is not None}), flush=True)
        if route is None:
            self.send_error(404)
            return
        if "json" in route:
            body = json.dumps(route["json"]).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        path = Path(route["file"])
        self.send_response(200)
        self.send_header("Content-Length", str(path.stat().st_size))
        self.end_headers()
        with path.open("rb") as stream:
            if route.get("damaged"):
                block = bytearray(stream.read(1 << 20))
                block[len(block) // 2] ^= 0xFF
                self.wfile.write(block)
            shutil.copyfileobj(stream, self.wfile, 1 << 20)

    def log_message(self, *_: object) -> None:
        pass


def serve(directory: Path) -> None:
    Mirror.routes = json.loads((directory / "routes.json").read_text(encoding="utf-8"))
    server = http.server.ThreadingHTTPServer(("", 443), Mirror)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(directory / "tls" / "cert.pem", directory / "tls" / "key.pem")
    server.socket = context.wrap_socket(server.socket, server_side=True)
    server.serve_forever()


# ------------------------------------------------------------- the check itself

def run(*command: str, check: bool = True, **options: Any) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, text=True, capture_output=True, check=False, **options)
    if check and result.returncode:
        raise SystemExit(f"first-run: {' '.join(command[:6])} failed: {result.stderr.strip()}")
    return result


def github_json(url: str) -> dict[str, Any]:
    with urlopen(Request(url, headers={"User-Agent": "nvcr-first-run"}), timeout=60) as response:
        return json.load(response)


def release(tag: str, names: list[str]) -> dict[str, Any]:
    base = f"https://github.com/{REPOSITORY}/releases/download/{tag}"
    return {"tag_name": tag, "draft": False, "prerelease": False,
            "assets": [{"name": name, "browser_download_url": f"{base}/{name}"} for name in names]}


class Check:
    """The package for CUDA and TensorRT."""

    family = "linux-x86_64-nvidia"
    section = "Run NVCR on Linux"
    driver_compiles = False
    driver_capabilities = "compute,utility"

    def __init__(self, options: argparse.Namespace, scratch: Path) -> None:
        self.options = options
        self.scratch = scratch
        self.name = f"nvcr-first-run-{os.getpid()}"
        # The user's machine, one without GPU, CUDA and TensorRT, and the stand-in for GitHub.
        self.client, self.bare, self.mirror = (f"{self.name}-{role}" for role in ("user", "bare", "github"))
        self.failures: list[str] = []
        self.steps: list[dict[str, Any]] = []
        package = options.package.resolve()
        matched = re.fullmatch(rf"nvcr-(v[^-]+)-{self.family}\.tar\.gz", package.name)
        if not matched or not package.is_file():
            raise SystemExit(f"first-run: {package} is not an nvcr-vX.Y.Z-{self.family}.tar.gz archive")
        self.package, self.tag = package, matched[1]
        sections = options.section or [self.section]
        self.script = quick_start((ROOT / "README.md").read_text(encoding="utf-8"), sections)
        self.routes: dict[str, dict[str, Any]] = {}
        self.mounts: list[str] = []
        self.result: dict[str, Any] = {
            "schema": SCHEMA,
            "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "package": {"file": package.name, "sha256": sha256(package)},
            "quick_start": {"sections": sections,
                            "sha256": hashlib.sha256(self.script.encode()).hexdigest()},
        }

    def expect(self, condition: bool, failure: str) -> bool:
        if not condition:
            self.failures.append(failure)
        return condition

    # -- what the stand-in serves

    def add_file(self, url: str, path: Path, **extra: Any) -> None:
        inside = f"/files/{len(self.mounts)}"
        self.mounts.append(f"{path}:{inside}:ro")
        self.routes[url] = {"file": inside, **extra}

    def add_release(self, document: dict[str, Any], files: dict[str, Path], **extra: Any) -> None:
        self.routes[f"https://api.github.com/repos/{REPOSITORY}/releases/tags/"
                    f"{document['tag_name']}"] = {"json": document}
        for asset in document["assets"]:
            if asset["name"] in files:
                damaged = extra if asset["name"].endswith(".tar.gz") else {}
                self.add_file(asset["browser_download_url"], files[asset["name"]], **damaged)

    def engine_archive(self, entry: dict[str, Any], url: str) -> Path:
        for path in self.options.engine_archive:
            if path.name == entry["filename"] and sha256(path) == entry["sha256"]:
                return path.resolve()
        cached = self.options.cache_dir / entry["sha256"] / entry["filename"]
        if not cached.is_file():
            print(f"Downloading {entry['filename']} ({entry['size_bytes'] >> 20} MiB)", flush=True)
            cached.parent.mkdir(parents=True, exist_ok=True)
            partial = cached.with_suffix(".partial")
            with urlopen(url, timeout=1800) as response, partial.open("wb") as output:
                shutil.copyfileobj(response, output, 1 << 20)
            partial.rename(cached)
        if sha256(cached) != entry["sha256"]:
            raise SystemExit(f"first-run: {cached} does not match the catalog")
        return cached

    def prepare_mirror(self) -> None:
        checksum = Path(f"{self.package}.sha256")
        if not checksum.is_file():
            raise SystemExit(f"first-run: {checksum} is missing")
        names = [self.package.name, checksum.name]
        document = release(self.tag, names)
        files = dict(zip(names, (self.package, checksum)))
        self.add_release(document, files)
        api = f"https://api.github.com/repos/{REPOSITORY}/releases"
        self.routes[f"{api}/latest"] = {"json": document}
        self.routes[f"{api}?per_page=100"] = {"json": [document]}
        self.add_file(f"https://raw.githubusercontent.com/{REPOSITORY}/{self.tag}/scripts/install.sh",
                      ROOT / "scripts" / "install.sh")
        # The package of another tag, with one byte changed on the way.
        damaged = release("vdamaged", [name.replace(self.tag, "vdamaged") for name in names])
        damaged_sum = self.scratch / "damaged.sha256"
        damaged_sum.write_text(checksum.read_text().replace(self.tag, "vdamaged"))
        self.add_release(damaged, dict(zip((asset["name"] for asset in damaged["assets"]),
                                           (self.package, damaged_sum))), damaged=True)
        self.prepare_engines(api)

    def prepare_engines(self, api: str) -> None:
        gpu = run("nvidia-smi", "--query-gpu=name", "--format=csv,noheader").stdout.splitlines()[0]
        self.catalogs: dict[str, Any] = {}
        self.engine_entries: list[dict[str, Any]] = []
        for engine_release, profile in wanted_engines(self.script):
            document = github_json(f"{api}/tags/{engine_release}")
            urls = {asset["name"]: asset["browser_download_url"] for asset in document["assets"]}
            catalog = self.live_catalog(engine_release, urls[CATALOG])
            self.catalogs[engine_release] = {"sha256": sha256(catalog), "source": urls[CATALOG]}
            entries = json.loads(catalog.read_text(encoding="utf-8"))["assets"]
            mine = [entry for entry in entries if entry["profile"] == profile
                    and entry["device_name"] == gpu and entry["cuda_runtime_version"] == 12080
                    and entry.get("hardware_compatibility", "exact") == "exact"]
            if len(mine) != 1:
                raise SystemExit(f"first-run: {engine_release} has no single exact {profile} engine for {gpu}")
            self.engine_entries.append(mine[0])
            name = mine[0]["filename"]
            files = {CATALOG: catalog, name: self.engine_archive(mine[0], urls[name])}
            self.add_release(document, files)
            if len(self.engine_entries) > 1:
                continue
            # The same release with a damaged archive, and one made for other GPUs only.
            self.add_release(release("engine-assets-damaged", list(files)), files, damaged=True)
            self.other_gpu = next(entry for entry in entries if entry["architecture"] == "x86_64"
                                  and entry["compute_capability_major"] != mine[0]["compute_capability_major"])
            others = self.scratch / "other-gpus.json"
            others.write_text(json.dumps({"schema": "nvcr.engine-catalog.v1",
                                          "assets": [self.other_gpu]}))
            self.add_release(release("engine-assets-other-gpus", [CATALOG]), {CATALOG: others})
        self.result["engine"] = {"catalogs": self.catalogs, "archives": [
            {key: entry[key] for key in ("filename", "sha256", "size_bytes")}
            for entry in self.engine_entries]}

    def live_catalog(self, engine_release: str, url: str) -> Path:
        catalog = self.scratch / f"{engine_release}.json"
        with urlopen(url, timeout=60) as response:
            catalog.write_bytes(response.read())
        return catalog

    # -- containers

    def host_libraries(self) -> list[Path]:
        libraries = [*Path(CUDA_LIBRARIES).glob("libcudart.so.12.8.*"),
                     *Path(TENSORRT_LIBRARIES).glob("libnvinfer*.so.10.9.0")]
        if len(libraries) < 2:
            raise SystemExit("first-run: the host needs CUDA 12.8 and TensorRT 10.9")
        return libraries

    def start(self) -> None:
        run("docker", "build", "-q", "-t", IMAGE, "-", input=DOCKERFILE)
        tls = self.scratch / "tls"
        tls.mkdir()
        run("docker", "run", "--rm", "--network=none", f"--user={os.getuid()}", f"-v={tls}:/tls",
            IMAGE, "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days=2",
            "-subj=/CN=nvcr-first-run", "-keyout=/tls/key.pem", "-out=/tls/cert.pem",
            "-addext", "subjectAltName=" + ",".join(f"DNS:{host}" for host in HOSTS))
        (self.scratch / "routes.json").write_text(json.dumps(self.routes))
        # An internal network has no route out of the host.
        run("docker", "network", "create", "--internal", self.name)
        run("docker", "run", "-d", "--name", self.mirror, "--network", self.name,
            *(f"--network-alias={host}" for host in HOSTS),
            f"-v={self.scratch}:/mirror:ro", f"-v={Path(__file__).resolve()}:/opt/check/serve.py:ro",
            *(f"-v={mount}" for mount in self.mounts), IMAGE,
            "python3", "-u", "/opt/check/serve.py", "--serve", "/mirror")
        libraries = self.host_libraries()
        nvidia = ["--runtime=nvidia", "-e=NVIDIA_VISIBLE_DEVICES=0",
                  f"-e=NVIDIA_DRIVER_CAPABILITIES={self.driver_capabilities}",
                  *(f"-v={path}:{path}:ro" for path in libraries)]
        for container, extra in ((self.client, nvidia), (self.bare, [])):
            run("docker", "run", "-d", "--init", "--name", container, "--network", self.name, *extra,
                f"-v={HOME}", "-v=/trace",
                f"-v={tls / 'cert.pem'}:/usr/local/share/ca-certificates/first-run.crt:ro",
                IMAGE, "sleep", "infinity")
            run("docker", "exec", container, "bash", "-c",
                f"echo {CUDA_LIBRARIES} >/etc/ld.so.conf.d/cuda.conf && ldconfig && "
                f"update-ca-certificates && chown user: /trace {HOME}")
        ready = self.user("curl -fsS --retry 20 --retry-delay 1 --retry-all-errors -o /dev/null "
                          f"https://api.github.com/repos/{REPOSITORY}/releases/latest")
        if ready[0]:
            raise SystemExit(f"first-run: the stand-in for GitHub does not answer: {ready[1]}"
                             f"{run('docker', 'logs', self.mirror).stderr}")
        self.result["environment"] = {
            "image": run("docker", "image", "inspect", IMAGE, "--format", "{{.Id}}").stdout.strip(),
            "system_libraries": sorted(path.name for path in libraries),
        }

    def stop(self) -> None:
        run("docker", "rm", "-f", "-v", self.client, self.bare, self.mirror, check=False)
        run("docker", "network", "rm", self.name, check=False)

    def user(self, script: str, container: str = "", timeout: int = 300) -> tuple[int, str, float]:
        """Run a script as the container's ordinary user, in their home folder."""
        started = time.monotonic()
        try:
            done = subprocess.run(
                ["docker", "exec", "-u=user", f"-w={HOME}", f"-e=HOME={HOME}",
                 container or self.client, "bash", "-e", "-c", script],  # not from stdin, which FFmpeg reads
                stdin=subprocess.DEVNULL, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                timeout=timeout, check=False)
            status, output = done.returncode, done.stdout
        except subprocess.TimeoutExpired as expired:
            status, output = 124, f"timed out: {expired.stdout!r}"
        return status, output, round(time.monotonic() - started, 2)

    def step(self, name: str, script: str) -> str:
        status, output, seconds = self.user(script)
        self.steps.append({"name": name, "passed": status == 0, "seconds": seconds})
        self.expect(status == 0, f"{name}: exit status {status}: {output.strip()[-1500:]}")
        return output

    def traced(self, name: str, command: str) -> str:
        """Run one offline command under strace and judge what it touched."""
        output = self.step(name, "set -o pipefail\n" + OFFLINE_SETUP + strace(name, command))
        self.judge(name, command)
        return output

    def judge(self, name: str, command: str) -> None:
        trace = run("docker", "exec", self.client, "cat", f"/trace/{name}", check=False).stdout
        program = command.split()[0]
        only = f"{PREFIX}/bin/{program}" if program in ("nvcr", "nvcr-ffmpeg") else None
        violations = trace_violations(trace, only_program=only, driver_compiles=self.driver_compiles)
        self.expect("execve(" in trace, f"{name}: no trace was recorded")
        self.traces[name] = {"calls": trace.count("\n"), "violations": violations}
        self.failures += [f"{name}: {violation}" for violation in violations[:20]]

    # -- the phases

    def online(self) -> None:
        print("Online: README quick start", flush=True)
        output = self.step("quick-start", self.script + "\nsha256sum nvcr-example/*\n")
        self.digests = dict(reversed(line.split()) for line in output.splitlines()
                            if re.fullmatch(r"[0-9a-f]{64}  \S+", line))
        # Nothing may be left outside the documented folders.
        listing = self.step("installed-files", "find ~ /tmp -mindepth 1 -maxdepth 4 -user user "
                            f"-not -path '{PREFIX}*' -not -path '{HOME}/.local/share/nvcr*' "
                            f"-not -path '{WORK}*' -not -path '{HOME}/.local' "
                            f"-not -path '{HOME}/.local/share' -not -name '.bash*' -not -name .profile "
                            f"-not -path /tmp/nvcr-install.sh -not -path '{DRIVER_CACHE}*'")
        self.expect(not listing.strip(), f"files left outside the installation: {listing.split()}")
        self.no_compiled_kernels("quick start")
        requests = [json.loads(line) for line in
                    run("docker", "logs", self.mirror).stdout.splitlines()][1:]  # the first is ours
        self.result["network"] = {"online_requests": [request["url"] for request in requests]}
        self.failures += [f"undeclared download: {request['url']}" for request in requests
                          if not request["known"]]

    def no_compiled_kernels(self, phase: str) -> None:
        """The driver keeps kernels that it compiled on this machine in its cache."""
        compiled = self.step(f"driver cache after {phase}", f"mkdir -p {DRIVER_CACHE} && find {DRIVER_CACHE} -type f -ls")
        self.expect(not compiled.strip(), f"{phase}: the driver compiled kernels: {compiled.strip()[-600:]}")

    def refuse(self, name: str, script: str, messages: tuple[str, ...], absent: str,
               container: str = "") -> dict[str, Any]:
        """A case that must stop with a clear message and without partial output."""
        status, output, seconds = self.user(f"set -o pipefail\nmkdir -p {CASES}\n" + script, container)
        problems = []
        if status in (0, 124) or 128 < status < 160:  # a signal; FFmpeg ends with 254 for a missing file
            problems.append(f"exit status {status}")
        problems += [f"message lacks '{message}'" for message in messages if message not in output]
        problems += [f"output has '{word}'" for word in ("Traceback", "terminate called", "core dumped", "unbound")
                     if word in output]
        if self.user(f"test ! -e {absent}", container)[0]:
            problems.append(f"left {absent} behind")
        lines = [line for line in output.splitlines() if re.match(r"nvcr|\[libnvcr|curl|sha256sum|.*FAILED", line)]
        return {"name": name, "passed": not problems, "problems": problems, "exit_status": status,
                "seconds": seconds, "message": (lines or [output.strip()])[-1][:600]}

    def refusals(self, cases: list[tuple]) -> None:
        # shortcut: 4 at a time, so that a 12 GB GPU holds them all.
        with ThreadPoolExecutor(4) as pool:
            done = list(pool.map(lambda case: self.refuse(*case), cases))
        self.result.setdefault("refusals", []).extend(done)
        for case in done:
            self.failures += [f"{case['name']}: {problem}: {case['message']}" for problem in case["problems"]]

    def online_refusals(self) -> None:
        print("Online: installs that must fail", flush=True)
        install = "bash /tmp/nvcr-install.sh"
        artifacts = f"{PREFIX}/bin/nvcr-artifacts install --engine-root {CASES}"
        gpu = self.engine_entries[0]["device_name"]
        self.refusals([
            ("no GPU, CUDA or TensorRT", self.script,
             ("could not detect GPU", "TensorRT version", "NVCR needs an NVIDIA GPU"),
             f"{WORK}", self.bare),
            ("damaged package", f"{install} --tag vdamaged --prefix {CASES}/damaged-package",
             ("is damaged or incomplete; nothing was installed",), f"{CASES}/damaged-package"),
            ("damaged engine archive",
             f"{artifacts}/damaged-archive --profile qcif --asset-release engine-assets-damaged",
             ("downloaded SHA-256 mismatch",), f"{CASES}/damaged-archive"),
            ("GPU without a published engine",
             f"{artifacts}/other-gpu --profile qcif --asset-release engine-assets-other-gpus",
             ("no compatible published dcvcrt engine was found", gpu, self.other_gpu["device_name"]),
             f"{CASES}/other-gpu"),
            ("unknown profile", f"{artifacts}/unknown-profile --profile 4k",
             ("unsupported dcvcrt engine profile: 4k",), f"{CASES}/unknown-profile"),
        ])
        # Installing again must repair a damaged engine.
        self.step("repair", f"""mkdir -p {CASES}/repair && cp -rl {ENGINES}/bundles {CASES}/repair/
cd {CASES}/repair/bundles/dcvcrt/*/qcif/{self.engine_entries[0]['sha256']}
{DAMAGE_PLAN}! {PREFIX}/bin/nvcr-artifacts validate .
{artifacts}/repair --profile qcif
{PREFIX}/bin/nvcr-artifacts validate {CASES}/repair/profiles/dcvcrt/qcif
""")

    def cut_network(self) -> None:
        print("Network cut", flush=True)
        run("docker", "network", "disconnect", self.name, self.client)
        status, output, _ = self.user("tail -n +3 /proc/net/dev | cut -d: -f1; tail -n +2 /proc/net/route")
        self.result["network"]["offline_interfaces"] = output.split()
        self.expect(status == 0 and output.split() == ["lo"], f"the network is not cut: {output.split()}")

    def offline(self) -> None:
        print("Offline: diagnostics, encode, decode", flush=True)
        self.traces: dict[str, Any] = {}
        self.result["traces"] = self.traces
        self.step("package-manifest", f"cd {PREFIX} && sha256sum --quiet -c PACKAGE-MANIFEST.sha256")
        missing = self.step("libraries", f"find {PREFIX} -type f -exec ldd {{}} + 2>/dev/null | "
                            "grep 'not found' | sort -u || true")
        self.expect(not missing.strip(), f"package defect: missing library: {' '.join(missing.split())}")
        profile = f"{ENGINES}/profiles/dcvcrt/qcif"
        commands = {
            "version": "nvcr --version",
            "artifacts-version": "nvcr-artifacts --version",
            "codecs": "nvcr codec list",
            "providers": "nvcr provider list",
            "provider": "nvcr provider describe tensorrt",
            "compatibility": "nvcr compatibility check --codec dcvc-rt --provider tensorrt",
            "validate": f"nvcr-artifacts validate {profile} --json",
            "inspect": f"nvcr-artifacts inspect {profile} --json",
            "device": f"python3 -B {PREFIX}/share/nvcr/scripts/nvcr_device.py",
        }
        # The quick start's own input again, and one with detail in it.
        self.step("detailed-input", detailed_input("detailed", 176, 144, 4))
        # An exact engine replaces the normal one, so repeat what ran last.
        exact = "nvcr-example/exact.nvcr" in self.digests
        self.online_files = ("exact.nvcr", "exact.yuv") if exact else ("output.nvcr", "reconstructed.yuv")
        encode = "-s 176x144 -r 30 --frames 4 --gop-size 2 --qp 32" + exact * " --numerics nvcr.fx.v1"
        with ThreadPoolExecutor(4) as pool:
            text = dict(zip(commands, pool.map(lambda item: self.traced(*item), commands.items())))
            for direction, line in (
                    ("encode", f"nvcr encode -i {WORK}/{{0}}.yuv -o {WORK}/{{0}}-offline.nvcr {encode}"),
                    ("decode", f"nvcr decode -i {WORK}/{{0}}-offline.nvcr -o {WORK}/{{0}}-offline.yuv "
                               f"--quality-metrics {WORK}/{{0}}.yuv")):
                names = ("input", "detailed")
                text |= dict(zip((f"{direction}-{name}" for name in names), pool.map(
                    lambda name, line=line, way=direction: self.traced(f"{way}-{name}", line.format(name)),
                    names)))
        self.no_compiled_kernels("offline use")
        self.check_output(text)

    def check_output(self, text: dict[str, str]) -> None:
        version = self.tag.removeprefix("v")
        self.expect(text["version"].strip() == f"nvcr {version}", f"version: {text['version']}")
        self.expect(text["artifacts-version"].strip() == f"nvcr-artifacts {version}",
                    f"artifacts version: {text['artifacts-version']}")
        listing = self.step("output-files", f"cd {WORK} && sha256sum *.nvcr *.yuv && stat -c '%s %n' *.yuv")
        digests = dict(reversed(line.split()) for line in listing.splitlines()
                       if re.match(r"[0-9a-f]{64} ", line))
        for path in ("input", "detailed"):
            self.expect(f"152064 {path}-offline.yuv" in listing, f"{path}: wrong decoded size")
            psnr = re.search(r"Quality 4 frame\(s\).*PSNR-YUV ([\d.]+|inf)", text[f"decode-{path}"])
            quality = float(psnr[1]) if psnr else 0.0
            self.result.setdefault("psnr_yuv_db", {})[path] = quality
            # Far below any correct result; wrong pictures land near 10 dB.
            self.expect(quality > 20.0, f"{path}: PSNR-YUV {quality} dB")
        for online, offline in zip(self.online_files, ("input-offline.nvcr", "input-offline.yuv")):
            self.expect(self.digests.get(f"nvcr-example/{online}") == digests.get(offline) is not None,
                        f"{offline} differs from the quick start's {online}")
        self.result["output_sha256"] = digests
        stream = subprocess.run(["docker", "exec", self.client, "cat", f"{WORK}/detailed-offline.nvcr"],
                                capture_output=True, check=False).stdout
        try:
            self.result["stream"] = describe_stream(stream)
            numerics = "nvcr.fx.v1" if self.online_files[0] == "exact.nvcr" else "native"
            self.expect(self.result["stream"]["numerics"] == numerics, f"the stream is not {numerics}")
        except (ValueError, IndexError, struct.error) as error:
            self.failures.append(f"stream: {error}")
        for key in ("inspect", "device"):
            try:
                self.result["engine" if key == "inspect" else "environment"][key] = json.loads(text[key])
            except json.JSONDecodeError:
                self.failures.append(f"{key}: not JSON")
        self.result["runtime"] = {
            "nvcr": text["version"].strip(), "codec": "dcvc-rt",
            "provider": dict(re.findall(r"^(?:  )?([\w ]+): (.*)$", text["provider"], flags=re.M))}

    def offline_refusals(self) -> None:
        print("Offline: uses that must fail", flush=True)
        bundle = f"{ENGINES}/profiles/dcvcrt/qcif/"
        encode = f"{PREFIX}/bin/nvcr encode -i {WORK}/input.yuv --frames 4 --gop-size 2"
        # Hard links: a copy of the bundle without its size.
        copy = f"cp -rlL {bundle} {CASES}/{{0}}\n".format
        self.refusals([
            ("picture size without a bundle", f"{encode} -s 352x288 -o {CASES}/cif.nvcr",
             ("no installed TensorRT engine bundle for profile cif",
              "nvcr-artifacts install --profile cif"), f"{CASES}/cif.nvcr"),
            ("picture size beyond every profile", f"{encode} -s 3840x2160 -o {CASES}/4k.nvcr",
             ("no automatic TensorRT engine profile covers 3840x2160 (the largest is 1920x1080)",),
             f"{CASES}/4k.nvcr"),
            ("missing bundle",
             f"NVCR_ENGINE_ROOT={CASES}/empty {encode} -s 176x144 -o {CASES}/missing.nvcr",
             ("no installed TensorRT engine bundle for profile qcif",
              "nvcr-artifacts install --profile qcif"), f"{CASES}/missing.nvcr"),
            ("damaged bundle file",
             copy("damaged") + f"cd {CASES}/damaged\n{DAMAGE_PLAN}"
             f"{encode} -s 176x144 --engine-dir {CASES}/damaged -o {CASES}/damaged.nvcr",
             ("p_prior.plan is damaged", "install the bundle again"), f"{CASES}/damaged.nvcr"),
            ("incomplete bundle",
             copy("incomplete") + f"rm {CASES}/incomplete/p_prior.plan\n"
             f"{encode} -s 176x144 --engine-dir {CASES}/incomplete -o {CASES}/incomplete.nvcr",
             ("p_prior.plan is missing", "install the bundle again"), f"{CASES}/incomplete.nvcr"),
            ("bundle for another GPU",
             copy("foreign") + OTHER_GPU.format(root=f"{CASES}/foreign", entry=json.dumps(self.other_gpu)) +
             f"{encode} -s 176x144 --engine-dir {CASES}/foreign -o {CASES}/foreign.nvcr",
             (f"built for {self.other_gpu['device_name']}", self.engine_entries[0]["device_name"]),
             f"{CASES}/foreign.nvcr"),
            ("no usable GPU",
             f"CUDA_VISIBLE_DEVICES= {encode} -s 176x144 -o {CASES}/no-gpu.nvcr",
             ("no CUDA-capable device",), f"{CASES}/no-gpu.nvcr"),
            ("exact numerics without their programs",
             copy("native") + f"rm -rf {CASES}/native/normative\n"
             f"{encode} -s 176x144 --engine-dir {CASES}/native --numerics nvcr.fx.v1 -o {CASES}/fx.nvcr",
             ("the engine bundle has no nvcr.fx.v1 program",), f"{CASES}/fx.nvcr"),
            ("DCVC-UF without an engine", f"{encode} -s 176x144 --codec dcvc-uf -o {CASES}/uf.nvcr",
             ("nvcr-artifacts install --backend dcvcuf",), f"{CASES}/uf.nvcr"),
            ("damaged stream",
             f"head -c 200 {WORK}/detailed-offline.nvcr >{CASES}/short.nvcr\n"
             f"{PREFIX}/bin/nvcr decode -i {CASES}/short.nvcr -o {CASES}/short.yuv",
             ("malformed bitstream",), f"{CASES}/none"),
            ("install without a network", f"{PREFIX}/bin/nvcr-artifacts install --profile cif",
             ("cannot download https://api.github.com/",), f"{ENGINES}/profiles/dcvcrt/cif"),
        ])

    def run(self) -> bool:
        started = time.monotonic()
        try:
            self.prepare_mirror()
            self.start()
            self.online()
            if not self.failures:  # nothing below means anything without an installation
                self.online_refusals()
                self.cut_network()
                self.offline()
                self.offline_refusals()
        finally:
            self.stop()
        revision = run("git", "-C", str(ROOT), "rev-parse", "HEAD", check=False).stdout.strip()
        dirty = run("git", "-C", str(ROOT), "status", "--porcelain", check=False).stdout.strip()
        self.result |= {
            "checked_from": {"revision": revision, "dirty": bool(dirty)},
            "steps": self.steps, "seconds": round(time.monotonic() - started, 1),
            "failures": self.failures, "passed": not self.failures,
        }
        return not self.failures


class CudaCheck(Check):
    """The package without TensorRT: only the NVIDIA driver, and one folder per codec for every picture size."""

    family = "linux-x86_64-cuda"
    section = "Run NVCR with only the NVIDIA driver"
    driver_compiles = True
    driver_capabilities = "compute,utility,video"  # video for h264_nvenc
    BACKENDS = {"dcvc-rt": "dcvcrt", "dcvc-uf": "dcvcuf"}
    # The quick start's input again, and pictures with detail: name, size, frames.
    INPUTS = (("input", (640, 360), 4), ("small", (176, 144), 10), ("odd", (642, 358), 10))

    def host_libraries(self) -> list[Path]:
        return []

    def no_compiled_kernels(self, phase: str) -> None:
        """The model files' kernels are for every GPU, so the driver compiles them once. Start again without them."""
        output = self.step(f"driver cache after {phase}",
                           f"find {DRIVER_CACHE} -type f -size +1k | wc -l; rm -rf {DRIVER_CACHE}/ComputeCache")
        self.result.setdefault("kernels_compiled_by_the_driver", {})[phase] = int(output)

    def prepare_engines(self, api: str) -> None:
        name = "engine-assets-cuda"
        local = self.options.model_release
        if local:
            document = release(name, [path.name for path in local.iterdir() if path.is_file()])
            catalog, source = local.resolve() / CATALOG, "not published"
        else:
            document = github_json(f"{api}/tags/{name}")
            source = next(asset["browser_download_url"] for asset in document["assets"] if asset["name"] == CATALOG)
            catalog = self.live_catalog(name, source)
        urls = {asset["name"]: asset["browser_download_url"] for asset in document["assets"]}
        entries = json.loads(catalog.read_text(encoding="utf-8"))["assets"]
        files = {CATALOG: catalog} | {
            entry["filename"]: local.resolve() / entry["filename"] if local
            else self.engine_archive(entry, urls[entry["filename"]]) for entry in entries}
        self.add_release(document, files)
        self.add_release(release("engine-assets-damaged", list(files)), files, damaged=True)
        self.result["engine"] = {"catalogs": {name: {"sha256": sha256(catalog), "source": source}},
                                 "archives": entries}

    def online_refusals(self) -> None:
        print("Online: installs that must fail", flush=True)
        artifacts = f"{PREFIX}/bin/nvcr-artifacts install --engine-root {CASES}"
        self.refusals([
            ("no GPU", self.script, ("could not detect GPU", "NVCR needs an NVIDIA GPU and its driver"),
             WORK, self.bare),
            ("damaged package",
             f"bash /tmp/nvcr-install.sh --provider cuda --tag vdamaged --prefix {CASES}/damaged-package",
             ("is damaged or incomplete; nothing was installed",), f"{CASES}/damaged-package"),
            ("damaged model archive", f"{artifacts}/damaged-archive --asset-release engine-assets-damaged",
             ("downloaded SHA-256 mismatch",), f"{CASES}/damaged-archive"),
            ("resolution profile", f"{artifacts}/profile --profile qcif",
             ("serve every resolution",), f"{CASES}/profile"),
        ])
        self.step("repair", f"""mkdir -p {CASES}/repair && cp -rl {ENGINES}/bundles {CASES}/repair/
cd {CASES}/repair/bundles/dcvcuf/cuda/any/*
{damage("dcvcuf.fp16")}! {PREFIX}/bin/nvcr-artifacts validate .
{artifacts}/repair --backend dcvcuf
{PREFIX}/bin/nvcr-artifacts validate {CASES}/repair/profiles/dcvcuf/any
""")

    def offline(self) -> None:
        print("Offline: diagnostics, encode, decode", flush=True)
        self.traces = self.result["traces"] = {}
        self.step("package-manifest", f"cd {PREFIX} && sha256sum --quiet -c PACKAGE-MANIFEST.sha256")
        missing = self.step("libraries", f"ldd {PREFIX}/bin/nvcr {PREFIX}/bin/nvcr-ff* | grep 'not found' || true")
        self.expect(not missing.strip(), f"package defect: missing library: {missing}")
        commands = {"version": "nvcr --version", "artifacts-version": "nvcr-artifacts --version",
                    "codecs": "nvcr codec list", "providers": "nvcr provider list",
                    "provider": "nvcr provider describe cuda"}
        for codec, backend in self.BACKENDS.items():
            commands[f"compatibility-{codec}"] = f"nvcr compatibility check --codec {codec} --provider cuda"
            commands[f"validate-{codec}"] = f"nvcr-artifacts validate {ENGINES}/profiles/{backend}/any --json"
        passes: dict[str, dict[str, str]] = {"encode": {}, "decode": {}}
        for codec in self.BACKENDS:
            for name, (width, height), _ in self.INPUTS:
                stream = f"{WORK}/{name}-{codec}"
                passes["encode"][f"encode-{name}-{codec}"] = (
                    f"nvcr encode --codec {codec} -i {WORK}/{name}.yuv -o {stream}.nvcr "
                    f"-s {width}x{height} -r 30 --qp 32")
                passes["decode"][f"decode-{name}-{codec}"] = (
                    f"nvcr decode --codec {codec} -i {stream}.nvcr -o {stream}.yuv --quality-metrics {WORK}/{name}.yuv")
        passes["encode"]["encode-ffmpeg"] = (f"nvcr-ffmpeg -v error -f rawvideo -pix_fmt yuv420p -s 176x144 -r 30 "
                                             f"-i {WORK}/small.yuv -c:v libnvcr -qp 32 {WORK}/small-ffmpeg.mkv")
        passes["decode"]["decode-ffmpeg"] = (f"nvcr-ffmpeg -v error -i {WORK}/small-ffmpeg.mkv -f rawvideo "
                                             f"{WORK}/small-ffmpeg.yuv")
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda item: self.step(f"{item[0]}-input", detailed_input(item[0], *item[1], item[2])),
                          self.INPUTS[1:]))
            text: dict[str, str] = {}
            for batch in (commands, passes["encode"], passes["decode"]):
                text |= dict(zip(batch, pool.map(lambda item: self.traced(*item), batch.items())))
        self.no_compiled_kernels("offline use")
        self.check_output(text)

    def check_output(self, text: dict[str, str]) -> None:
        version = self.tag.removeprefix("v")
        self.expect(text["version"].strip() == f"nvcr {version}", f"version: {text['version']}")
        self.expect(text["artifacts-version"].strip() == f"nvcr-artifacts {version}",
                    f"artifacts version: {text['artifacts-version']}")
        self.expect("tensorrt" not in text["providers"], "the package has the TensorRT provider")
        listing = self.step("output-files", f"cd {WORK} && sha256sum *.nvcr *.yuv && stat -c '%s %n' *.yuv")
        digests = dict(reversed(line.split()) for line in listing.splitlines() if re.match(r"[0-9a-f]{64} ", line))
        self.result |= {"output_sha256": digests, "psnr_yuv_db": {}, "streams": {}}
        self.expect(digests.get("small-ffmpeg.yuv") == digests.get("small-dcvc-rt.yuv") is not None,
                    "FFmpeg's pictures are not those of nvcr")
        for codec in self.BACKENDS:
            for end in ("nvcr", "yuv"):
                self.expect(self.digests.get(f"nvcr-example/{codec}.{end}") == digests.get(f"input-{codec}.{end}")
                            is not None, f"input-{codec}.{end} differs from the quick start's")
            for name, (width, height), frames in self.INPUTS:
                case = f"{name}-{codec}"
                self.expect(f"{width * height * 3 // 2 * frames} {case}.yuv" in listing, f"{case}: wrong decoded size")
                psnr = re.search(rf"Quality {frames} frame\(s\).*PSNR-YUV ([\d.]+|inf)", text[f"decode-{case}"])
                quality = self.result["psnr_yuv_db"][case] = float(psnr[1]) if psnr else 0.0
                self.expect(quality > 20.0, f"{case}: PSNR-YUV {quality} dB")
                stream = subprocess.run(["docker", "exec", self.client, "cat", f"{WORK}/{case}.nvcr"],
                                        capture_output=True, check=False).stdout
                try:
                    self.result["streams"][case] = describe_stream(stream)
                    self.expect(self.result["streams"][case]["numerics"] == "nvcr.fx.v1", f"{case}: not exact")
                except (ValueError, IndexError, struct.error) as error:
                    self.failures.append(f"{case}: {error}")
        self.result["runtime"] = {"nvcr": text["version"].strip(), "codecs": list(self.BACKENDS), "provider": "cuda"}

    def offline_refusals(self) -> None:
        print("Offline: uses that must fail", flush=True)
        encode = f"{PREFIX}/bin/nvcr encode -i {WORK}/small.yuv -s 176x144"
        copy = f"cp -rlL {ENGINES}/profiles/dcvcrt/any/ {CASES}/{{0}}\n".format
        self.refusals([
            ("missing DCVC-RT files", f"NVCR_ENGINE_ROOT={CASES}/empty {encode} -o {CASES}/missing.nvcr",
             ("nvcr-artifacts install --provider cuda",), f"{CASES}/missing.nvcr"),
            ("missing DCVC-UF files",
             f"NVCR_ENGINE_ROOT={CASES}/empty {encode} --codec dcvc-uf -o {CASES}/missing-uf.nvcr",
             ("nvcr-artifacts install --backend dcvcuf",), f"{CASES}/missing-uf.nvcr"),
            ("missing files in FFmpeg",
             f"NVCR_ENGINE_ROOT={CASES}/empty {PREFIX}/bin/nvcr-ffmpeg -f lavfi -i testsrc2=duration=1 -c:v libnvcr "
             f"{CASES}/missing.mkv", ("nvcr-artifacts install --provider cuda",), f"{CASES}/none"),
            ("damaged file", copy("damaged") + f"cd {CASES}/damaged\n{damage('dcvcrt.fp16')}"
             f"{encode} --engine-dir {CASES}/damaged -o {CASES}/damaged.nvcr",
             ("dcvcrt.fp16 is damaged",), f"{CASES}/damaged.nvcr"),
            ("incomplete files", copy("incomplete") + f"rm {CASES}/incomplete/normative/p_prior.fxprog.json\n"
             f"{encode} --engine-dir {CASES}/incomplete -o {CASES}/incomplete.nvcr",
             ("p_prior.fxprog.json is missing",), f"{CASES}/incomplete.nvcr"),
            ("no usable GPU", f"CUDA_VISIBLE_DEVICES= {encode} -o {CASES}/no-gpu.nvcr",
             ("no CUDA-capable device",), f"{CASES}/no-gpu.nvcr"),
            ("native numerics", f"{encode} --numerics native -o {CASES}/native.nvcr",
             ("the cuda provider runs nvcr.fx.v1 and nvcr.fx.v2 only",), f"{CASES}/native.nvcr"),
            ("damaged stream", f"head -c 200 {WORK}/small-dcvc-uf.nvcr >{CASES}/short.nvcr\n"
             f"{PREFIX}/bin/nvcr decode --codec dcvc-uf -i {CASES}/short.nvcr -o {CASES}/short.yuv",
             ("malformed bitstream",), f"{CASES}/none"),
            ("install without a network", f"{PREFIX}/bin/nvcr-artifacts install --engine-root {CASES}/offline",
             ("cannot download https://api.github.com/",), f"{CASES}/offline"),
        ])


OFFLINE_SETUP = f'export PATH="{PREFIX}/bin:$PATH"\n'


def strace(name: str, command: str) -> str:
    return f"strace -f -y -qq -s 4096 -e signal=none -e trace=%file,%network -o /trace/{name} {command}\n"


def detailed_input(name: str, width: int, height: int, frames: int) -> str:
    planes = ((width, height, 40), (width // 2, height // 2, 90), (width // 2, height // 2, 120))
    return f"""python3 - {WORK}/{name}.yuv <<'PY'
import sys
with open(sys.argv[1], "wb") as out:
    for frame in range({frames}):
        for width, height, base in {planes}:
            out.write(bytes(base + ((x + y + 3 * frame) // 2) % 90 + 20 * ((x // 16 + y // 16) % 2)
                            for y in range(height) for x in range(width)))
PY
"""


def damage(file: str) -> str:
    """In a bundle folder: replaces the file, so that a hard link's other name keeps its content."""
    return f"""cp {file} x && mv x {file}
printf X | dd of={file} bs=1 seek=100000 conv=notrunc status=none
"""


DAMAGE_PLAN = damage("p_prior.plan")

OTHER_GPU = """python3 - <<'PY'
import json, pathlib
path = pathlib.Path("{root}/engine_manifest.json")
manifest = json.loads(path.read_text())
entry = json.loads('''{entry}''')
for key in ("device_name", "compute_capability_major", "compute_capability_minor", "multiprocessor_count"):
    manifest[key] = entry[key]
path.unlink()
path.write_text(json.dumps(manifest, indent=2))
PY
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", type=Path, help="release archive, linux-x86_64-nvidia or linux-x86_64-cuda, with its .sha256 beside it")
    parser.add_argument("--engine-archive", type=Path, action="append", default=[],
                        help="local copy of a published engine archive; may be repeated")
    parser.add_argument("--model-release", type=Path, metavar="DIR",
                        help="for the cuda package: a folder with the files of the release engine-assets-cuda "
                             "(default: the published one)")
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "nvcr-first-run",
                        help="where engine archives without a local copy are downloaded to")
    parser.add_argument("--section", action="append", help="README section to run (default: the quick start)")
    parser.add_argument("--output", type=Path, default=Path("first-run-acceptance.json"))
    parser.add_argument("--serve", type=Path, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.serve:
        serve(options.serve)
        return 0
    if not options.package:
        parser.error("--package is required")
    kind = CudaCheck if options.package.name.endswith(f"-{CudaCheck.family}.tar.gz") else Check
    with tempfile.TemporaryDirectory(prefix="nvcr-first-run-") as scratch:
        os.chmod(scratch, 0o755)
        check = kind(options, Path(scratch))
        passed = check.run()
    options.output.write_text(json.dumps(check.result, indent=2) + "\n", encoding="utf-8")
    for failure in check.failures:
        print(f"FAIL {failure}")
    print(f"{'PASS' if passed else 'FAIL'} in {check.result['seconds']} s; wrote {options.output}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
