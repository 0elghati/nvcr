#!/usr/bin/env bash
set -euo pipefail

engine_dir=""
output_dir="dist"

usage() {
    cat <<EOF_USAGE
Usage: $0 --engine-dir DIR [--output-dir DIR]

Packages one validated target-local TensorRT bundle for the rolling
'engine-assets' release. The stable archive name contains no NVCR application
version and no user-facing precision suffix.

A directory for the cuda provider (scripts/backends/cuda_bundle.py) works too.
Its archive has the digest of its manifest in the name, for the release
'engine-assets-cuda', or 'engine-assets-cuda-edge' for 8-bit models;
scripts/cuda_catalog.py writes that release's catalog.
EOF_USAGE
}

while (($#)); do
    case "$1" in
    --engine-dir) engine_dir="$2"; shift 2 ;;
    --output-dir) output_dir="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done
if [[ -z "$engine_dir" || ! -d "$engine_dir" ]]; then
    usage >&2
    exit 2
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
engine_dir="$(cd "$engine_dir" && pwd)"
mkdir -p "$output_dir"
output_dir="$(cd "$output_dir" && pwd)"
"$script_dir/nvcr_artifacts.py" validate "$engine_dir" --json >/dev/null

manifest="engine_manifest.json"
[[ -f "$engine_dir/$manifest" ]] || manifest="cuda_manifest.json"

asset_name="$(PYTHONPATH="$script_dir" python3 - "$engine_dir/$manifest" <<'PY_NAME'
import json
import re
import sys
from pathlib import Path
if Path(sys.argv[1]).name == "cuda_manifest.json":
    import nvcr_artifacts
    print(nvcr_artifacts.cuda_archive_stem(Path(sys.argv[1])))
    raise SystemExit(0)
manifest = json.load(open(sys.argv[1], encoding="utf-8"))
safe = re.compile(r"^[0-9A-Za-z._-]+$")
values = []
for key in ("target_profile_id", "model_profile_id", "engine_profile_id"):
    value = manifest.get(key)
    if not isinstance(value, str) or not safe.fullmatch(value):
        raise SystemExit(f"invalid {key}: {value!r}")
    values.append(value)
target, model, profile = values
if profile.endswith("-fp16"):
    profile = profile[:-5]
if profile != manifest.get("optimization_point"):
    raise SystemExit("engine profile does not match optimization point")
compatibility = manifest.get("hardware_compatibility", "exact")
if compatibility not in ("exact", "same_compute_capability", "ampere_plus"):
    raise SystemExit(f"invalid hardware_compatibility: {compatibility!r}")
if compatibility == "same_compute_capability":
    target = f"linux-amd64-sm{manifest['compute_capability_major']}{manifest['compute_capability_minor']}"
elif compatibility == "ampere_plus":
    target = "linux-amd64-ampere-plus"
print(f"nvcr-engines-{target}-{model}-{profile}")
PY_NAME
)"

staging_root="$(mktemp -d "${TMPDIR:-/tmp}/nvcr-engine-package.XXXXXX")"
trap 'rm -rf -- "$staging_root"' EXIT
# The archive directory names the backend; MLVC bundles carry Microsoft's
# libmlvc model bundle, DCVC-RT and DCVC-UF bundles derive from microsoft/DCVC.
case "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_profile_id"])' \
        "$engine_dir/$manifest")" in
mlvc)
    backend="mlvc"
    notices=("$script_dir/../third_party/mlvc_model/LICENSE.MIT"
             "$script_dir/../third_party/mlvc_model/UPSTREAM.md") ;;
dcvcuf-*)
    backend="dcvcuf"
    notices=("$script_dir/../third_party/dcvcuf_rans/LICENSE.txt"
             "$script_dir/../third_party/dcvcuf_rans/NOTICE.txt") ;;
*)
    backend="dcvcrt"
    notices=("$script_dir/../third_party/dcvc_rt/LICENSE.MIT"
             "$script_dir/../third_party/dcvc_rt/NOTICE.txt") ;;
esac
bundle_root="$staging_root/$asset_name/$backend"
mkdir -p "$bundle_root"
cp -p "$script_dir/../LICENSE" "$bundle_root/LICENSE"
notice_dir="$bundle_root/third_party/$(basename "$(dirname "${notices[0]}")")"
mkdir -p "$notice_dir"
cp -p "${notices[@]}" "$notice_dir/"
cp -p "$engine_dir/$manifest" "$bundle_root/$manifest"
mode=()
if [[ "$manifest" == cuda_manifest.json ]]; then
    mode=(--mode="u=rwX,go=rX")
    # Its files in normative/ are copied below, with the data that they name. Programs next to the manifest name theirs too.
    checksums="$staging_root/files.sha256"
    python3 -c 'import json,os,sys
for name, digest in json.load(open(sys.argv[1]))["files"].items():
    if "/" in name: continue
    print(digest, name)
    if name.endswith(".fxprog.json"):
        data = json.load(open(os.path.join(os.path.dirname(sys.argv[1]), name)))["data"]
        print(data["sha256"], data["file"])' "$engine_dir/$manifest" >"$checksums"
else
    checksums="$engine_dir/engine.sha256"
    cp -p "$checksums" "$bundle_root/engine.sha256"
fi

while read -r digest filename extra || [[ -n "${digest:-}${filename:-}${extra:-}" ]]; do
    [[ -z "${digest:-}${filename:-}${extra:-}" ]] && continue
    if [[ -n "${extra:-}" || ! "$digest" =~ ^[0-9a-f]{64}$ ||
          "$filename" == /* || "$filename" == *"/"* || "$filename" == *"\\"* ||
          "$filename" == "." || "$filename" == ".." ]]; then
        echo "invalid engine checksum manifest entry: ${digest:-} ${filename:-} ${extra:-}" >&2
        exit 1
    fi
    source_file="$engine_dir/$filename"
    if [[ ! -f "$source_file" || -L "$source_file" ]]; then
        echo "engine checksum entry is not a regular file: $filename" >&2
        exit 1
    fi
    cp -p "$source_file" "$bundle_root/$filename"
done <"$checksums"
# nvcr.fx.v1 reads its programs from normative/; ENGINE-ASSET-MANIFEST.sha256 covers them.
if [[ -d "$engine_dir/normative" ]]; then
    mkdir "$bundle_root/normative"
    find "$engine_dir/normative" -maxdepth 1 -type f -exec cp -p -t "$bundle_root/normative" {} +
fi
"$script_dir/nvcr_artifacts.py" validate "$bundle_root" --json >/dev/null

manifest_tmp="$staging_root/ENGINE-ASSET-MANIFEST.sha256.tmp"
(
    cd "$staging_root/$asset_name"
    find . -type f ! -name ENGINE-ASSET-MANIFEST.sha256 -print0 |
        LC_ALL=C sort -z |
        xargs -0 sha256sum >"$manifest_tmp"
)
mv "$manifest_tmp" "$staging_root/$asset_name/ENGINE-ASSET-MANIFEST.sha256"

archive="$output_dir/$asset_name.tar.gz"
tar -C "$staging_root" --sort=name --mtime="UTC 1970-01-01" "${mode[@]}" \
    --owner=0 --group=0 --numeric-owner -czf "$archive" "$asset_name"
(
    cd "$output_dir"
    sha256sum "$(basename "$archive")" >"$(basename "$archive").sha256"
)
size_bytes="$(stat -c '%s' "$archive")"
if ((size_bytes >= 2147483648)); then
    echo "engine release asset is >= 2 GiB: $archive" >&2
    exit 1
fi
echo "Wrote $archive and $archive.sha256"
