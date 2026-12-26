#!/usr/bin/env bash
set -euo pipefail

version=""
platform=""
install_prefix=""
output_dir="dist"

usage() {
    cat <<EOF_USAGE
Usage: $0 --version X.Y.Z --platform TAG --install-prefix DIR [options]

Packages an installed NVCR tree. Checkpoints, ONNX/model assets, TensorRT plans,
and engine bundles are deliberately rejected and never included.

Options:
  --version X.Y.Z        Release version without leading v
  --platform TAG         Public package family tag
  --install-prefix DIR   Installed NVCR prefix to package
  --output-dir DIR       Archive output directory (default: dist)
  -h, --help             Show this help
EOF_USAGE
}

while (($#)); do
    case "$1" in
    --version) version="$2"; shift 2 ;;
    --platform) platform="$2"; shift 2 ;;
    --install-prefix) install_prefix="$2"; shift 2 ;;
    --output-dir) output_dir="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *)
        echo "unknown argument: $1" >&2
        usage >&2
        exit 2
        ;;
    esac
done

if [[ -z "$version" || -z "$platform" || -z "$install_prefix" ]]; then
    usage >&2
    exit 2
fi
if [[ "$version" == v* || "$version" =~ [^0-9A-Za-z.+-] ||
      "$platform" =~ [^0-9A-Za-z._-] ]]; then
    echo "invalid version or platform label" >&2
    exit 2
fi
case "$platform" in
linux-x86_64-nvidia|linux-x86_64-cuda)
    target_profile="rtx4070-ubuntu2404.json"
    expected_machine="Advanced Micro Devices X86-64"
    ;;
linux-aarch64-jetson-l4t36|linux-aarch64-cuda)
    target_profile="orin-nano-l4t3647.json"
    expected_machine="AArch64"
    ;;
*)
    echo "unsupported release platform: $platform (expected linux-x86_64-nvidia, linux-x86_64-cuda, linux-aarch64-jetson-l4t36 or linux-aarch64-cuda)" >&2
    exit 2
    ;;
esac
if [[ ! -d "$install_prefix" ]]; then
    echo "install prefix does not exist: $install_prefix" >&2
    exit 1
fi

install_prefix="$(cd "$install_prefix" && pwd)"
mkdir -p "$output_dir"
output_dir="$(cd "$output_dir" && pwd)"
staging_root="$(mktemp -d "${TMPDIR:-/tmp}/nvcr-package.XXXXXX")"
trap 'rm -rf -- "$staging_root"' EXIT
package_name="nvcr-v$version-$platform"
package_root="$staging_root/$package_name"
mkdir -p "$package_root"
cp -a "$install_prefix/." "$package_root/"

required_files=(
    bin/nvcr
    bin/nvcr-artifacts
    share/nvcr/scripts/nvcr_device.py
    share/nvcr/scripts/backends/dcvcrt/prepare_artifacts.sh
    share/nvcr/scripts/backends/dcvcrt/build_tensorrt.sh
    share/nvcr/configs/models/dcvcrt-cvpr2025.json
    share/nvcr/configs/engine-profiles/qcif.json
    share/nvcr/configs/engine-profiles/cif.json
    share/nvcr/configs/engine-profiles/360p.json
    share/nvcr/configs/engine-profiles/540p.json
    share/nvcr/configs/engine-profiles/720p.json
    share/nvcr/configs/engine-profiles/1080p.json
    "share/nvcr/configs/targets/$target_profile"
    share/doc/nvcr/README.md
    share/doc/nvcr/ROADMAP.md
    share/doc/nvcr/LICENSE
    share/doc/nvcr/third_party/dcvc_rans/LICENSE.MIT
    share/doc/nvcr/third_party/dcvc_rans/NOTICE.txt
)
if [[ "$platform" == *-cuda ]]; then
    required_files+=(lib/libnvcr.so lib/pkgconfig/nvcr.pc)
fi
if [[ "$platform" == linux-x86_64-cuda ]]; then
    required_files+=(
        bin/nvcr-ffmpeg
        bin/nvcr-ffprobe
        share/nvcr/ffmpeg/build.sh
        share/nvcr/ffmpeg/libnvcr.c
        share/nvcr/ffmpeg/register.patch
        share/doc/nvcr/third_party/ffmpeg/COPYING.LGPLv2.1
    )
fi
for required in "${required_files[@]}"; do
    if [[ ! -f "$package_root/$required" ]]; then
        echo "release install is missing required file: $required" >&2
        exit 1
    fi
done

nvcr_reported_version="$("$package_root/bin/nvcr" --version)"
if [[ "$nvcr_reported_version" != "nvcr $version" ]]; then
    echo "release nvcr reports '$nvcr_reported_version', expected 'nvcr $version'" >&2
    exit 1
fi
artifacts_reported_version="$("$package_root/bin/nvcr-artifacts" --version)"
if [[ "$artifacts_reported_version" != "nvcr-artifacts $version" ]]; then
    echo "release nvcr-artifacts reports '$artifacts_reported_version', expected 'nvcr-artifacts $version'" >&2
    exit 1
fi

if ! command -v readelf >/dev/null 2>&1; then
    echo "release packaging requires readelf to verify the ELF architecture" >&2
    exit 1
fi
elf_machine="$(readelf -h "$package_root/bin/nvcr" | awk -F: '/^[[:space:]]*Machine:/ {gsub(/^[[:space:]]+/, "", $2); print $2; exit}')"
if [[ "$elf_machine" != "$expected_machine" ]]; then
    echo "release install has machine '$elf_machine', expected '$expected_machine' for $platform" >&2
    exit 1
fi
if [[ "$platform" == *-cuda ]]; then
    # These packages promise to need nothing but the NVIDIA driver and what every Ubuntu has.
    binaries=("$package_root/bin/nvcr" "$package_root/lib/libnvcr.so")
    [[ "$platform" == linux-x86_64-cuda ]] && binaries+=("$package_root"/bin/nvcr-{ffmpeg,ffprobe})
    needed="$(readelf -d "${binaries[@]}" |
        sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' | sort -u)"
    allowed='lib(nvcr|cuda|stdc\+\+|gcc_s|m|c|z|dl|rt|pthread)\.so\.[0-9]+|ld-linux-(x86-64\.so\.2|aarch64\.so\.1)'
    if ! grep -qx 'libcuda\.so\.1' <<<"$needed" || grep -Evxq "$allowed" <<<"$needed"; then
        echo "release nvcr is not a build with the cuda provider alone; it needs:" >&2
        echo "$needed" >&2
        exit 1
    fi
fi
if [[ "$platform" == linux-x86_64-cuda ]]; then
    ffmpeg_reported="$("$package_root/bin/nvcr-ffmpeg" -version; "$package_root/bin/nvcr-ffmpeg" -v error -encoders)"
    if [[ "$ffmpeg_reported" != *" libnvcr "* || "$ffmpeg_reported" =~ --enable-(gpl|nonfree) ]]; then
        echo "release nvcr-ffmpeg lacks the libnvcr encoder, or has parts that must not be passed on" >&2
        exit 1
    fi
fi
forbidden="$(find "$package_root" -type f \( \
    -name '*.plan' -o -name '*.engine' -o -name '*.onnx' -o \
    -name '*.pth' -o -name '*.pth.tar' -o -name 'i_entropy.bin' -o \
    -name 'i_quant.bin' -o -name 'p_entropy.bin' -o -name 'p_quant.bin' -o \
    -name 'engine_manifest.json' -o -name 'engine.sha256' -o \
    -name 'cuda_manifest.json' -o -name '*.fp16' -o -name '*.fxw' -o \
    -name '*.fxprog.json' -o -name 'tables.bin' \
    \) -print -quit)"
if [[ -n "$forbidden" ]]; then
    echo "release package contains forbidden model/engine asset: $forbidden" >&2
    exit 1
fi

manifest_tmp="$staging_root/PACKAGE-MANIFEST.sha256.tmp"
(
    cd "$package_root"
    find . -type f ! -name PACKAGE-MANIFEST.sha256 -print0 |
        LC_ALL=C sort -z |
        xargs -0 sha256sum >"$manifest_tmp"
)
mv "$manifest_tmp" "$package_root/PACKAGE-MANIFEST.sha256"
archive="$output_dir/$package_name.tar.gz"
tar -C "$staging_root" -czf "$archive" "$package_name"
(
    cd "$output_dir"
    sha256sum "$(basename "$archive")" >"$(basename "$archive").sha256"
)

echo "Wrote $archive and $archive.sha256"
