#!/usr/bin/env bash
# Adds FFmpeg with the libnvcr encoder and decoder to an installed NVCR, as nvcr-ffmpeg and nvcr-ffprobe:
#
#   build.sh NVCR_PREFIX WORK_DIR [CONFIGURE_OPTION...]
#
# NVCR_PREFIX holds a shared NVCR, such as the linux-x86_64-cuda package. WORK_DIR gets FFmpeg's source, which is
# downloaded unless the archive is there already, and can go afterwards. On Ubuntu this needs:
#
#   sudo apt-get install build-essential curl nasm pkg-config xz-utils zlib1g-dev libffmpeg-nvenc-dev
#
# Options go to FFmpeg's configure, for example --enable-gpl --enable-libx264. Don't pass on a binary with GPL parts:
# docs/ffmpeg.md says why.
set -euo pipefail

version=8.1.2
checksum=464beb5e7bf0c311e68b45ae2f04e9cc2af88851abb4082231742a74d97b524c

if (($# < 2)); then
    sed -n '2,/^set/{/^#/s/^# \{0,1\}//p}' "${BASH_SOURCE[0]}" >&2
    exit 2
fi
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
prefix="$(cd "$1" && pwd)"
mkdir -p "$2"
cd "$2"
shift 2

archive="ffmpeg-$version.tar.xz"
if ! sha256sum --check --status <<<"$checksum  $archive" 2>/dev/null; then
    curl -fL --retry 3 -o "$archive" "https://ffmpeg.org/releases/$archive"
    sha256sum --check <<<"$checksum  $archive"
fi

# Without autodetection the result does not depend on what else this machine has. Only zlib and NVCR are linked; the
# driver's own codecs, such as h264_nvenc, are looked up when they are used.
options=(--enable-libnvcr --disable-autodetect --enable-zlib
    --enable-ffnvcodec --enable-nvenc --enable-nvdec --enable-cuvid
    --disable-debug --disable-doc "$@"
    # For make, after configure's eval and before the shell: '$$ORIGIN/../lib'. The prefix can then be moved.
    --extra-ldexeflags="-Wl,-rpath,'\\\$\\\$ORIGIN/../lib'")

# A source tree from an earlier run is used again if it was set up in the same way.
setup="$(sha256sum <"$here/register.patch") $prefix ${options[*]}"
if [[ "$(cat "ffmpeg-$version/.nvcr-setup" 2>/dev/null)" != "$setup" ]]; then
    rm -rf "ffmpeg-$version"
    tar -xf "$archive"
    cd "ffmpeg-$version"
    patch -p1 <"$here/register.patch"
    cp "$here/libnvcr.c" libavcodec/
    PKG_CONFIG_PATH="$prefix/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}" ./configure "${options[@]}" || {
        tail -n 20 ffbuild/config.log >&2
        exit 1
    }
    echo "$setup" >.nvcr-setup
else
    cd "ffmpeg-$version"
    cp "$here/libnvcr.c" libavcodec/
fi
make -j"$(nproc)" ffmpeg ffprobe

install -m 755 ffmpeg "$prefix/bin/nvcr-ffmpeg"
install -m 755 ffprobe "$prefix/bin/nvcr-ffprobe"
install -D -m 644 COPYING.LGPLv2.1 "$prefix/share/doc/nvcr/third_party/ffmpeg/COPYING.LGPLv2.1"
"$prefix/bin/nvcr-ffmpeg" -v error -h encoder=libnvcr >/dev/null  # starts, and finds its library
echo "Installed $prefix/bin/nvcr-ffmpeg and nvcr-ffprobe"
