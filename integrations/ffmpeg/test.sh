#!/usr/bin/env bash
# Tests FFmpeg with NVCR, for one codec, on a GPU:
#
#   test.sh NVCR_PREFIX WORK_DIR CODEC ENGINE_DIR [PROVIDER]
#
# NVCR_PREFIX and WORK_DIR are those of build.sh. The prefix may have been moved since.
set -euo pipefail

if (($# < 4)); then
    sed -n '2,/^set/{/^#/s/^# \{0,1\}//p}' "${BASH_SOURCE[0]}" >&2
    exit 2
fi
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
prefix="$(cd "$1" && pwd)"
libraries="$(echo "$2"/ffmpeg-*/)"
codec="$3" engine="$4" provider="${5:-}"
scratch="$(mktemp -d)"
trap 'rm -rf -- "$scratch"' EXIT

# Blurred, because test_bit_rate needs a first keyframe that costs about what the encoder expects of a camera picture.
"$prefix/bin/nvcr-ffmpeg" -v error -nostdin -f lavfi -i testsrc2=size=176x144:rate=25,gblur=sigma=2 -frames:v 60 \
    -pix_fmt yuv420p -f rawvideo "$scratch/clip.yuv"

# Through libavcodec, as an application uses it.
cc "$here/api_tests.c" -o "$scratch/api_tests" -I"$libraries" \
    "$libraries"/lib{avcodec/libavcodec,swresample/libswresample,avutil/libavutil}.a \
    -L"$prefix/lib" -Wl,-rpath,"$prefix/lib" -lnvcr -lz -lm -ldl -pthread
"$scratch/api_tests" "$engine" "$scratch/clip.yuv" 176 144 "$codec" ${provider:+"$provider"}

# Through the commands, with files.
python3 "$here/test_ffmpeg.py" --bin-dir "$prefix/bin" --codec "$codec" --engine-dir "$engine" \
    ${provider:+--provider "$provider"} --input "$scratch/clip.yuv" --size 176x144
