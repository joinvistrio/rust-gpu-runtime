#!/usr/bin/env bash
# Build llama.cpp (CPU-only, Release, native, OpenMP) and the bench harness.
# Usage: build.sh [OUT_BINARY]   (default $LLAMA_BUILD_DIR/bin/rgr-bench)
# Environment:
#   LLAMA_CPP_DIR    source tree (default /home/claude/competitors/llama.cpp)
#   LLAMA_BUILD_DIR  build tree (default $LLAMA_CPP_DIR/build); an existing libllama.so there is reused,
#                    so this also builds the harness against another build, e.g. build-mkl (see README.md)
#   LLAMA_TAG        suffix for the recorded build id (e.g. +blas-mkl)
set -euo pipefail
LLAMA_CPP_DIR=${LLAMA_CPP_DIR:-/home/claude/competitors/llama.cpp}
BUILD=${LLAMA_BUILD_DIR:-$LLAMA_CPP_DIR/build}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$BUILD/bin/rgr-bench}

if [ ! -f "$BUILD/bin/libllama.so" ]; then
  cmake -S "$LLAMA_CPP_DIR" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF
  cmake --build "$BUILD" -j"$(nproc)" --target llama
fi

COMMIT=$(git -c safe.directory='*' -C "$LLAMA_CPP_DIR" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)
g++ -std=c++17 -O3 -march=native -DLLAMA_COMMIT_STR="\"$COMMIT${LLAMA_TAG:-}\"" \
  -I"$LLAMA_CPP_DIR/include" -I"$LLAMA_CPP_DIR/ggml/include" \
  "$HERE/bench.cpp" -o "$OUT.tmp" \
  -L"$BUILD/bin" -lllama -lggml -lggml-cpu -lggml-base -Wl,-rpath,"$BUILD/bin"
mv -f "$OUT.tmp" "$OUT"   # atomic: never overwrite a binary that may be running
echo "built $OUT"
