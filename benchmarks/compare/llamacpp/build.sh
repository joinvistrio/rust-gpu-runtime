#!/usr/bin/env bash
# Build llama.cpp (CPU-only, Release, native, OpenMP) and the bench harness.
# Usage: build.sh [OUT_BINARY]   (env LLAMA_CPP_DIR, default /home/claude/competitors/llama.cpp)
set -euo pipefail
LLAMA_CPP_DIR=${LLAMA_CPP_DIR:-/home/claude/competitors/llama.cpp}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$LLAMA_CPP_DIR/build/bin/rgr-bench}

if [ ! -f "$LLAMA_CPP_DIR/build/bin/libllama.so" ]; then
  cmake -S "$LLAMA_CPP_DIR" -B "$LLAMA_CPP_DIR/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF
  cmake --build "$LLAMA_CPP_DIR/build" -j"$(nproc)" --target llama
fi

COMMIT=$(git -C "$LLAMA_CPP_DIR" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)
g++ -std=c++17 -O3 -march=native -DLLAMA_COMMIT_STR="\"$COMMIT\"" \
  -I"$LLAMA_CPP_DIR/include" -I"$LLAMA_CPP_DIR/ggml/include" \
  "$HERE/bench.cpp" -o "$OUT" \
  -L"$LLAMA_CPP_DIR/build/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$LLAMA_CPP_DIR/build/bin"
echo "built $OUT"
