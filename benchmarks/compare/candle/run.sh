#!/usr/bin/env bash
# Build and run the candle competitor harness (see PROTOCOL.md).
#   ./run.sh build            build default (gemm) and mkl binaries
#   ./run.sh check [MODEL]    accuracy vs FP64 NumPy (default model s)
#   ./run.sh bench [MODEL]    protocol run, JSON per backend (default model m)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
C=/home/claude/competitors
MODELS=/home/claude/bench-models
OUT=$C/candle-out; mkdir -p "$OUT"
cd "$HERE"
case "${1:-bench}" in
  build)
    CARGO_TARGET_DIR=$C/candle-target cargo build --release
    cp $C/candle-target/release/candle-bench $C/candle-bench-default
    # MKL 2024.2 static libs + headers + libiomp5.a unpacked from PyPI wheels
    # (mkl-static, mkl-include, intel-openmp) into $C/mkl/mklroot; the
    # intel-mkl-src ocipkg download does not work behind this proxy.
    MKLROOT=$C/mkl/mklroot CARGO_TARGET_DIR=$C/candle-target/mkl cargo build --release --features mkl
    cp $C/candle-target/mkl/release/candle-bench $C/candle-bench-mkl ;;
  check)
    m=${2:-s}
    for b in default mkl; do
      $C/candle-bench-$b $MODELS/$m --reps 1 --dump-logits $OUT/$m-$b.f32 > $OUT/$m-$b-check.json
      echo "== $b"; python3 check.py $MODELS/$m $OUT/$m-$b.f32 $OUT/$m-$b-check.json
    done ;;
  bench)
    m=${2:-m}
    $C/candle-bench-default $MODELS/$m | tee $OUT/$m-default.json
    # Default OpenMP spin-wait (best on an idle machine) and KMP_BLOCKTIME=0
    # (better when other processes compete for the cores).
    $C/candle-bench-mkl $MODELS/$m | tee $OUT/$m-mkl.json
    KMP_BLOCKTIME=0 $C/candle-bench-mkl $MODELS/$m | tee $OUT/$m-mkl-blocktime0.json ;;
esac
