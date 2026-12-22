#!/usr/bin/env bash
# Build and run the candle competitor harness (see PROTOCOL.md).
#   ./run.sh mklroot          assemble MKLROOT from the unpacked PyPI wheels (once)
#   ./run.sh build            build default (gemm) and mkl binaries
#   ./run.sh check [MODEL]    accuracy vs FP64 NumPy (default model s)
#   ./run.sh bench [MODEL]    protocol run, JSON per backend (default model m)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
C=${COMPETITORS_DIR:-/home/claude/competitors}
MODELS=/home/claude/bench-models
OUT=$C/candle-out; mkdir -p "$OUT"
cd "$HERE"
case "${1:-bench}" in
  mklroot)
    # Assemble $C/mkl/mklroot from the PyPI wheels mkl-static 2024.2.2, mkl-include
    # 2024.2.2 and intel-openmp 2024.2.3, each unpacked (unzip) into $C/mkl/root.
    # include must be a real directory: intel-mkl-src searches MKLROOT without
    # following directory symlinks, so with a symlink it does not find mkl.h,
    # emits no link flags and the build fails at link time. The libraries are hard links.
    W=$C/mkl/root; R=$C/mkl/mklroot
    [ -L $R/include ] && unlink $R/include
    mkdir -p $R/include $R/lib/intel64
    cp -r $W/mkl_include-2024.2.2.data/data/include/. $R/include/
    cp -lf $W/mkl_static-2024.2.2.data/data/lib/*.a $W/intel_openmp-2024.2.3.data/data/lib/libiomp5.a $R/lib/intel64/ ;;
  build)
    CARGO_TARGET_DIR=$C/candle-target cargo build --release
    cp $C/candle-target/release/candle-bench $C/candle-bench-default
    # MKL from the tree that "run.sh mklroot" assembles; the intel-mkl-src
    # ocipkg download does not work behind this proxy.
    [ -d $C/mkl/mklroot/include ] && [ ! -L $C/mkl/mklroot/include ] || "$HERE/run.sh" mklroot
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
    KMP_BLOCKTIME=0 $C/candle-bench-mkl $MODELS/$m | tee $OUT/$m-mkl-blocktime0.json
    # candle's own spinning pool off (MKL keeps 4 threads): best prefill, see PROTOCOL.md.
    CANDLE_NUM_THREADS=1 $C/candle-bench-mkl $MODELS/$m | tee $OUT/$m-mkl-pool1.json ;;
esac
