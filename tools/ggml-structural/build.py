#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Build an already verified ggml source tree; no network or package installs."""
import argparse
import pathlib
import subprocess

p = argparse.ArgumentParser()
p.add_argument('--source', required=True, type=pathlib.Path)
p.add_argument('--output', required=True, type=pathlib.Path)
p.add_argument('--cmake', required=True)
args = p.parse_args()
here = pathlib.Path(__file__).resolve().parent
args.output.mkdir(parents=True, exist_ok=True)
build = args.output / 'build'
if (build / 'CMakeCache.txt').exists():
    raise SystemExit('Use a fresh output directory to exclude retained backend settings')
off = '''CPU CPU_ALL_VARIANTS CUDA MUSA HIP HRX VULKAN WEBGPU ZDNN VIRTGPU
VIRTGPU_BACKEND METAL RPC SYCL OPENVINO ET OPENCL HEXAGON ZENDNN CANN
BACKEND_DL NATIVE CCACHE OPENMP OPENMP_FETCH CPU_KLEIDIAI CPU_HBM BLAS
ACCELERATE LLAMAFILE BUILD_TESTS BUILD_EXAMPLES CUDA_NCCL CUDA_FA CUDA_GRAPHS
OPENCL_ADRENO_BIN_KERNELS_FETCH'''.split()
command = [args.cmake, '-S', str(args.source), '-B', str(build),
           '-DCMAKE_BUILD_TYPE=Debug', '-DBUILD_SHARED_LIBS=ON', '-DGGML_STATIC=OFF',
           '-DGGML_BACKEND_DIR=', '-DGGML_CUDA_CCCL_VERSION=',
           '-DFETCHCONTENT_FULLY_DISCONNECTED=ON']
command += ['-DGGML_' + opt + '=OFF' for opt in off]
def run(cmd):
    print('+', ' '.join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True)
run(command)
run([args.cmake, '--build', build, '--target', 'ggml', '--parallel', '2'])
cache = (build / 'CMakeCache.txt').read_text()
for opt in off:
    assert ('GGML_' + opt + ':BOOL=OFF') in cache or ('GGML_' + opt + ':UNINITIALIZED=OFF') in cache, opt
lib = build / 'src'
run(['cc', '-std=c11', '-Wall', '-Wextra', '-Werror', '-fPIC', '-shared',
     '-I', args.source / 'include', here / 'bridge.c', '-L', lib,
     '-lggml-base', '-lm', '-Wl,-rpath,' + str(lib), '-o', args.output / 'libstructural.so'])
run(['rustc', '--edition', '2021', '--test', '-D', 'warnings', here / 'harness.rs',
     '-L', 'native=' + str(args.output), '-l', 'dylib=structural',
     '-C', 'link-arg=-Wl,-rpath,' + str(args.output), '-o', args.output / 'harness'])
run([args.output / 'harness', '--nocapture', '--test-threads=1'])
