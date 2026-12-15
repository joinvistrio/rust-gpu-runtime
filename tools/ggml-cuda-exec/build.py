#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Build an already verified ggml source tree with CUDA only (GGML_CPU=OFF)
and compile libggml_cuda_exec.so. No network or package installs."""
import argparse
import os
import pathlib
import subprocess

p = argparse.ArgumentParser()
p.add_argument('--source', required=True, type=pathlib.Path)
p.add_argument('--output', required=True, type=pathlib.Path)
p.add_argument('--cmake', default='cmake')
p.add_argument('--cuda-arch', default='75')
p.add_argument('--build-type', default='Release', choices=['Debug', 'Release'])
p.add_argument('--jobs', default=str(max(1, min(4, os.cpu_count() or 2))))
args = p.parse_args()

here = pathlib.Path(__file__).resolve().parent
args.output = args.output.resolve()
args.source = args.source.resolve()
args.output.mkdir(parents=True, exist_ok=True)
build = args.output / 'build'
if (build / 'CMakeCache.txt').exists():
    raise SystemExit('Use a fresh output directory to exclude retained backend settings')

off = '''CPU CPU_ALL_VARIANTS MUSA HIP HRX VULKAN WEBGPU ZDNN VIRTGPU
VIRTGPU_BACKEND METAL RPC SYCL OPENVINO ET OPENCL HEXAGON ZENDNN CANN
BACKEND_DL NATIVE CCACHE OPENMP OPENMP_FETCH CPU_KLEIDIAI CPU_HBM BLAS
ACCELERATE LLAMAFILE BUILD_TESTS BUILD_EXAMPLES CUDA_NCCL CUDA_FA CUDA_GRAPHS
OPENCL_ADRENO_BIN_KERNELS_FETCH'''.split()

command = [
    args.cmake, '-S', str(args.source), '-B', str(build),
    '-DCMAKE_BUILD_TYPE=' + args.build_type,
    '-DBUILD_SHARED_LIBS=ON',
    '-DGGML_STATIC=OFF',
    '-DGGML_CUDA=ON',
    '-DCMAKE_CUDA_ARCHITECTURES=' + args.cuda_arch,
    '-DGGML_BACKEND_DIR=',
    '-DGGML_CUDA_CCCL_VERSION=',
    '-DFETCHCONTENT_FULLY_DISCONNECTED=ON',
]
command += ['-DGGML_' + opt + '=OFF' for opt in off]


def run(cmd, capture=False):
    print('+', ' '.join(map(str, cmd)), flush=True)
    return subprocess.run(
        list(map(str, cmd)),
        check=True,
        text=True,
        capture_output=capture,
    )


run(command)
run([args.cmake, '--build', build, '--target', 'ggml', '--parallel', args.jobs])

cache = (build / 'CMakeCache.txt').read_text()
assert 'GGML_CUDA:BOOL=ON' in cache, 'GGML_CUDA must be ON'
for opt in off:
    assert (
        ('GGML_' + opt + ':BOOL=OFF') in cache
        or ('GGML_' + opt + ':UNINITIALIZED=OFF') in cache
    ), opt

lib_src = build / 'src'
lib_cuda = lib_src / 'ggml-cuda'
if not (lib_cuda / 'libggml-cuda.so').exists():
    raise SystemExit(f'Expected libggml-cuda.so in {lib_cuda}')

bridge_so = args.output / 'libggml_cuda_exec.so'
run([
    'cc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-fPIC', '-shared',
    '-I', args.source / 'include',
    here / 'bridge.c',
    '-L', lib_src,
    '-L', lib_cuda,
    '-lggml', '-lggml-base', '-lggml-cuda', '-lm',
    '-Wl,-rpath,' + str(lib_src),
    '-Wl,-rpath,' + str(lib_cuda),
    '-o', bridge_so,
])

for binary in [bridge_so, lib_src / 'libggml.so']:
    dyn = run(['readelf', '-d', binary], capture=True).stdout
    if 'libggml-cpu.so' in dyn:
        raise SystemExit(f'Unexpected CPU backend dependency in {binary}')
    print(f'Verified no libggml-cpu.so dependency in {binary}')

print(f'Built ggml-cuda numerical bridge at {bridge_so}')
