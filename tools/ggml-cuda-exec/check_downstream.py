#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Build and run an external Linux consumer of backend-nvidia with ggml-cuda-exec.
Verifies loader failure without explicit library paths and real GPU execution with
all three documented directories (root, build/src, build/src/ggml-cuda) in LD_LIBRARY_PATH."""
import argparse
import os
import pathlib
import subprocess

p = argparse.ArgumentParser()
p.add_argument('--native', required=True, type=pathlib.Path)
p.add_argument('--output', required=True, type=pathlib.Path)
p.add_argument('--repo', default=None, type=pathlib.Path)
args = p.parse_args()

repo = (args.repo or pathlib.Path(__file__).resolve().parents[2]).resolve()
native = args.native.resolve()
output = args.output.resolve()
crate_dir = output / 'consumer'
src_dir = crate_dir / 'src'
src_dir.mkdir(parents=True, exist_ok=True)
target_dir = output / 'target'

(crate_dir / 'Cargo.toml').write_text(
    '[package]\n'
    'name = "ggml-cuda-exec-consumer"\n'
    'version = "0.1.0"\n'
    'edition = "2021"\n\n'
    '[dependencies]\n'
    f'backend-nvidia = {{ path = "{repo / "crates" / "backend-nvidia"}", features = ["ggml-cuda-exec"] }}\n',
    encoding='utf-8',
)

(src_dir / 'main.rs').write_text(
    'use backend_nvidia::CudaDecoderExecutor;\n'
    'fn main() {\n'
    '    assert!(CudaDecoderExecutor::available(), "native ggml-cuda-exec unavailable");\n'
    '    let count = CudaDecoderExecutor::device_count().expect("device_count");\n'
    '    assert!(count >= 1, "expected at least one CUDA device");\n'
    '    println!("DOWNSTREAM_CUDA_EXEC_OK devices={count}");\n'
    '}\n',
    encoding='utf-8',
)

build_env = os.environ.copy()
build_env['GGML_CUDA_EXEC_DIR'] = str(native)
build_cmd = [
    'cargo', 'build', '--offline',
    '--manifest-path', str(crate_dir / 'Cargo.toml'),
    '--target-dir', str(target_dir),
]
print('+', ' '.join(build_cmd), flush=True)
subprocess.run(build_cmd, env=build_env, check=True)

binary = target_dir / 'debug' / 'ggml-cuda-exec-consumer'
assert binary.is_file(), f'missing consumer binary {binary}'

clean_env = os.environ.copy()
clean_env.pop('LD_LIBRARY_PATH', None)
clean_env.pop('LD_PRELOAD', None)
res_clean = subprocess.run([str(binary)], env=clean_env, text=True, capture_output=True)
print(f'clean env exit={res_clean.returncode} stderr={res_clean.stderr.strip()}')
if res_clean.returncode != 127 or 'libggml_cuda_exec.so' not in res_clean.stderr:
    raise SystemExit(
        f'Expected exit 127 missing libggml_cuda_exec.so without LD_LIBRARY_PATH, '
        f'got exit={res_clean.returncode} stderr={res_clean.stderr!r}'
    )

run_env = clean_env.copy()
existing_cuda = os.environ.get('LD_LIBRARY_PATH', '')
paths = [
    str(native),
    str(native / 'build' / 'src'),
    str(native / 'build' / 'src' / 'ggml-cuda'),
]
if existing_cuda:
    paths.append(existing_cuda)
run_env['LD_LIBRARY_PATH'] = ':'.join(paths)
res_ok = subprocess.run([str(binary)], env=run_env, text=True, capture_output=True, check=True)
print(f'configured env exit={res_ok.returncode} stdout={res_ok.stdout.strip()}')
assert 'DOWNSTREAM_CUDA_EXEC_OK' in res_ok.stdout
