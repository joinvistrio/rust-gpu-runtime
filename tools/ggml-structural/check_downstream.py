#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Build a real external Cargo consumer and run with explicit native loader paths."""
import argparse
import json
import os
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--native', required=True, type=Path)
parser.add_argument('--output', required=True, type=Path)
args = parser.parse_args()
native = args.native.resolve(strict=True)
output = args.output.resolve()
output.mkdir(parents=True, exist_ok=False)
(output / 'src').mkdir()
crate = Path(__file__).resolve().parents[2] / 'crates/backend-nvidia'
(output / 'Cargo.toml').write_text(
    '[package]\nname="ggml-downstream-check"\nversion="0.0.0"\nedition="2021"\n'
    '[workspace]\n[dependencies]\nbackend-nvidia={path='
    + json.dumps(str(crate)) + ',features=["ggml-structural"]}\n'
)
(output / 'src/main.rs').write_text('''
use backend_nvidia::{
    DecoderGraphError, DecoderGraphShape, DecoderKvGraphShape, DecoderKvStructuralGraph,
    DecoderStructuralGraph, EmbeddingNormError, EmbeddingNormShape, StructuralGraph,
};
fn main() {
    assert!(StructuralGraph::available());
    let table = [0.; 24];
    let weights = [1.; 8];
    let ids = [2, 0, 2];
    let request = EmbeddingNormShape::new(3,8,3,1e-5).unwrap()
        .request(&table,&weights,&ids).unwrap();
    let graph = request.structural_graph().unwrap();
    assert!(graph.inspect());
    assert_eq!(graph.execute(), Err(EmbeddingNormError::ExecutorUnavailable));

    assert!(DecoderStructuralGraph::available());
    let dec_ids = [1, 1, 7];
    let dec_pos = [0, 1, 2];
    let dec_req = DecoderGraphShape::new(8, 8, 12, 2, 2, 32, 3, 1e-5, 10000.0)
        .unwrap()
        .request(&dec_ids, &dec_pos)
        .unwrap();
    let dec_graph = dec_req.structural_graph().unwrap();
    assert!(dec_graph.inspect());
    assert_eq!(dec_graph.node_count(), Some(62));
    assert_eq!(dec_graph.execute(), Err(DecoderGraphError::ExecutorUnavailable));

    assert!(DecoderKvStructuralGraph::available());
    let kv_prefill_req = DecoderKvGraphShape::new(8, 8, 12, 2, 2, 32, 0, 3, 1e-5, 10000.0)
        .unwrap()
        .request(&dec_ids, &dec_pos)
        .unwrap();
    let kv_prefill = kv_prefill_req.structural_graph().unwrap();
    assert!(kv_prefill.inspect());
    assert_eq!(kv_prefill.node_count(), Some(72));
    assert_eq!(kv_prefill.execute(), Err(DecoderGraphError::ExecutorUnavailable));

    let kv_decode_ids = [4];
    let kv_decode_pos = [3];
    let kv_decode_req = DecoderKvGraphShape::new(8, 8, 12, 2, 2, 32, 3, 1, 1e-5, 10000.0)
        .unwrap()
        .request(&kv_decode_ids, &kv_decode_pos)
        .unwrap();
    let kv_decode = kv_decode_req.structural_graph().unwrap();
    assert!(kv_decode.inspect());
    assert_eq!(kv_decode.node_count(), Some(72));
    assert_eq!(kv_decode.execute(), Err(DecoderGraphError::ExecutorUnavailable));
}
''')
env = os.environ.copy()
env['GGML_STRUCTURAL_DIR'] = str(native)
env['CARGO_TARGET_DIR'] = str(output / 'target')
subprocess.run(['cargo', 'build', '--offline', '--manifest-path', str(output / 'Cargo.toml')],
               env=env, check=True)
# Dependency build scripts do not propagate executable RUNPATH to consumers.
# Set both paths here, without inheriting unrelated library lookup directories.
env['LD_LIBRARY_PATH'] = os.pathsep.join([str(native), str(native / 'build/src')])
subprocess.run([str(output / 'target/debug/ggml-downstream-check')], env=env, check=True)
print('External consumer: graph inspection PASS; numerical execution unavailable')
