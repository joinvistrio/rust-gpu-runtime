use backend_nvidia::{DecoderGraphError, DecoderKvGraphShape, DecoderKvStructuralGraph};

#[test]
fn decoder_kv_structural_graph_builds_only_when_native_artifact_is_linked() {
    let prefill_shape = DecoderKvGraphShape::new(8, 8, 12, 2, 2, 32, 0, 3, 1e-5, 10000.0).unwrap();
    let prefill_ids = [1, 1, 7];
    let prefill_pos = [0, 1, 2];
    let prefill_req = prefill_shape.request(&prefill_ids, &prefill_pos).unwrap();

    let decode_shape = DecoderKvGraphShape::new(8, 8, 12, 2, 2, 32, 3, 1, 1e-5, 10000.0).unwrap();
    let decode_ids = [4];
    let decode_pos = [3];
    let decode_req = decode_shape.request(&decode_ids, &decode_pos).unwrap();

    if DecoderKvStructuralGraph::available() {
        for _ in 0..16 {
            let g_prefill = prefill_req.structural_graph().unwrap();
            assert!(g_prefill.inspect());
            assert_eq!(g_prefill.node_count(), Some(4 + 34 * 2));
            assert_eq!(
                g_prefill.execute(),
                Err(DecoderGraphError::ExecutorUnavailable)
            );

            let g_decode = decode_req.structural_graph().unwrap();
            assert!(g_decode.inspect());
            assert_eq!(g_decode.node_count(), Some(4 + 34 * 2));
            assert_eq!(
                g_decode.execute(),
                Err(DecoderGraphError::ExecutorUnavailable)
            );
        }
    } else {
        assert!(matches!(
            prefill_req.structural_graph(),
            Err(DecoderGraphError::ExecutorUnavailable)
        ));
        assert!(matches!(
            decode_req.structural_graph(),
            Err(DecoderGraphError::ExecutorUnavailable)
        ));
    }
    assert_eq!(
        prefill_req.execute(),
        Err(DecoderGraphError::ExecutorUnavailable)
    );
    assert_eq!(
        decode_req.execute(),
        Err(DecoderGraphError::ExecutorUnavailable)
    );
}

#[test]
#[cfg(ggml_structural_native)]
fn native_kv_decoder_graph_owns_metadata_after_inputs_drop_and_handles_boundaries() {
    assert!(DecoderKvStructuralGraph::available());
    // Boundary: past_len + count == max_seq, single head, offset positions.
    let graph = {
        let ids = vec![0, 3];
        let positions = vec![14, 15];
        DecoderKvGraphShape::new(4, 4, 6, 1, 1, 16, 14, 2, 1e-5, 10000.0)
            .unwrap()
            .request(&ids, &positions)
            .unwrap()
            .structural_graph()
            .unwrap()
    };
    assert!(graph.inspect());
    assert_eq!(graph.node_count(), Some(4 + 34));
    assert_eq!(graph.execute(), Err(DecoderGraphError::ExecutorUnavailable));
}
