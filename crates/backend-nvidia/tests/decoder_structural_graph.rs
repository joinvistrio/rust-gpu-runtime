use backend_nvidia::{DecoderGraphError, DecoderGraphShape, DecoderStructuralGraph};

#[test]
fn decoder_structural_graph_builds_only_when_native_artifact_is_linked() {
    // Matches tests/fixtures/oracle_decoder/config.json.
    let shape = DecoderGraphShape::new(8, 8, 12, 2, 2, 32, 3, 1e-5, 10000.0).unwrap();
    let ids = [1, 1, 7];
    let positions = [3, 4, 5];
    let request = shape.request(&ids, &positions).unwrap();

    if DecoderStructuralGraph::available() {
        for _ in 0..16 {
            let graph = request.structural_graph().unwrap();
            assert!(graph.inspect());
            assert_eq!(graph.node_count(), Some(4 + 29 * 2));
            assert_eq!(graph.execute(), Err(DecoderGraphError::ExecutorUnavailable));
        }
    } else {
        assert!(matches!(
            request.structural_graph(),
            Err(DecoderGraphError::ExecutorUnavailable)
        ));
    }
    assert_eq!(
        request.execute(),
        Err(DecoderGraphError::ExecutorUnavailable)
    );
}

#[test]
#[cfg(ggml_structural_native)]
fn native_decoder_graph_owns_metadata_after_inputs_drop_and_handles_edge_shapes() {
    assert!(DecoderStructuralGraph::available());
    let graph = {
        let ids = vec![0];
        let positions = vec![5];
        DecoderGraphShape::new(4, 4, 6, 1, 1, 16, 1, 1e-5, 10000.0)
            .unwrap()
            .request(&ids, &positions)
            .unwrap()
            .structural_graph()
            .unwrap()
    };
    assert!(graph.inspect());
    assert_eq!(graph.node_count(), Some(4 + 29));
    assert_eq!(graph.execute(), Err(DecoderGraphError::ExecutorUnavailable));
}
