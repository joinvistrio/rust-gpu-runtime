use backend_nvidia::{EmbeddingNormError, EmbeddingNormShape, StructuralGraph};

#[test]
fn validated_request_builds_only_when_native_artifact_is_linked() {
    let table = [0.; 24];
    let weights = [1.; 8];
    let ids = [2, 0, 2];
    let request = EmbeddingNormShape::new(3, 8, 3, 1e-5)
        .unwrap()
        .request(&table, &weights, &ids)
        .unwrap();
    if StructuralGraph::available() {
        for _ in 0..32 {
            let graph = request.structural_graph().unwrap();
            assert!(graph.inspect());
            assert_eq!(
                graph.execute(),
                Err(EmbeddingNormError::ExecutorUnavailable)
            );
        }
    } else {
        assert!(matches!(
            request.structural_graph(),
            Err(EmbeddingNormError::ExecutorUnavailable)
        ));
    }
    assert_eq!(
        request.execute(),
        Err(EmbeddingNormError::ExecutorUnavailable)
    );
}

#[test]
#[cfg(ggml_structural_native)]
fn native_graph_owns_metadata_after_request_inputs_are_dropped() {
    assert!(StructuralGraph::available());
    let graph = {
        let table = vec![0.; 8];
        let weights = vec![1.; 8];
        let ids = vec![0];
        EmbeddingNormShape::new(1, 8, 1, 1e-5)
            .unwrap()
            .request(&table, &weights, &ids)
            .unwrap()
            .structural_graph()
            .unwrap()
    };
    assert!(graph.inspect());
}
