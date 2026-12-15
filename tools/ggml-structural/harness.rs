// SPDX-License-Identifier: GPL-2.0-only
//! Structural ABI test only: no backend, tensor data or numerical compute.
use std::ffi::c_void;

unsafe extern "C" {
    fn structural_create(
        vocab: i32,
        hidden: i32,
        count: i32,
        epsilon: f32,
        ids: *const i32,
    ) -> *mut c_void;
    fn structural_inspect(graph: *mut c_void) -> i32;
    fn structural_destroy(graph: *mut c_void);

    #[allow(clippy::too_many_arguments)]
    fn decoder_structural_create(
        vocab: i32,
        hidden: i32,
        intermediate: i32,
        num_layers: i32,
        num_heads: i32,
        max_seq: i32,
        count: i32,
        epsilon: f32,
        rope_theta: f32,
        ids: *const i32,
        positions: *const i32,
    ) -> *mut c_void;
    fn decoder_structural_inspect(graph: *mut c_void) -> i32;
    fn decoder_structural_node_count(graph: *mut c_void) -> i32;
    fn decoder_structural_destroy(graph: *mut c_void);

    #[allow(clippy::too_many_arguments)]
    fn decoder_kv_structural_create(
        vocab: i32,
        hidden: i32,
        intermediate: i32,
        num_layers: i32,
        num_heads: i32,
        max_seq: i32,
        past_len: i32,
        count: i32,
        epsilon: f32,
        rope_theta: f32,
        ids: *const i32,
        positions: *const i32,
    ) -> *mut c_void;
    fn decoder_kv_structural_inspect(graph: *mut c_void) -> i32;
    fn decoder_kv_structural_node_count(graph: *mut c_void) -> i32;
    fn decoder_kv_structural_destroy(graph: *mut c_void);
}

#[derive(Debug, PartialEq)]
enum Error {
    Dimensions,
    Epsilon,
    Ids,
    Overflow,
    Native,
    Unavailable,
}
struct Request<'a> {
    vocab: i32,
    hidden: i32,
    ids: &'a [i32],
    epsilon: f32,
}
impl<'a> Request<'a> {
    fn new(vocab: usize, hidden: usize, ids: &'a [i32], epsilon: f64) -> Result<Self, Error> {
        if [vocab, hidden, ids.len()]
            .iter()
            .any(|&n| n == 0 || n > i32::MAX as usize)
        {
            return Err(Error::Dimensions);
        }
        let eps = epsilon as f32;
        if !epsilon.is_finite() || epsilon <= 0. || !eps.is_finite() || eps <= 0. {
            return Err(Error::Epsilon);
        }
        for (a, b) in [
            (vocab, hidden),
            (ids.len(), hidden),
            (hidden, 1),
            (ids.len(), 1),
        ] {
            a.checked_mul(b)
                .and_then(|n| n.checked_mul(4))
                .filter(|&n| n <= isize::MAX as usize)
                .ok_or(Error::Overflow)?;
        }
        if ids.iter().any(|&id| id < 0 || id as usize >= vocab) {
            return Err(Error::Ids);
        }
        Ok(Self {
            vocab: vocab as i32,
            hidden: hidden as i32,
            ids,
            epsilon: eps,
        })
    }
    fn build(&self) -> Result<Graph, Error> {
        // SAFETY: validated positive dimensions/epsilon and borrowed IDs with
        // exactly count entries remain alive through this synchronous call.
        let ptr = unsafe {
            structural_create(
                self.vocab,
                self.hidden,
                self.ids.len() as i32,
                self.epsilon,
                self.ids.as_ptr(),
            )
        };
        if ptr.is_null() {
            Err(Error::Native)
        } else {
            Ok(Graph(ptr))
        }
    }
}
struct Graph(*mut c_void);
impl Graph {
    fn inspect(&self) -> bool {
        // SAFETY: pointer uniquely owned until Drop; bridge checks graph schema.
        unsafe { structural_inspect(self.0) == 1 }
    }
    fn compute(&self) -> Result<(), Error> {
        Err(Error::Unavailable)
    }
}
impl Drop for Graph {
    fn drop(&mut self) {
        // SAFETY: only constructor receives ownership; Drop runs exactly once.
        unsafe { structural_destroy(self.0) }
    }
}

#[test]
fn rejects_invalid_requests_before_native_graph_creation() {
    for (v, h, ids, eps, error) in [
        (0, 8, vec![0], 1e-5, Error::Dimensions),
        (3, 0, vec![0], 1e-5, Error::Dimensions),
        (3, 8, vec![], 1e-5, Error::Dimensions),
        (i32::MAX as usize + 1, 8, vec![0], 1e-5, Error::Dimensions),
        (3, 8, vec![-1], 1e-5, Error::Ids),
        (3, 8, vec![3], 1e-5, Error::Ids),
        (3, 8, vec![0], f64::NAN, Error::Epsilon),
        (3, 8, vec![0], f64::MAX, Error::Epsilon),
        (3, 8, vec![0], f64::MIN_POSITIVE, Error::Epsilon),
        (
            i32::MAX as usize,
            i32::MAX as usize,
            vec![0],
            1e-5,
            Error::Overflow,
        ),
    ] {
        assert_eq!(Request::new(v, h, &ids, eps).err(), Some(error));
    }
}

#[test]
fn real_upstream_graph_types_dimensions_edges_and_raii() {
    for _ in 0..32 {
        let request = Request::new(3, 8, &[2, 0, 2], 1e-5).unwrap();
        let graph = request.build().unwrap();
        assert!(graph.inspect(), "native graph schema mismatch");
        assert_eq!(graph.compute(), Err(Error::Unavailable));
        // Repeated construction/destruction exercises Rust Drop across C ABI.
    }
}

#[test]
fn native_boundary_also_rejects_invalid_metadata_before_upstream_asserts() {
    let ids = [0, -1, 3];
    // SAFETY: each non-null pointer below addresses enough I32 elements for
    // its positive count; bridge validates all other arguments before ggml.
    unsafe {
        assert!(structural_create(0, 8, 1, 1e-5, ids.as_ptr()).is_null());
        assert!(structural_create(3, 0, 1, 1e-5, ids.as_ptr()).is_null());
        assert!(structural_create(3, 8, 0, 1e-5, ids.as_ptr()).is_null());
        assert!(structural_create(3, 8, 1, f32::NAN, ids.as_ptr()).is_null());
        assert!(structural_create(3, 8, 1, 0.0, ids.as_ptr()).is_null());
        assert!(structural_create(3, 8, 1, 1e-5, std::ptr::null()).is_null());
        assert!(structural_create(3, 8, 2, 1e-5, ids.as_ptr()).is_null());
        assert!(structural_create(3, 8, 1, 1e-5, ids.as_ptr().add(2)).is_null());
    }
}

struct DecoderGraph(*mut c_void);
impl DecoderGraph {
    fn inspect(&self) -> bool {
        // SAFETY: pointer uniquely owned until Drop; bridge inspects schema.
        unsafe { decoder_structural_inspect(self.0) == 1 }
    }
    fn node_count(&self) -> i32 {
        // SAFETY: pointer uniquely owned until Drop.
        unsafe { decoder_structural_node_count(self.0) }
    }
    fn compute(&self) -> Result<(), Error> {
        Err(Error::Unavailable)
    }
}
impl Drop for DecoderGraph {
    fn drop(&mut self) {
        // SAFETY: only constructor receives ownership; Drop runs once.
        unsafe { decoder_structural_destroy(self.0) }
    }
}

#[test]
fn real_upstream_full_decoder_graph_types_edges_precision_and_raii() {
    // Matches tests/fixtures/oracle_decoder/config.json:
    // vocab=8, hidden=8, intermediate=12, layers=2, heads=2, max_seq=32
    let ids = [1, 1, 7];
    let positions = [0, 1, 2];
    for _ in 0..16 {
        // SAFETY: validated inputs live through synchronous create.
        let ptr = unsafe {
            decoder_structural_create(
                8,
                8,
                12,
                2,
                2,
                32,
                ids.len() as i32,
                1e-5,
                10000.0,
                ids.as_ptr(),
                positions.as_ptr(),
            )
        };
        assert!(!ptr.is_null(), "decoder graph creation failed");
        let graph = DecoderGraph(ptr);
        assert_eq!(graph.node_count(), 4 + 29 * 2);
        assert!(graph.inspect(), "decoder graph schema mismatch");
        assert_eq!(graph.compute(), Err(Error::Unavailable));
    }
    // Single-token, single-head, nonzero position boundary case.
    let single_id = [0];
    let single_pos = [5];
    let ptr = unsafe {
        decoder_structural_create(
            4,
            4,
            6,
            1,
            1,
            16,
            1,
            1e-5,
            10000.0,
            single_id.as_ptr(),
            single_pos.as_ptr(),
        )
    };
    assert!(!ptr.is_null(), "single-token decoder graph failed");
    let graph = DecoderGraph(ptr);
    assert_eq!(graph.node_count(), 4 + 29);
    assert!(graph.inspect());
    assert_eq!(graph.compute(), Err(Error::Unavailable));
}

#[test]
fn native_decoder_boundary_rejects_invalid_metadata_before_upstream_asserts() {
    let ids = [1, 2];
    let pos = [0, 1];
    let bad_pos_gap = [0, 2];
    let bad_pos_oob = [31, 32];
    let bad_id = [0, 8];
    // SAFETY: every non-null slice addresses at least count elements.
    unsafe {
        // Invalid dimensions, odd head_dim (6/2=3), non-divisible hidden/heads, >64 layers.
        assert!(decoder_structural_create(0, 8, 12, 2, 2, 32, 2, 1e-5, 10000.0, ids.as_ptr(), pos.as_ptr()).is_null());
        assert!(decoder_structural_create(8, 6, 12, 2, 2, 32, 2, 1e-5, 10000.0, ids.as_ptr(), pos.as_ptr()).is_null());
        assert!(decoder_structural_create(8, 8, 12, 2, 3, 32, 2, 1e-5, 10000.0, ids.as_ptr(), pos.as_ptr()).is_null());
        assert!(decoder_structural_create(8, 8, 12, 65, 2, 32, 2, 1e-5, 10000.0, ids.as_ptr(), pos.as_ptr()).is_null());
        assert!(decoder_structural_create(8, 8, 12, 2, 2, 1, 2, 1e-5, 10000.0, ids.as_ptr(), pos.as_ptr()).is_null());
        // Invalid epsilon / rope_theta.
        assert!(decoder_structural_create(8, 8, 12, 2, 2, 32, 2, 0.0, 10000.0, ids.as_ptr(), pos.as_ptr()).is_null());
        assert!(decoder_structural_create(8, 8, 12, 2, 2, 32, 2, 1e-5, f32::NAN, ids.as_ptr(), pos.as_ptr()).is_null());
        assert!(decoder_structural_create(8, 8, 12, 2, 2, 32, 2, 1e-5, -1.0, ids.as_ptr(), pos.as_ptr()).is_null());
        // Null pointers and invalid IDs/positions.
        assert!(decoder_structural_create(8, 8, 12, 2, 2, 32, 2, 1e-5, 10000.0, std::ptr::null(), pos.as_ptr()).is_null());
        assert!(decoder_structural_create(8, 8, 12, 2, 2, 32, 2, 1e-5, 10000.0, ids.as_ptr(), std::ptr::null()).is_null());
        assert!(decoder_structural_create(8, 8, 12, 2, 2, 32, 2, 1e-5, 10000.0, bad_id.as_ptr(), pos.as_ptr()).is_null());
        assert!(decoder_structural_create(8, 8, 12, 2, 2, 32, 2, 1e-5, 10000.0, ids.as_ptr(), bad_pos_gap.as_ptr()).is_null());
        assert!(decoder_structural_create(8, 8, 12, 2, 2, 32, 2, 1e-5, 10000.0, ids.as_ptr(), bad_pos_oob.as_ptr()).is_null());
        assert_eq!(decoder_structural_inspect(std::ptr::null_mut()), 0);
        assert_eq!(decoder_structural_node_count(std::ptr::null_mut()), -1);
    }
}

struct DecoderKvGraph(*mut c_void);
impl DecoderKvGraph {
    fn inspect(&self) -> bool {
        // SAFETY: pointer uniquely owned until Drop; bridge inspects KV schema and order.
        unsafe { decoder_kv_structural_inspect(self.0) == 1 }
    }
    fn node_count(&self) -> i32 {
        // SAFETY: pointer uniquely owned until Drop.
        unsafe { decoder_kv_structural_node_count(self.0) }
    }
    fn compute(&self) -> Result<(), Error> {
        Err(Error::Unavailable)
    }
}
impl Drop for DecoderKvGraph {
    fn drop(&mut self) {
        // SAFETY: only constructor receives ownership; Drop runs once.
        unsafe { decoder_kv_structural_destroy(self.0) }
    }
}

#[test]
fn real_upstream_kv_decoder_graph_prefill_decode_chunked_and_raii() {
    // Prefill (past_len=0, count=3) matching oracle_decoder config.
    let prefill_ids = [1, 1, 7];
    let prefill_pos = [0, 1, 2];
    for _ in 0..16 {
        // SAFETY: validated inputs live through synchronous create.
        let ptr = unsafe {
            decoder_kv_structural_create(
                8,
                8,
                12,
                2,
                2,
                32,
                0,
                prefill_ids.len() as i32,
                1e-5,
                10000.0,
                prefill_ids.as_ptr(),
                prefill_pos.as_ptr(),
            )
        };
        assert!(!ptr.is_null(), "kv prefill graph creation failed");
        let graph = DecoderKvGraph(ptr);
        assert_eq!(graph.node_count(), 4 + 34 * 2);
        assert!(graph.inspect(), "kv prefill graph schema mismatch");
        assert_eq!(graph.compute(), Err(Error::Unavailable));
    }

    // Single-token incremental decode (past_len=3, count=1, pos=[3]).
    let decode_id = [4];
    let decode_pos = [3];
    let ptr = unsafe {
        decoder_kv_structural_create(
            8,
            8,
            12,
            2,
            2,
            32,
            3,
            1,
            1e-5,
            10000.0,
            decode_id.as_ptr(),
            decode_pos.as_ptr(),
        )
    };
    assert!(!ptr.is_null(), "kv single-token decode graph failed");
    let graph = DecoderKvGraph(ptr);
    assert_eq!(graph.node_count(), 4 + 34 * 2);
    assert!(graph.inspect(), "kv decode graph schema mismatch");
    assert_eq!(graph.compute(), Err(Error::Unavailable));

    // Chunked continuation filling up to max_seq (past_len=29, count=3, total=32).
    let chunk_ids = [0, 3, 7];
    let chunk_pos = [29, 30, 31];
    let ptr = unsafe {
        decoder_kv_structural_create(
            8,
            8,
            12,
            2,
            2,
            32,
            29,
            3,
            1e-5,
            10000.0,
            chunk_ids.as_ptr(),
            chunk_pos.as_ptr(),
        )
    };
    assert!(!ptr.is_null(), "kv chunked boundary graph failed");
    let graph = DecoderKvGraph(ptr);
    assert_eq!(graph.node_count(), 4 + 34 * 2);
    assert!(graph.inspect(), "kv chunked graph schema mismatch");
    assert_eq!(graph.compute(), Err(Error::Unavailable));
}

#[test]
fn native_kv_decoder_boundary_rejects_invalid_metadata_before_upstream_asserts() {
    let ids = [1, 2];
    let pos = [4, 5];
    let pos_below_past = [3, 4];
    let pos_gap = [4, 6];
    let pos_oob = [31, 32];
    let bad_id = [0, 8];
    // SAFETY: every non-null slice addresses at least count elements.
    unsafe {
        // Negative past_len, past_len >= max_seq, past_len + count > max_seq.
        assert!(decoder_kv_structural_create(8, 8, 12, 2, 2, 32, -1, 2, 1e-5, 10000.0, ids.as_ptr(), pos.as_ptr()).is_null());
        assert!(decoder_kv_structural_create(8, 8, 12, 2, 2, 32, 32, 1, 1e-5, 10000.0, ids.as_ptr(), pos.as_ptr()).is_null());
        assert!(decoder_kv_structural_create(8, 8, 12, 2, 2, 32, 31, 2, 1e-5, 10000.0, ids.as_ptr(), pos.as_ptr()).is_null());
        // Invalid dimensions, odd head_dim, >64 layers.
        assert!(decoder_kv_structural_create(0, 8, 12, 2, 2, 32, 0, 2, 1e-5, 10000.0, ids.as_ptr(), pos.as_ptr()).is_null());
        assert!(decoder_kv_structural_create(8, 6, 12, 2, 2, 32, 0, 2, 1e-5, 10000.0, ids.as_ptr(), pos.as_ptr()).is_null());
        assert!(decoder_kv_structural_create(8, 8, 12, 65, 2, 32, 0, 2, 1e-5, 10000.0, ids.as_ptr(), pos.as_ptr()).is_null());
        // Invalid scalars.
        assert!(decoder_kv_structural_create(8, 8, 12, 2, 2, 32, 4, 2, 0.0, 10000.0, ids.as_ptr(), pos.as_ptr()).is_null());
        assert!(decoder_kv_structural_create(8, 8, 12, 2, 2, 32, 4, 2, 1e-5, f32::INFINITY, ids.as_ptr(), pos.as_ptr()).is_null());
        // Null pointers and invalid IDs/positions.
        assert!(decoder_kv_structural_create(8, 8, 12, 2, 2, 32, 4, 2, 1e-5, 10000.0, std::ptr::null(), pos.as_ptr()).is_null());
        assert!(decoder_kv_structural_create(8, 8, 12, 2, 2, 32, 4, 2, 1e-5, 10000.0, ids.as_ptr(), std::ptr::null()).is_null());
        assert!(decoder_kv_structural_create(8, 8, 12, 2, 2, 32, 4, 2, 1e-5, 10000.0, bad_id.as_ptr(), pos.as_ptr()).is_null());
        assert!(decoder_kv_structural_create(8, 8, 12, 2, 2, 32, 4, 2, 1e-5, 10000.0, ids.as_ptr(), pos_below_past.as_ptr()).is_null());
        assert!(decoder_kv_structural_create(8, 8, 12, 2, 2, 32, 4, 2, 1e-5, 10000.0, ids.as_ptr(), pos_gap.as_ptr()).is_null());
        assert!(decoder_kv_structural_create(8, 8, 12, 2, 2, 32, 4, 2, 1e-5, 10000.0, ids.as_ptr(), pos_oob.as_ptr()).is_null());
        assert_eq!(decoder_kv_structural_inspect(std::ptr::null_mut()), 0);
        assert_eq!(decoder_kv_structural_node_count(std::ptr::null_mut()), -1);
    }
}
