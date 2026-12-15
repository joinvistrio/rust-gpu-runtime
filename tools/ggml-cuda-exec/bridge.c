// SPDX-License-Identifier: GPL-2.0-only
// Private ggml-cuda numerical executor bridge for the dense tiny_decoder
// architecture with per-layer persistent GPU KV cache.
// Compiled exclusively against ggml-cuda with GGML_CPU=OFF (no CPU fallback).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_EXEC_MAX_LAYERS 64
#define CUDA_EXEC_FIXED_WEIGHTS 3
#define CUDA_EXEC_WEIGHTS_PER_LAYER 9
#define CUDA_EXEC_FIXED_NODES 4
#define CUDA_EXEC_KV_NODES_PER_LAYER 34

enum ggml_cuda_exec_status {
    GGML_CUDA_EXEC_OK = 0,
    GGML_CUDA_EXEC_ERR_INVALID_ARGUMENT = 1,
    GGML_CUDA_EXEC_ERR_INVALID_DEVICE = 2,
    GGML_CUDA_EXEC_ERR_NON_FINITE_INPUT = 3,
    GGML_CUDA_EXEC_ERR_UNSUPPORTED_OP = 4,
    GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED = 5,
    GGML_CUDA_EXEC_ERR_COMPUTE_FAILED = 6,
    GGML_CUDA_EXEC_ERR_NON_FINITE_OUTPUT = 7,
    GGML_CUDA_EXEC_ERR_FOREIGN_CACHE = 8,
    GGML_CUDA_EXEC_ERR_SEQUENCE_TOO_LONG = 9,
    GGML_CUDA_EXEC_ERR_INVALID_POSITIONS = 10,
};

struct ggml_cuda_exec_config {
    int32_t vocab;
    int32_t hidden;
    int32_t intermediate;
    int32_t num_layers;
    int32_t num_heads;
    int32_t max_seq;
    float epsilon;
    float rope_theta;
};

struct ggml_cuda_exec_layer_weights {
    const float *attn_norm;
    const float *q_proj;
    const float *k_proj;
    const float *v_proj;
    const float *o_proj;
    const float *ffn_norm;
    const float *gate_proj;
    const float *up_proj;
    const float *down_proj;
};

struct ggml_cuda_exec_weights {
    const float *token_embedding;
    const float *final_norm;
    const float *lm_head;
    const struct ggml_cuda_exec_layer_weights *layers;
};

struct cuda_exec_layer_weight_tensors {
    struct ggml_tensor *attn_norm_w;
    struct ggml_tensor *q_w;
    struct ggml_tensor *k_w;
    struct ggml_tensor *v_w;
    struct ggml_tensor *o_w;
    struct ggml_tensor *ffn_norm_w;
    struct ggml_tensor *gate_w;
    struct ggml_tensor *up_w;
    struct ggml_tensor *down_w;
};

struct cuda_exec_handle {
    ggml_backend_t backend;
    ggml_backend_dev_t dev;
    ggml_backend_buffer_type_t buft;
    ggml_gallocr_t galloc;

    struct ggml_context *weights_ctx;
    ggml_backend_buffer_t weights_buf;
    struct ggml_tensor *token_embedding;
    struct ggml_tensor *final_norm_w;
    struct ggml_tensor *lm_head_w;
    struct cuda_exec_layer_weight_tensors *layers;

    int32_t device;
    int32_t vocab;
    int32_t hidden;
    int32_t intermediate;
    int32_t num_layers;
    int32_t num_heads;
    int32_t head_dim;
    int32_t max_seq;
    float epsilon;
    float rope_theta;
    int32_t last_graph_nodes;
};

struct cuda_exec_kv_layer {
    struct ggml_tensor *k_cache;
    struct ggml_tensor *v_cache;
};

struct cuda_exec_kv_handle {
    const struct cuda_exec_handle *owner;
    struct ggml_context *kv_ctx;
    ggml_backend_buffer_t kv_buf;
    struct cuda_exec_kv_layer *layers;
    int32_t past_len;
    int32_t last_pos;
};

static bool checked_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0 && b > SIZE_MAX / a) {
        return false;
    }
    *out = a * b;
    return true;
}

static bool valid_f32_bytes_2d(size_t a, size_t b, size_t *out_bytes) {
    size_t elems = 0;
    size_t bytes = 0;
    if (!checked_mul_size(a, b, &elems) ||
        !checked_mul_size(elems, sizeof(float), &bytes) ||
        bytes > (size_t) PTRDIFF_MAX) {
        return false;
    }
    if (out_bytes) {
        *out_bytes = bytes;
    }
    return true;
}

static bool valid_f32_bytes_3d(size_t a, size_t b, size_t c) {
    size_t ab = 0;
    size_t elems = 0;
    size_t bytes = 0;
    return checked_mul_size(a, b, &ab) &&
           checked_mul_size(ab, c, &elems) &&
           checked_mul_size(elems, sizeof(float), &bytes) &&
           bytes <= (size_t) PTRDIFF_MAX;
}

static bool all_finite(const float *data, size_t count) {
    if (!data) {
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        if (!isfinite(data[i])) {
            return false;
        }
    }
    return true;
}

static struct ggml_tensor *mul_mat_f32(struct ggml_context *ctx,
                                       struct ggml_tensor *a,
                                       struct ggml_tensor *b) {
    struct ggml_tensor *out = ggml_mul_mat(ctx, a, b);
    if (!out) {
        return NULL;
    }
    if (!ggml_prec_set_acc(out, GGML_PREC_F32) ||
        !ggml_prec_set_src(out, GGML_PREC_F32, 1)) {
        return NULL;
    }
    return out;
}

int32_t ggml_cuda_exec_device_count(void) {
    return (int32_t) ggml_backend_cuda_get_device_count();
}

void ggml_cuda_exec_destroy(void *ptr) {
    struct cuda_exec_handle *h = ptr;
    if (!h) {
        return;
    }
    if (h->galloc) {
        ggml_gallocr_free(h->galloc);
    }
    if (h->weights_buf) {
        ggml_backend_buffer_free(h->weights_buf);
    }
    if (h->weights_ctx) {
        ggml_free(h->weights_ctx);
    }
    if (h->backend) {
        ggml_backend_free(h->backend);
    }
    free(h->layers);
    free(h);
}

int32_t ggml_cuda_exec_create(int32_t device,
                              const struct ggml_cuda_exec_config *cfg,
                              const struct ggml_cuda_exec_weights *weights,
                              void **out_handle) {
    if (!cfg || !weights || !out_handle) {
        return GGML_CUDA_EXEC_ERR_INVALID_ARGUMENT;
    }
    *out_handle = NULL;

    if (cfg->vocab <= 0 || cfg->hidden <= 0 || cfg->intermediate <= 0 ||
        cfg->num_layers <= 0 || cfg->num_layers > CUDA_EXEC_MAX_LAYERS ||
        cfg->num_heads <= 0 || cfg->max_seq <= 0 ||
        !isfinite(cfg->epsilon) || cfg->epsilon <= 0.0f ||
        !isfinite(cfg->rope_theta) || cfg->rope_theta <= 0.0f) {
        return GGML_CUDA_EXEC_ERR_INVALID_ARGUMENT;
    }
    if (cfg->hidden % cfg->num_heads != 0) {
        return GGML_CUDA_EXEC_ERR_INVALID_ARGUMENT;
    }
    const int32_t head_dim = cfg->hidden / cfg->num_heads;
    if (head_dim < 2 || head_dim % 2 != 0) {
        return GGML_CUDA_EXEC_ERR_INVALID_ARGUMENT;
    }

    size_t vocab_hidden_bytes = 0;
    size_t hidden_vec_bytes = 0;
    size_t hidden_sq_bytes = 0;
    size_t inter_hidden_bytes = 0;
    if (!valid_f32_bytes_2d((size_t) cfg->vocab, (size_t) cfg->hidden, &vocab_hidden_bytes) ||
        !valid_f32_bytes_2d((size_t) cfg->hidden, 1, &hidden_vec_bytes) ||
        !valid_f32_bytes_2d((size_t) cfg->hidden, (size_t) cfg->hidden, &hidden_sq_bytes) ||
        !valid_f32_bytes_2d((size_t) cfg->intermediate, (size_t) cfg->hidden, &inter_hidden_bytes) ||
        !valid_f32_bytes_2d((size_t) cfg->hidden, (size_t) cfg->max_seq, NULL) ||
        !valid_f32_bytes_3d((size_t) cfg->max_seq, (size_t) cfg->max_seq, (size_t) cfg->num_heads) ||
        !valid_f32_bytes_3d((size_t) head_dim, (size_t) cfg->num_heads, (size_t) cfg->max_seq)) {
        return GGML_CUDA_EXEC_ERR_INVALID_ARGUMENT;
    }

    if (!weights->token_embedding || !weights->final_norm ||
        !weights->lm_head || !weights->layers) {
        return GGML_CUDA_EXEC_ERR_INVALID_ARGUMENT;
    }

    const size_t vocab_hidden_elems = vocab_hidden_bytes / sizeof(float);
    const size_t hidden_elems = (size_t) cfg->hidden;
    const size_t hidden_sq_elems = hidden_sq_bytes / sizeof(float);
    const size_t inter_hidden_elems = inter_hidden_bytes / sizeof(float);

    if (!all_finite(weights->token_embedding, vocab_hidden_elems) ||
        !all_finite(weights->final_norm, hidden_elems) ||
        !all_finite(weights->lm_head, vocab_hidden_elems)) {
        return GGML_CUDA_EXEC_ERR_NON_FINITE_INPUT;
    }
    for (int32_t l = 0; l < cfg->num_layers; ++l) {
        const struct ggml_cuda_exec_layer_weights *lw = &weights->layers[l];
        if (!lw->attn_norm || !lw->q_proj || !lw->k_proj || !lw->v_proj ||
            !lw->o_proj || !lw->ffn_norm || !lw->gate_proj || !lw->up_proj ||
            !lw->down_proj) {
            return GGML_CUDA_EXEC_ERR_INVALID_ARGUMENT;
        }
        if (!all_finite(lw->attn_norm, hidden_elems) ||
            !all_finite(lw->q_proj, hidden_sq_elems) ||
            !all_finite(lw->k_proj, hidden_sq_elems) ||
            !all_finite(lw->v_proj, hidden_sq_elems) ||
            !all_finite(lw->o_proj, hidden_sq_elems) ||
            !all_finite(lw->ffn_norm, hidden_elems) ||
            !all_finite(lw->gate_proj, inter_hidden_elems) ||
            !all_finite(lw->up_proj, inter_hidden_elems) ||
            !all_finite(lw->down_proj, inter_hidden_elems)) {
            return GGML_CUDA_EXEC_ERR_NON_FINITE_INPUT;
        }
    }

    const int32_t dev_count = ggml_cuda_exec_device_count();
    if (device < 0 || device >= dev_count) {
        return GGML_CUDA_EXEC_ERR_INVALID_DEVICE;
    }

    struct cuda_exec_handle *h = calloc(1, sizeof(*h));
    if (!h) {
        return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
    }
    h->layers = calloc((size_t) cfg->num_layers, sizeof(*h->layers));
    if (!h->layers) {
        free(h);
        return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
    }

    h->device = device;
    h->vocab = cfg->vocab;
    h->hidden = cfg->hidden;
    h->intermediate = cfg->intermediate;
    h->num_layers = cfg->num_layers;
    h->num_heads = cfg->num_heads;
    h->head_dim = head_dim;
    h->max_seq = cfg->max_seq;
    h->epsilon = cfg->epsilon;
    h->rope_theta = cfg->rope_theta;

    h->backend = ggml_backend_cuda_init(device);
    if (!h->backend || !ggml_backend_is_cuda(h->backend)) {
        ggml_cuda_exec_destroy(h);
        return GGML_CUDA_EXEC_ERR_INVALID_DEVICE;
    }
    h->dev = ggml_backend_get_device(h->backend);
    h->buft = ggml_backend_get_default_buffer_type(h->backend);
    if (!h->dev || !h->buft) {
        ggml_cuda_exec_destroy(h);
        return GGML_CUDA_EXEC_ERR_INVALID_DEVICE;
    }

    const size_t weight_tensors =
        (size_t) CUDA_EXEC_FIXED_WEIGHTS +
        (size_t) cfg->num_layers * CUDA_EXEC_WEIGHTS_PER_LAYER;
    size_t weights_arena = 0;
    if (!checked_mul_size(ggml_tensor_overhead(), weight_tensors, &weights_arena)) {
        ggml_cuda_exec_destroy(h);
        return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
    }
    h->weights_ctx = ggml_init((struct ggml_init_params){weights_arena, NULL, true});
    if (!h->weights_ctx) {
        ggml_cuda_exec_destroy(h);
        return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
    }

    h->token_embedding = ggml_new_tensor_2d(h->weights_ctx, GGML_TYPE_F32, cfg->hidden, cfg->vocab);
    h->final_norm_w = ggml_new_tensor_1d(h->weights_ctx, GGML_TYPE_F32, cfg->hidden);
    h->lm_head_w = ggml_new_tensor_2d(h->weights_ctx, GGML_TYPE_F32, cfg->hidden, cfg->vocab);
    if (!h->token_embedding || !h->final_norm_w || !h->lm_head_w) {
        ggml_cuda_exec_destroy(h);
        return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
    }

    for (int32_t l = 0; l < cfg->num_layers; ++l) {
        struct cuda_exec_layer_weight_tensors *lt = &h->layers[l];
        lt->attn_norm_w = ggml_new_tensor_1d(h->weights_ctx, GGML_TYPE_F32, cfg->hidden);
        lt->q_w = ggml_new_tensor_2d(h->weights_ctx, GGML_TYPE_F32, cfg->hidden, cfg->hidden);
        lt->k_w = ggml_new_tensor_2d(h->weights_ctx, GGML_TYPE_F32, cfg->hidden, cfg->hidden);
        lt->v_w = ggml_new_tensor_2d(h->weights_ctx, GGML_TYPE_F32, cfg->hidden, cfg->hidden);
        lt->o_w = ggml_new_tensor_2d(h->weights_ctx, GGML_TYPE_F32, cfg->hidden, cfg->hidden);
        lt->ffn_norm_w = ggml_new_tensor_1d(h->weights_ctx, GGML_TYPE_F32, cfg->hidden);
        lt->gate_w = ggml_new_tensor_2d(h->weights_ctx, GGML_TYPE_F32, cfg->hidden, cfg->intermediate);
        lt->up_w = ggml_new_tensor_2d(h->weights_ctx, GGML_TYPE_F32, cfg->hidden, cfg->intermediate);
        lt->down_w = ggml_new_tensor_2d(h->weights_ctx, GGML_TYPE_F32, cfg->intermediate, cfg->hidden);
        if (!lt->attn_norm_w || !lt->q_w || !lt->k_w || !lt->v_w || !lt->o_w ||
            !lt->ffn_norm_w || !lt->gate_w || !lt->up_w || !lt->down_w) {
            ggml_cuda_exec_destroy(h);
            return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
        }
    }

    h->weights_buf = ggml_backend_alloc_ctx_tensors(h->weights_ctx, h->backend);
    if (!h->weights_buf) {
        ggml_cuda_exec_destroy(h);
        return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
    }
    ggml_backend_buffer_set_usage(h->weights_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    ggml_backend_tensor_set(h->token_embedding, weights->token_embedding, 0, vocab_hidden_bytes);
    ggml_backend_tensor_set(h->final_norm_w, weights->final_norm, 0, hidden_vec_bytes);
    ggml_backend_tensor_set(h->lm_head_w, weights->lm_head, 0, vocab_hidden_bytes);

    for (int32_t l = 0; l < cfg->num_layers; ++l) {
        const struct ggml_cuda_exec_layer_weights *lw = &weights->layers[l];
        struct cuda_exec_layer_weight_tensors *lt = &h->layers[l];
        ggml_backend_tensor_set(lt->attn_norm_w, lw->attn_norm, 0, hidden_vec_bytes);
        ggml_backend_tensor_set(lt->q_w, lw->q_proj, 0, hidden_sq_bytes);
        ggml_backend_tensor_set(lt->k_w, lw->k_proj, 0, hidden_sq_bytes);
        ggml_backend_tensor_set(lt->v_w, lw->v_proj, 0, hidden_sq_bytes);
        ggml_backend_tensor_set(lt->o_w, lw->o_proj, 0, hidden_sq_bytes);
        ggml_backend_tensor_set(lt->ffn_norm_w, lw->ffn_norm, 0, hidden_vec_bytes);
        ggml_backend_tensor_set(lt->gate_w, lw->gate_proj, 0, inter_hidden_bytes);
        ggml_backend_tensor_set(lt->up_w, lw->up_proj, 0, inter_hidden_bytes);
        ggml_backend_tensor_set(lt->down_w, lw->down_proj, 0, inter_hidden_bytes);
    }

    h->galloc = ggml_gallocr_new(h->buft);
    if (!h->galloc) {
        ggml_cuda_exec_destroy(h);
        return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
    }

    ggml_backend_synchronize(h->backend);
    *out_handle = h;
    return GGML_CUDA_EXEC_OK;
}

void ggml_cuda_exec_kv_destroy(void *ptr) {
    struct cuda_exec_kv_handle *kv = ptr;
    if (!kv) {
        return;
    }
    if (kv->kv_buf) {
        ggml_backend_buffer_free(kv->kv_buf);
    }
    if (kv->kv_ctx) {
        ggml_free(kv->kv_ctx);
    }
    free(kv->layers);
    free(kv);
}

int32_t ggml_cuda_exec_kv_create(void *exec_ptr, void **out_kv) {
    if (!exec_ptr || !out_kv) {
        return GGML_CUDA_EXEC_ERR_INVALID_ARGUMENT;
    }
    *out_kv = NULL;
    struct cuda_exec_handle *h = exec_ptr;

    struct cuda_exec_kv_handle *kv = calloc(1, sizeof(*kv));
    if (!kv) {
        return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
    }
    kv->owner = h;
    kv->past_len = 0;
    kv->last_pos = -1;
    kv->layers = calloc((size_t) h->num_layers, sizeof(*kv->layers));
    if (!kv->layers) {
        free(kv);
        return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
    }

    const size_t kv_tensors = (size_t) h->num_layers * 2;
    size_t kv_arena = 0;
    if (!checked_mul_size(ggml_tensor_overhead(), kv_tensors, &kv_arena)) {
        ggml_cuda_exec_kv_destroy(kv);
        return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
    }
    kv->kv_ctx = ggml_init((struct ggml_init_params){kv_arena, NULL, true});
    if (!kv->kv_ctx) {
        ggml_cuda_exec_kv_destroy(kv);
        return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
    }

    for (int32_t l = 0; l < h->num_layers; ++l) {
        kv->layers[l].k_cache = ggml_new_tensor_2d(kv->kv_ctx, GGML_TYPE_F32, h->hidden, h->max_seq);
        kv->layers[l].v_cache = ggml_new_tensor_2d(kv->kv_ctx, GGML_TYPE_F32, h->hidden, h->max_seq);
        if (!kv->layers[l].k_cache || !kv->layers[l].v_cache) {
            ggml_cuda_exec_kv_destroy(kv);
            return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
        }
    }

    kv->kv_buf = ggml_backend_alloc_ctx_tensors(kv->kv_ctx, h->backend);
    if (!kv->kv_buf) {
        ggml_cuda_exec_kv_destroy(kv);
        return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
    }
    ggml_backend_buffer_clear(kv->kv_buf, 0);
    ggml_backend_synchronize(h->backend);

    *out_kv = kv;
    return GGML_CUDA_EXEC_OK;
}

int32_t ggml_cuda_exec_kv_len(const void *kv_ptr) {
    const struct cuda_exec_kv_handle *kv = kv_ptr;
    if (!kv) {
        return -1;
    }
    return kv->past_len;
}

int32_t ggml_cuda_exec_last_graph_nodes(const void *exec_ptr) {
    const struct cuda_exec_handle *h = exec_ptr;
    if (!h) {
        return -1;
    }
    return h->last_graph_nodes;
}

int32_t ggml_cuda_exec_eval(void *exec_ptr,
                            void *kv_ptr,
                            const int32_t *token_ids,
                            const int32_t *positions,
                            int32_t count,
                            float *out_logits,
                            size_t out_logits_len) {
    if (!exec_ptr || !kv_ptr || !token_ids || !positions || !out_logits || count <= 0) {
        return GGML_CUDA_EXEC_ERR_INVALID_ARGUMENT;
    }
    struct cuda_exec_handle *h = exec_ptr;
    struct cuda_exec_kv_handle *kv = kv_ptr;

    if (kv->owner != h) {
        return GGML_CUDA_EXEC_ERR_FOREIGN_CACHE;
    }

    const int32_t past_len = kv->past_len;
    if (past_len < 0 || past_len >= h->max_seq || count > h->max_seq - past_len) {
        return GGML_CUDA_EXEC_ERR_SEQUENCE_TOO_LONG;
    }
    const int32_t total_len = past_len + count;

    size_t expected_logits_elems = 0;
    size_t logits_bytes = 0;
    if (!checked_mul_size((size_t) count, (size_t) h->vocab, &expected_logits_elems) ||
        !valid_f32_bytes_2d((size_t) count, (size_t) h->vocab, &logits_bytes) ||
        out_logits_len != expected_logits_elems) {
        return GGML_CUDA_EXEC_ERR_INVALID_ARGUMENT;
    }

    for (int32_t i = 0; i < count; ++i) {
        if (token_ids[i] < 0 || token_ids[i] >= h->vocab) {
            return GGML_CUDA_EXEC_ERR_INVALID_ARGUMENT;
        }
        if (positions[i] < 0 || positions[i] >= h->max_seq) {
            return GGML_CUDA_EXEC_ERR_INVALID_POSITIONS;
        }
        if (i == 0 && past_len > 0 &&
            (positions[0] <= kv->last_pos || positions[0] - kv->last_pos != 1)) {
            return GGML_CUDA_EXEC_ERR_INVALID_POSITIONS;
        }
        if (i > 0 &&
            (positions[i] <= positions[i - 1] || positions[i] - positions[i - 1] != 1)) {
            return GGML_CUDA_EXEC_ERR_INVALID_POSITIONS;
        }
    }

    // Build per-step compute graph metadata (weights and KV tensors live in persistent buffers).
    const size_t step_tensors = 16 + (size_t) h->num_layers * 40;
    const size_t graph_cap = 16 + (size_t) h->num_layers * 48;
    size_t tensors_bytes = 0;
    if (!checked_mul_size(ggml_tensor_overhead(), step_tensors, &tensors_bytes)) {
        return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
    }
    const size_t graph_bytes = ggml_graph_overhead_custom(graph_cap, false);
    if (tensors_bytes > SIZE_MAX - graph_bytes) {
        return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
    }

    struct ggml_context *ctx = ggml_init((struct ggml_init_params){
        tensors_bytes + graph_bytes, NULL, true
    });
    if (!ctx) {
        return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
    }

    struct ggml_cgraph *graph = ggml_new_graph_custom(ctx, graph_cap, false);
    if (!graph) {
        ggml_free(ctx);
        return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
    }

    struct ggml_tensor *t_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, count);
    struct ggml_tensor *t_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, count);
    struct ggml_tensor *t_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, total_len, count);
    if (!t_ids || !t_pos || !t_mask) {
        ggml_free(ctx);
        return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
    }
    ggml_set_input(t_ids);
    ggml_set_input(t_pos);
    ggml_set_input(t_mask);

    struct ggml_tensor *x = ggml_get_rows(ctx, h->token_embedding, t_ids);
    if (!x) {
        ggml_free(ctx);
        return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
    }

    const float attn_scale = 1.0f / sqrtf((float) h->head_dim);
    const size_t head_stride = (size_t) h->head_dim * sizeof(float);

    for (int32_t l = 0; l < h->num_layers; ++l) {
        const struct cuda_exec_layer_weight_tensors *lw = &h->layers[l];
        struct ggml_tensor *k_cache = kv->layers[l].k_cache;
        struct ggml_tensor *v_cache = kv->layers[l].v_cache;

        struct ggml_tensor *attn_norm_raw = ggml_rms_norm(ctx, x, h->epsilon);
        struct ggml_tensor *xn = ggml_mul(ctx, attn_norm_raw, lw->attn_norm_w);
        struct ggml_tensor *q_proj = mul_mat_f32(ctx, lw->q_w, xn);
        struct ggml_tensor *k_proj = mul_mat_f32(ctx, lw->k_w, xn);
        struct ggml_tensor *v_proj = mul_mat_f32(ctx, lw->v_w, xn);
        if (!attn_norm_raw || !xn || !q_proj || !k_proj || !v_proj) {
            ggml_free(ctx);
            return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
        }

        struct ggml_tensor *q_3d = ggml_reshape_3d(ctx, q_proj, h->head_dim, h->num_heads, count);
        struct ggml_tensor *k_3d = ggml_reshape_3d(ctx, k_proj, h->head_dim, h->num_heads, count);
        struct ggml_tensor *q_rope = ggml_rope_ext(
            ctx, q_3d, t_pos, NULL, h->head_dim,
            GGML_ROPE_TYPE_NORMAL, h->max_seq, h->rope_theta,
            1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        struct ggml_tensor *k_rope = ggml_rope_ext(
            ctx, k_3d, t_pos, NULL, h->head_dim,
            GGML_ROPE_TYPE_NORMAL, h->max_seq, h->rope_theta,
            1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        const size_t k_write_offs = (size_t) past_len * k_cache->nb[1];
        const size_t v_write_offs = (size_t) past_len * v_cache->nb[1];
        struct ggml_tensor *k_dst = ggml_view_2d(
            ctx, k_cache, h->hidden, count, k_cache->nb[1], k_write_offs);
        struct ggml_tensor *k_cpy = ggml_cpy(ctx, k_rope, k_dst);
        struct ggml_tensor *v_dst = ggml_view_2d(
            ctx, v_cache, h->hidden, count, v_cache->nb[1], v_write_offs);
        struct ggml_tensor *v_cpy = ggml_cpy(ctx, v_proj, v_dst);
        if (!q_3d || !k_3d || !q_rope || !k_rope ||
            !k_dst || !k_cpy || !v_dst || !v_cpy) {
            ggml_free(ctx);
            return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
        }

        ggml_build_forward_expand(graph, k_cpy);
        ggml_build_forward_expand(graph, v_cpy);

        struct ggml_tensor *k_view = ggml_view_3d(
            ctx, k_cache, h->head_dim, h->num_heads, total_len,
            head_stride, k_cache->nb[1], 0);
        struct ggml_tensor *v_view = ggml_view_3d(
            ctx, v_cache, h->head_dim, h->num_heads, total_len,
            head_stride, v_cache->nb[1], 0);
        struct ggml_tensor *q_attn = ggml_permute(ctx, q_rope, 0, 2, 1, 3);
        struct ggml_tensor *k_attn = ggml_permute(ctx, k_view, 0, 2, 1, 3);
        struct ggml_tensor *kq = mul_mat_f32(ctx, k_attn, q_attn);
        struct ggml_tensor *probs = kq ? ggml_soft_max_ext(ctx, kq, t_mask, attn_scale, 0.0f) : NULL;
        struct ggml_tensor *v_perm = ggml_permute(ctx, v_view, 1, 2, 0, 3);
        struct ggml_tensor *v_cont = v_perm ? ggml_cont(ctx, v_perm) : NULL;
        struct ggml_tensor *kqv = (v_cont && probs) ? mul_mat_f32(ctx, v_cont, probs) : NULL;
        struct ggml_tensor *kqv_perm = kqv ? ggml_permute(ctx, kqv, 0, 2, 1, 3) : NULL;
        struct ggml_tensor *kqv_cont = kqv_perm ? ggml_cont_2d(ctx, kqv_perm, h->hidden, count) : NULL;
        struct ggml_tensor *attn_out = kqv_cont ? mul_mat_f32(ctx, lw->o_w, kqv_cont) : NULL;
        struct ggml_tensor *x_res1 = attn_out ? ggml_add(ctx, x, attn_out) : NULL;

        struct ggml_tensor *ffn_norm_raw = x_res1 ? ggml_rms_norm(ctx, x_res1, h->epsilon) : NULL;
        struct ggml_tensor *fn = ffn_norm_raw ? ggml_mul(ctx, ffn_norm_raw, lw->ffn_norm_w) : NULL;
        struct ggml_tensor *gate = fn ? mul_mat_f32(ctx, lw->gate_w, fn) : NULL;
        struct ggml_tensor *up = fn ? mul_mat_f32(ctx, lw->up_w, fn) : NULL;
        struct ggml_tensor *gate_silu = gate ? ggml_silu(ctx, gate) : NULL;
        struct ggml_tensor *act = (gate_silu && up) ? ggml_mul(ctx, gate_silu, up) : NULL;
        struct ggml_tensor *ffn_out = act ? mul_mat_f32(ctx, lw->down_w, act) : NULL;
        struct ggml_tensor *x_out = ffn_out ? ggml_add(ctx, x_res1, ffn_out) : NULL;
        if (!x_out) {
            ggml_free(ctx);
            return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
        }
        x = x_out;
    }

    struct ggml_tensor *final_norm_raw = ggml_rms_norm(ctx, x, h->epsilon);
    struct ggml_tensor *final_norm = final_norm_raw ? ggml_mul(ctx, final_norm_raw, h->final_norm_w) : NULL;
    struct ggml_tensor *logits = final_norm ? mul_mat_f32(ctx, h->lm_head_w, final_norm) : NULL;
    if (!logits) {
        ggml_free(ctx);
        return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
    }
    ggml_set_output(logits);
    ggml_build_forward_expand(graph, logits);

    const int n_nodes = ggml_graph_n_nodes(graph);
    const int expected_nodes = CUDA_EXEC_FIXED_NODES + h->num_layers * CUDA_EXEC_KV_NODES_PER_LAYER;
    if (n_nodes != expected_nodes) {
        ggml_free(ctx);
        return GGML_CUDA_EXEC_ERR_COMPUTE_FAILED;
    }

    // Explicitly verify every single graph node is supported by the CUDA device (no CPU fallback).
    for (int i = 0; i < n_nodes; ++i) {
        const struct ggml_tensor *node = ggml_graph_node(graph, i);
        if (!ggml_backend_dev_supports_op(h->dev, node)) {
            ggml_free(ctx);
            return GGML_CUDA_EXEC_ERR_UNSUPPORTED_OP;
        }
    }

    if (!ggml_gallocr_alloc_graph(h->galloc, graph)) {
        ggml_free(ctx);
        return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
    }

    size_t mask_bytes = 0;
    if (!valid_f32_bytes_2d((size_t) total_len, (size_t) count, &mask_bytes)) {
        ggml_free(ctx);
        return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
    }
    float *mask_host = malloc(mask_bytes);
    float *logits_host = malloc(logits_bytes);
    if (!mask_host || !logits_host) {
        free(mask_host);
        free(logits_host);
        ggml_free(ctx);
        return GGML_CUDA_EXEC_ERR_ALLOCATION_FAILED;
    }

    for (int32_t t = 0; t < count; ++t) {
        const int32_t limit = past_len + t;
        for (int32_t s = 0; s < total_len; ++s) {
            mask_host[(size_t) t * (size_t) total_len + (size_t) s] =
                (s <= limit) ? 0.0f : -INFINITY;
        }
    }

    ggml_backend_tensor_set(t_ids, token_ids, 0, (size_t) count * sizeof(int32_t));
    ggml_backend_tensor_set(t_pos, positions, 0, (size_t) count * sizeof(int32_t));
    ggml_backend_tensor_set(t_mask, mask_host, 0, mask_bytes);
    free(mask_host);

    const enum ggml_status status = ggml_backend_graph_compute(h->backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        free(logits_host);
        ggml_free(ctx);
        return GGML_CUDA_EXEC_ERR_COMPUTE_FAILED;
    }
    ggml_backend_synchronize(h->backend);

    ggml_backend_tensor_get(logits, logits_host, 0, logits_bytes);
    ggml_free(ctx);

    if (!all_finite(logits_host, expected_logits_elems)) {
        free(logits_host);
        return GGML_CUDA_EXEC_ERR_NON_FINITE_OUTPUT;
    }

    memcpy(out_logits, logits_host, logits_bytes);
    free(logits_host);

    kv->past_len = total_len;
    kv->last_pos = positions[count - 1];
    h->last_graph_nodes = n_nodes;
    return GGML_CUDA_EXEC_OK;
}
