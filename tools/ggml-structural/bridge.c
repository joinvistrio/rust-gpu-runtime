// SPDX-License-Identifier: GPL-2.0-only
// Private structural ABI: no compute/backend entry point is provided.
#include "ggml.h"
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct structural_graph {
    struct ggml_context *ctx;
    struct ggml_cgraph *graph;
    struct ggml_tensor *table, *ids, *weight, *rows, *norm, *out;
    int32_t vocab, hidden, count;
    float epsilon;
};

static int valid_bytes(size_t a, size_t b) {
    return b && a <= (size_t) PTRDIFF_MAX / b / sizeof(float);
}

void *structural_create(int32_t vocab, int32_t hidden, int32_t count,
                        float epsilon, const int32_t *ids) {
    // Defense in depth before calling upstream constructors with asserts.
    if (vocab <= 0 || hidden <= 0 || count <= 0 || !ids ||
        !isfinite(epsilon) || epsilon <= 0 ||
        !valid_bytes((size_t)vocab, (size_t)hidden) ||
        !valid_bytes((size_t)count, (size_t)hidden)) return NULL;
    for (int32_t i = 0; i < count; ++i) {
        if (ids[i] < 0 || ids[i] >= vocab) return NULL;
    }
    struct structural_graph *g = calloc(1, sizeof(*g));
    if (!g) return NULL;
    // Fixed metadata arena: six tensors and a graph of at most 16 nodes.
    // no_alloc means no table/ID/weight/intermediate/output data is allocated.
    const size_t arena = ggml_tensor_overhead() * 6 + ggml_graph_overhead_custom(16, false);
    g->ctx = ggml_init((struct ggml_init_params){arena, NULL, true});
    if (!g->ctx) { free(g); return NULL; }
    g->vocab = vocab; g->hidden = hidden; g->count = count; g->epsilon = epsilon;
    g->table = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, hidden, vocab);
    g->ids = ggml_new_tensor_1d(g->ctx, GGML_TYPE_I32, count);
    g->weight = ggml_new_tensor_1d(g->ctx, GGML_TYPE_F32, hidden);
    g->rows = ggml_get_rows(g->ctx, g->table, g->ids);
    g->norm = ggml_rms_norm(g->ctx, g->rows, epsilon);
    g->out = ggml_mul(g->ctx, g->norm, g->weight);
    g->graph = ggml_new_graph_custom(g->ctx, 16, false);
    ggml_build_forward_expand(g->graph, g->out);
    return g;
}

static int tensor(const struct ggml_tensor *t, enum ggml_type type, int64_t x, int64_t y) {
    return t && t->type == type && t->ne[0] == x && t->ne[1] == y &&
        t->ne[2] == 1 && t->ne[3] == 1 && ggml_is_contiguous(t) && t->data == NULL;
}

int structural_inspect(void *ptr) {
    const struct structural_graph *g = ptr;
    if (!g) return 0;
    float epsilon;
    memcpy(&epsilon, g->norm->op_params, sizeof(epsilon));
    return tensor(g->table, GGML_TYPE_F32, g->hidden, g->vocab) &&
        tensor(g->ids, GGML_TYPE_I32, g->count, 1) &&
        tensor(g->weight, GGML_TYPE_F32, g->hidden, 1) &&
        tensor(g->rows, GGML_TYPE_F32, g->hidden, g->count) &&
        tensor(g->norm, GGML_TYPE_F32, g->hidden, g->count) &&
        tensor(g->out, GGML_TYPE_F32, g->hidden, g->count) &&
        g->rows->op == GGML_OP_GET_ROWS && g->norm->op == GGML_OP_RMS_NORM &&
        g->out->op == GGML_OP_MUL && epsilon == g->epsilon &&
        g->rows->src[0] == g->table && g->rows->src[1] == g->ids &&
        g->norm->src[0] == g->rows && g->out->src[0] == g->norm && g->out->src[1] == g->weight &&
        ggml_graph_n_nodes(g->graph) == 3 &&
        ggml_graph_node(g->graph, 0) == g->rows &&
        ggml_graph_node(g->graph, 1) == g->norm &&
        ggml_graph_node(g->graph, 2) == g->out;
}

void structural_destroy(void *ptr) {
    struct structural_graph *g = ptr;
    if (g) { ggml_free(g->ctx); free(g); }
}

#define DECODER_MAX_LAYERS 64
#define DECODER_TENSORS_PER_LAYER 38
#define DECODER_NODES_PER_LAYER 29
#define DECODER_FIXED_TENSORS 10
#define DECODER_FIXED_NODES 4

struct decoder_layer_tensors {
    struct ggml_tensor *attn_norm_w, *q_w, *k_w, *v_w, *o_w;
    struct ggml_tensor *ffn_norm_w, *gate_w, *up_w, *down_w;
    struct ggml_tensor *attn_norm_raw, *xn;
    struct ggml_tensor *q_proj, *k_proj, *v_proj;
    struct ggml_tensor *q_3d, *k_3d, *v_3d;
    struct ggml_tensor *q_rope, *k_rope;
    struct ggml_tensor *q_attn, *k_attn, *kq, *probs;
    struct ggml_tensor *v_perm, *v_cont, *kqv, *kqv_perm, *kqv_cont;
    struct ggml_tensor *attn_out, *x_res1;
    struct ggml_tensor *ffn_norm_raw, *fn;
    struct ggml_tensor *gate, *up, *gate_silu, *act, *ffn_out, *x_out;
};

struct decoder_structural_graph {
    struct ggml_context *ctx;
    struct ggml_cgraph *graph;
    struct ggml_tensor *token_embedding, *token_ids, *positions, *causal_mask;
    struct ggml_tensor *final_norm_w, *lm_head_w;
    struct ggml_tensor *emb, *final_norm_raw, *final_norm, *logits;
    struct decoder_layer_tensors *layers;
    int32_t vocab, hidden, intermediate, num_layers, num_heads, head_dim;
    int32_t max_seq, count;
    float epsilon, rope_theta;
};

static int valid_bytes3(size_t a, size_t b, size_t c) {
    if (!a || !b || !c) return 0;
    if (a > (size_t) PTRDIFF_MAX / sizeof(float) / b) return 0;
    return (a * b) <= (size_t) PTRDIFF_MAX / sizeof(float) / c;
}

static int32_t op_param_i32(const struct ggml_tensor *t, size_t index) {
    int32_t value = 0;
    memcpy(&value, (const char *) t->op_params + index * sizeof(int32_t), sizeof(value));
    return value;
}

static float op_param_f32(const struct ggml_tensor *t, size_t index) {
    float value = 0.0f;
    memcpy(&value, (const char *) t->op_params + index * sizeof(float), sizeof(value));
    return value;
}

static struct ggml_tensor *mul_mat_f32(struct ggml_context *ctx,
                                       struct ggml_tensor *a,
                                       struct ggml_tensor *b) {
    struct ggml_tensor *t = ggml_mul_mat(ctx, a, b);
    if (!t) return NULL;
    if (!ggml_prec_set_acc(t, GGML_PREC_F32) ||
        !ggml_prec_set_src(t, GGML_PREC_F32, 1)) {
        return NULL;
    }
    return t;
}

void decoder_structural_destroy(void *ptr) {
    struct decoder_structural_graph *g = ptr;
    if (g) {
        if (g->ctx) ggml_free(g->ctx);
        free(g->layers);
        free(g);
    }
}

void *decoder_structural_create(int32_t vocab, int32_t hidden, int32_t intermediate,
                                int32_t num_layers, int32_t num_heads,
                                int32_t max_seq, int32_t count,
                                float epsilon, float rope_theta,
                                const int32_t *ids, const int32_t *positions) {
    if (vocab <= 0 || hidden <= 0 || intermediate <= 0 ||
        num_layers <= 0 || num_layers > DECODER_MAX_LAYERS ||
        num_heads <= 0 || max_seq <= 0 || count <= 0 || count > max_seq ||
        !ids || !positions ||
        !isfinite(epsilon) || epsilon <= 0.0f ||
        !isfinite(rope_theta) || rope_theta <= 0.0f) {
        return NULL;
    }
    if (hidden % num_heads != 0) return NULL;
    const int32_t head_dim = hidden / num_heads;
    if (head_dim < 2 || head_dim % 2 != 0) return NULL;

    // Checked byte arithmetic for every tensor shape before upstream constructors.
    if (!valid_bytes((size_t) vocab, (size_t) hidden) ||
        !valid_bytes((size_t) hidden, (size_t) hidden) ||
        !valid_bytes((size_t) intermediate, (size_t) hidden) ||
        !valid_bytes((size_t) count, (size_t) hidden) ||
        !valid_bytes((size_t) count, (size_t) intermediate) ||
        !valid_bytes((size_t) count, (size_t) vocab) ||
        !valid_bytes3((size_t) count, (size_t) count, (size_t) num_heads) ||
        !valid_bytes3((size_t) head_dim, (size_t) num_heads, (size_t) count)) {
        return NULL;
    }

    for (int32_t i = 0; i < count; ++i) {
        if (ids[i] < 0 || ids[i] >= vocab) return NULL;
        if (positions[i] < 0 || positions[i] >= max_seq) return NULL;
        if (i > 0 && positions[i] != positions[i - 1] + 1) return NULL;
    }

    const size_t total_tensors =
        (size_t) DECODER_FIXED_TENSORS + (size_t) num_layers * DECODER_TENSORS_PER_LAYER;
    const size_t tensor_oh = ggml_tensor_overhead();
    if (tensor_oh > 0 && total_tensors > SIZE_MAX / tensor_oh) return NULL;
    const size_t tensors_bytes = tensor_oh * total_tensors;
    const size_t graph_bytes = ggml_graph_overhead_custom(total_tensors, false);
    if (tensors_bytes > SIZE_MAX - graph_bytes) return NULL;
    const size_t arena = tensors_bytes + graph_bytes;

    struct decoder_structural_graph *g = calloc(1, sizeof(*g));
    if (!g) return NULL;
    g->layers = calloc((size_t) num_layers, sizeof(*g->layers));
    if (!g->layers) { free(g); return NULL; }

    g->ctx = ggml_init((struct ggml_init_params){arena, NULL, true});
    if (!g->ctx) { decoder_structural_destroy(g); return NULL; }

    g->vocab = vocab;
    g->hidden = hidden;
    g->intermediate = intermediate;
    g->num_layers = num_layers;
    g->num_heads = num_heads;
    g->head_dim = head_dim;
    g->max_seq = max_seq;
    g->count = count;
    g->epsilon = epsilon;
    g->rope_theta = rope_theta;

    g->token_embedding = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, hidden, vocab);
    g->token_ids = ggml_new_tensor_1d(g->ctx, GGML_TYPE_I32, count);
    g->positions = ggml_new_tensor_1d(g->ctx, GGML_TYPE_I32, count);
    g->causal_mask = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, count, count);
    g->final_norm_w = ggml_new_tensor_1d(g->ctx, GGML_TYPE_F32, hidden);
    g->lm_head_w = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, hidden, vocab);
    if (!g->token_embedding || !g->token_ids || !g->positions ||
        !g->causal_mask || !g->final_norm_w || !g->lm_head_w) {
        decoder_structural_destroy(g);
        return NULL;
    }

    g->emb = ggml_get_rows(g->ctx, g->token_embedding, g->token_ids);
    if (!g->emb) { decoder_structural_destroy(g); return NULL; }

    const float attn_scale = 1.0f / sqrtf((float) head_dim);
    struct ggml_tensor *x = g->emb;

    for (int32_t l = 0; l < num_layers; ++l) {
        struct decoder_layer_tensors *ly = &g->layers[l];
        ly->attn_norm_w = ggml_new_tensor_1d(g->ctx, GGML_TYPE_F32, hidden);
        ly->q_w = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, hidden, hidden);
        ly->k_w = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, hidden, hidden);
        ly->v_w = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, hidden, hidden);
        ly->o_w = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, hidden, hidden);
        ly->ffn_norm_w = ggml_new_tensor_1d(g->ctx, GGML_TYPE_F32, hidden);
        ly->gate_w = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, hidden, intermediate);
        ly->up_w = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, hidden, intermediate);
        ly->down_w = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, intermediate, hidden);

        ly->attn_norm_raw = ggml_rms_norm(g->ctx, x, epsilon);
        ly->xn = ggml_mul(g->ctx, ly->attn_norm_raw, ly->attn_norm_w);
        ly->q_proj = mul_mat_f32(g->ctx, ly->q_w, ly->xn);
        ly->k_proj = mul_mat_f32(g->ctx, ly->k_w, ly->xn);
        ly->v_proj = mul_mat_f32(g->ctx, ly->v_w, ly->xn);
        if (!ly->q_proj || !ly->k_proj || !ly->v_proj) {
            decoder_structural_destroy(g);
            return NULL;
        }
        ly->q_3d = ggml_reshape_3d(g->ctx, ly->q_proj, head_dim, num_heads, count);
        ly->k_3d = ggml_reshape_3d(g->ctx, ly->k_proj, head_dim, num_heads, count);
        ly->v_3d = ggml_reshape_3d(g->ctx, ly->v_proj, head_dim, num_heads, count);
        ly->q_rope = ggml_rope_ext(
            g->ctx, ly->q_3d, g->positions, NULL, head_dim,
            GGML_ROPE_TYPE_NORMAL, max_seq, rope_theta,
            1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ly->k_rope = ggml_rope_ext(
            g->ctx, ly->k_3d, g->positions, NULL, head_dim,
            GGML_ROPE_TYPE_NORMAL, max_seq, rope_theta,
            1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ly->q_attn = ggml_permute(g->ctx, ly->q_rope, 0, 2, 1, 3);
        ly->k_attn = ggml_permute(g->ctx, ly->k_rope, 0, 2, 1, 3);
        ly->kq = mul_mat_f32(g->ctx, ly->k_attn, ly->q_attn);
        if (!ly->kq) { decoder_structural_destroy(g); return NULL; }
        ly->probs = ggml_soft_max_ext(g->ctx, ly->kq, g->causal_mask, attn_scale, 0.0f);
        ly->v_perm = ggml_permute(g->ctx, ly->v_3d, 1, 2, 0, 3);
        ly->v_cont = ggml_cont(g->ctx, ly->v_perm);
        ly->kqv = mul_mat_f32(g->ctx, ly->v_cont, ly->probs);
        if (!ly->kqv) { decoder_structural_destroy(g); return NULL; }
        ly->kqv_perm = ggml_permute(g->ctx, ly->kqv, 0, 2, 1, 3);
        ly->kqv_cont = ggml_cont_2d(g->ctx, ly->kqv_perm, hidden, count);
        ly->attn_out = mul_mat_f32(g->ctx, ly->o_w, ly->kqv_cont);
        if (!ly->attn_out) { decoder_structural_destroy(g); return NULL; }
        ly->x_res1 = ggml_add(g->ctx, x, ly->attn_out);

        ly->ffn_norm_raw = ggml_rms_norm(g->ctx, ly->x_res1, epsilon);
        ly->fn = ggml_mul(g->ctx, ly->ffn_norm_raw, ly->ffn_norm_w);
        ly->gate = mul_mat_f32(g->ctx, ly->gate_w, ly->fn);
        ly->up = mul_mat_f32(g->ctx, ly->up_w, ly->fn);
        if (!ly->gate || !ly->up) { decoder_structural_destroy(g); return NULL; }
        ly->gate_silu = ggml_silu(g->ctx, ly->gate);
        ly->act = ggml_mul(g->ctx, ly->gate_silu, ly->up);
        ly->ffn_out = mul_mat_f32(g->ctx, ly->down_w, ly->act);
        if (!ly->ffn_out) { decoder_structural_destroy(g); return NULL; }
        ly->x_out = ggml_add(g->ctx, ly->x_res1, ly->ffn_out);
        x = ly->x_out;
    }

    g->final_norm_raw = ggml_rms_norm(g->ctx, x, epsilon);
    g->final_norm = ggml_mul(g->ctx, g->final_norm_raw, g->final_norm_w);
    g->logits = mul_mat_f32(g->ctx, g->lm_head_w, g->final_norm);
    if (!g->logits) { decoder_structural_destroy(g); return NULL; }

    g->graph = ggml_new_graph_custom(g->ctx, total_tensors, false);
    if (!g->graph) { decoder_structural_destroy(g); return NULL; }
    ggml_build_forward_expand(g->graph, g->logits);
    return g;
}

static int tensor_4d(const struct ggml_tensor *t, enum ggml_type type,
                     int64_t n0, int64_t n1, int64_t n2, int64_t n3,
                     int require_contiguous) {
    return t && t->type == type &&
        t->ne[0] == n0 && t->ne[1] == n1 && t->ne[2] == n2 && t->ne[3] == n3 &&
        t->data == NULL && (!require_contiguous || ggml_is_contiguous(t));
}

static int check_mul_mat_f32(const struct ggml_tensor *t,
                             const struct ggml_tensor *a,
                             const struct ggml_tensor *b,
                             int64_t n0, int64_t n1, int64_t n2) {
    return tensor_4d(t, GGML_TYPE_F32, n0, n1, n2, 1, 1) &&
        t->op == GGML_OP_MUL_MAT && t->src[0] == a && t->src[1] == b &&
        ggml_prec_get_acc(t) == GGML_PREC_F32 &&
        ggml_prec_get_src(t, 1) == GGML_PREC_F32;
}

static int check_rms_norm(const struct ggml_tensor *t,
                          const struct ggml_tensor *src,
                          int64_t n0, int64_t n1, float expected_eps) {
    return tensor_4d(t, GGML_TYPE_F32, n0, n1, 1, 1, 1) &&
        t->op == GGML_OP_RMS_NORM && t->src[0] == src &&
        op_param_f32(t, 0) == expected_eps;
}

static int check_rope_normal(const struct ggml_tensor *t,
                             const struct ggml_tensor *src,
                             const struct ggml_tensor *pos,
                             int32_t head_dim, int32_t num_heads,
                             int32_t count, int32_t max_seq, float rope_theta) {
    return tensor_4d(t, GGML_TYPE_F32, head_dim, num_heads, count, 1, 1) &&
        t->op == GGML_OP_ROPE &&
        t->src[0] == src && t->src[1] == pos && t->src[2] == NULL &&
        op_param_i32(t, 1) == head_dim &&
        op_param_i32(t, 2) == GGML_ROPE_TYPE_NORMAL &&
        op_param_i32(t, 4) == max_seq &&
        op_param_f32(t, 5) == rope_theta &&
        op_param_f32(t, 6) == 1.0f &&
        op_param_f32(t, 7) == 0.0f &&
        op_param_f32(t, 8) == 1.0f &&
        op_param_f32(t, 9) == 0.0f &&
        op_param_f32(t, 10) == 0.0f;
}

int32_t decoder_structural_node_count(void *ptr) {
    const struct decoder_structural_graph *g = ptr;
    if (!g || !g->graph) return -1;
    return (int32_t) ggml_graph_n_nodes(g->graph);
}

int decoder_structural_inspect(void *ptr) {
    const struct decoder_structural_graph *g = ptr;
    if (!g || !g->graph || !g->layers) return 0;

    if (!tensor_4d(g->token_embedding, GGML_TYPE_F32, g->hidden, g->vocab, 1, 1, 1) ||
        !tensor_4d(g->token_ids, GGML_TYPE_I32, g->count, 1, 1, 1, 1) ||
        !tensor_4d(g->positions, GGML_TYPE_I32, g->count, 1, 1, 1, 1) ||
        !tensor_4d(g->causal_mask, GGML_TYPE_F32, g->count, g->count, 1, 1, 1) ||
        !tensor_4d(g->final_norm_w, GGML_TYPE_F32, g->hidden, 1, 1, 1, 1) ||
        !tensor_4d(g->lm_head_w, GGML_TYPE_F32, g->hidden, g->vocab, 1, 1, 1)) {
        return 0;
    }

    if (!tensor_4d(g->emb, GGML_TYPE_F32, g->hidden, g->count, 1, 1, 1) ||
        g->emb->op != GGML_OP_GET_ROWS ||
        g->emb->src[0] != g->token_embedding || g->emb->src[1] != g->token_ids) {
        return 0;
    }

    const float expected_scale = 1.0f / sqrtf((float) g->head_dim);
    const struct ggml_tensor *x = g->emb;

    for (int32_t l = 0; l < g->num_layers; ++l) {
        const struct decoder_layer_tensors *ly = &g->layers[l];
        if (!tensor_4d(ly->attn_norm_w, GGML_TYPE_F32, g->hidden, 1, 1, 1, 1) ||
            !tensor_4d(ly->q_w, GGML_TYPE_F32, g->hidden, g->hidden, 1, 1, 1) ||
            !tensor_4d(ly->k_w, GGML_TYPE_F32, g->hidden, g->hidden, 1, 1, 1) ||
            !tensor_4d(ly->v_w, GGML_TYPE_F32, g->hidden, g->hidden, 1, 1, 1) ||
            !tensor_4d(ly->o_w, GGML_TYPE_F32, g->hidden, g->hidden, 1, 1, 1) ||
            !tensor_4d(ly->ffn_norm_w, GGML_TYPE_F32, g->hidden, 1, 1, 1, 1) ||
            !tensor_4d(ly->gate_w, GGML_TYPE_F32, g->hidden, g->intermediate, 1, 1, 1) ||
            !tensor_4d(ly->up_w, GGML_TYPE_F32, g->hidden, g->intermediate, 1, 1, 1) ||
            !tensor_4d(ly->down_w, GGML_TYPE_F32, g->intermediate, g->hidden, 1, 1, 1)) {
            return 0;
        }

        if (!check_rms_norm(ly->attn_norm_raw, x, g->hidden, g->count, g->epsilon) ||
            !tensor_4d(ly->xn, GGML_TYPE_F32, g->hidden, g->count, 1, 1, 1) ||
            ly->xn->op != GGML_OP_MUL ||
            ly->xn->src[0] != ly->attn_norm_raw || ly->xn->src[1] != ly->attn_norm_w) {
            return 0;
        }

        if (!check_mul_mat_f32(ly->q_proj, ly->q_w, ly->xn, g->hidden, g->count, 1) ||
            !check_mul_mat_f32(ly->k_proj, ly->k_w, ly->xn, g->hidden, g->count, 1) ||
            !check_mul_mat_f32(ly->v_proj, ly->v_w, ly->xn, g->hidden, g->count, 1)) {
            return 0;
        }

        if (!tensor_4d(ly->q_3d, GGML_TYPE_F32, g->head_dim, g->num_heads, g->count, 1, 1) ||
            ly->q_3d->op != GGML_OP_RESHAPE || ly->q_3d->src[0] != ly->q_proj ||
            !tensor_4d(ly->k_3d, GGML_TYPE_F32, g->head_dim, g->num_heads, g->count, 1, 1) ||
            ly->k_3d->op != GGML_OP_RESHAPE || ly->k_3d->src[0] != ly->k_proj ||
            !tensor_4d(ly->v_3d, GGML_TYPE_F32, g->head_dim, g->num_heads, g->count, 1, 1) ||
            ly->v_3d->op != GGML_OP_RESHAPE || ly->v_3d->src[0] != ly->v_proj) {
            return 0;
        }

        if (!check_rope_normal(ly->q_rope, ly->q_3d, g->positions,
                               g->head_dim, g->num_heads, g->count, g->max_seq, g->rope_theta) ||
            !check_rope_normal(ly->k_rope, ly->k_3d, g->positions,
                               g->head_dim, g->num_heads, g->count, g->max_seq, g->rope_theta)) {
            return 0;
        }

        if (!tensor_4d(ly->q_attn, GGML_TYPE_F32, g->head_dim, g->count, g->num_heads, 1, 0) ||
            ly->q_attn->op != GGML_OP_PERMUTE || ly->q_attn->src[0] != ly->q_rope ||
            !tensor_4d(ly->k_attn, GGML_TYPE_F32, g->head_dim, g->count, g->num_heads, 1, 0) ||
            ly->k_attn->op != GGML_OP_PERMUTE || ly->k_attn->src[0] != ly->k_rope ||
            !check_mul_mat_f32(ly->kq, ly->k_attn, ly->q_attn, g->count, g->count, g->num_heads)) {
            return 0;
        }

        if (!tensor_4d(ly->probs, GGML_TYPE_F32, g->count, g->count, g->num_heads, 1, 1) ||
            ly->probs->op != GGML_OP_SOFT_MAX ||
            ly->probs->src[0] != ly->kq || ly->probs->src[1] != g->causal_mask ||
            op_param_f32(ly->probs, 0) != expected_scale ||
            op_param_f32(ly->probs, 1) != 0.0f) {
            return 0;
        }

        if (!tensor_4d(ly->v_perm, GGML_TYPE_F32, g->count, g->head_dim, g->num_heads, 1, 0) ||
            ly->v_perm->op != GGML_OP_PERMUTE || ly->v_perm->src[0] != ly->v_3d ||
            !tensor_4d(ly->v_cont, GGML_TYPE_F32, g->count, g->head_dim, g->num_heads, 1, 1) ||
            ly->v_cont->op != GGML_OP_CONT || ly->v_cont->src[0] != ly->v_perm ||
            !check_mul_mat_f32(ly->kqv, ly->v_cont, ly->probs, g->head_dim, g->count, g->num_heads) ||
            !tensor_4d(ly->kqv_perm, GGML_TYPE_F32, g->head_dim, g->num_heads, g->count, 1, 0) ||
            ly->kqv_perm->op != GGML_OP_PERMUTE || ly->kqv_perm->src[0] != ly->kqv ||
            !tensor_4d(ly->kqv_cont, GGML_TYPE_F32, g->hidden, g->count, 1, 1, 1) ||
            ly->kqv_cont->op != GGML_OP_CONT || ly->kqv_cont->src[0] != ly->kqv_perm ||
            !check_mul_mat_f32(ly->attn_out, ly->o_w, ly->kqv_cont, g->hidden, g->count, 1) ||
            !tensor_4d(ly->x_res1, GGML_TYPE_F32, g->hidden, g->count, 1, 1, 1) ||
            ly->x_res1->op != GGML_OP_ADD ||
            ly->x_res1->src[0] != x || ly->x_res1->src[1] != ly->attn_out) {
            return 0;
        }

        if (!check_rms_norm(ly->ffn_norm_raw, ly->x_res1, g->hidden, g->count, g->epsilon) ||
            !tensor_4d(ly->fn, GGML_TYPE_F32, g->hidden, g->count, 1, 1, 1) ||
            ly->fn->op != GGML_OP_MUL ||
            ly->fn->src[0] != ly->ffn_norm_raw || ly->fn->src[1] != ly->ffn_norm_w ||
            !check_mul_mat_f32(ly->gate, ly->gate_w, ly->fn, g->intermediate, g->count, 1) ||
            !check_mul_mat_f32(ly->up, ly->up_w, ly->fn, g->intermediate, g->count, 1) ||
            !tensor_4d(ly->gate_silu, GGML_TYPE_F32, g->intermediate, g->count, 1, 1, 1) ||
            ly->gate_silu->op != GGML_OP_UNARY ||
            ggml_get_unary_op(ly->gate_silu) != GGML_UNARY_OP_SILU ||
            ly->gate_silu->src[0] != ly->gate ||
            !tensor_4d(ly->act, GGML_TYPE_F32, g->intermediate, g->count, 1, 1, 1) ||
            ly->act->op != GGML_OP_MUL ||
            ly->act->src[0] != ly->gate_silu || ly->act->src[1] != ly->up ||
            !check_mul_mat_f32(ly->ffn_out, ly->down_w, ly->act, g->hidden, g->count, 1) ||
            !tensor_4d(ly->x_out, GGML_TYPE_F32, g->hidden, g->count, 1, 1, 1) ||
            ly->x_out->op != GGML_OP_ADD ||
            ly->x_out->src[0] != ly->x_res1 || ly->x_out->src[1] != ly->ffn_out) {
            return 0;
        }

        x = ly->x_out;
    }

    if (!check_rms_norm(g->final_norm_raw, x, g->hidden, g->count, g->epsilon) ||
        !tensor_4d(g->final_norm, GGML_TYPE_F32, g->hidden, g->count, 1, 1, 1) ||
        g->final_norm->op != GGML_OP_MUL ||
        g->final_norm->src[0] != g->final_norm_raw || g->final_norm->src[1] != g->final_norm_w ||
        !check_mul_mat_f32(g->logits, g->lm_head_w, g->final_norm, g->vocab, g->count, 1)) {
        return 0;
    }

    const int expected_nodes = DECODER_FIXED_NODES + g->num_layers * DECODER_NODES_PER_LAYER;
    return ggml_graph_n_nodes(g->graph) == expected_nodes &&
        ggml_graph_node(g->graph, 0) == g->emb &&
        ggml_graph_node(g->graph, expected_nodes - 1) == g->logits;
}

#define DECODER_KV_TENSORS_PER_LAYER 45
#define DECODER_KV_NODES_PER_LAYER 34

struct decoder_kv_layer_tensors {
    struct ggml_tensor *attn_norm_w, *q_w, *k_w, *v_w, *o_w;
    struct ggml_tensor *ffn_norm_w, *gate_w, *up_w, *down_w;
    struct ggml_tensor *k_cache, *v_cache;
    struct ggml_tensor *attn_norm_raw, *xn;
    struct ggml_tensor *q_proj, *k_proj, *v_proj;
    struct ggml_tensor *q_3d, *k_3d;
    struct ggml_tensor *q_rope, *k_rope;
    struct ggml_tensor *k_dst, *k_cpy, *v_dst, *v_cpy;
    struct ggml_tensor *k_view, *v_view;
    struct ggml_tensor *q_attn, *k_attn, *kq, *probs;
    struct ggml_tensor *v_perm, *v_cont, *kqv, *kqv_perm, *kqv_cont;
    struct ggml_tensor *attn_out, *x_res1;
    struct ggml_tensor *ffn_norm_raw, *fn;
    struct ggml_tensor *gate, *up, *gate_silu, *act, *ffn_out, *x_out;
};

struct decoder_kv_structural_graph {
    struct ggml_context *ctx;
    struct ggml_cgraph *graph;
    struct ggml_tensor *token_embedding, *token_ids, *positions, *causal_mask;
    struct ggml_tensor *final_norm_w, *lm_head_w;
    struct ggml_tensor *emb, *final_norm_raw, *final_norm, *logits;
    struct decoder_kv_layer_tensors *layers;
    int32_t vocab, hidden, intermediate, num_layers, num_heads, head_dim;
    int32_t max_seq, past_len, count, total_len;
    float epsilon, rope_theta;
};

static int graph_node_index(struct ggml_cgraph *graph,
                            const struct ggml_tensor *target) {
    const int n = ggml_graph_n_nodes(graph);
    for (int i = 0; i < n; ++i) {
        if (ggml_graph_node(graph, i) == target) return i;
    }
    return -1;
}

void decoder_kv_structural_destroy(void *ptr) {
    struct decoder_kv_structural_graph *g = ptr;
    if (g) {
        if (g->ctx) ggml_free(g->ctx);
        free(g->layers);
        free(g);
    }
}

void *decoder_kv_structural_create(int32_t vocab, int32_t hidden, int32_t intermediate,
                                   int32_t num_layers, int32_t num_heads,
                                   int32_t max_seq, int32_t past_len, int32_t count,
                                   float epsilon, float rope_theta,
                                   const int32_t *ids, const int32_t *positions) {
    if (vocab <= 0 || hidden <= 0 || intermediate <= 0 ||
        num_layers <= 0 || num_layers > DECODER_MAX_LAYERS ||
        num_heads <= 0 || max_seq <= 0 || past_len < 0 || count <= 0 ||
        past_len >= max_seq || count > max_seq - past_len ||
        !ids || !positions ||
        !isfinite(epsilon) || epsilon <= 0.0f ||
        !isfinite(rope_theta) || rope_theta <= 0.0f) {
        return NULL;
    }
    if (hidden % num_heads != 0) return NULL;
    const int32_t head_dim = hidden / num_heads;
    if (head_dim < 2 || head_dim % 2 != 0) return NULL;
    const int32_t total_len = past_len + count;

    // Checked byte arithmetic for every weight, KV cache, input and activation tensor.
    if (!valid_bytes((size_t) vocab, (size_t) hidden) ||
        !valid_bytes((size_t) hidden, (size_t) hidden) ||
        !valid_bytes((size_t) hidden, (size_t) max_seq) ||
        !valid_bytes((size_t) intermediate, (size_t) hidden) ||
        !valid_bytes((size_t) count, (size_t) hidden) ||
        !valid_bytes((size_t) total_len, (size_t) hidden) ||
        !valid_bytes((size_t) count, (size_t) intermediate) ||
        !valid_bytes((size_t) count, (size_t) vocab) ||
        !valid_bytes((size_t) total_len, (size_t) count) ||
        !valid_bytes3((size_t) total_len, (size_t) count, (size_t) num_heads) ||
        !valid_bytes3((size_t) head_dim, (size_t) num_heads, (size_t) count) ||
        !valid_bytes3((size_t) head_dim, (size_t) num_heads, (size_t) total_len)) {
        return NULL;
    }

    for (int32_t i = 0; i < count; ++i) {
        if (ids[i] < 0 || ids[i] >= vocab) return NULL;
        if (positions[i] < past_len || positions[i] >= max_seq) return NULL;
        if (i > 0 && positions[i] != positions[i - 1] + 1) return NULL;
    }

    const size_t total_tensors =
        (size_t) DECODER_FIXED_TENSORS + (size_t) num_layers * DECODER_KV_TENSORS_PER_LAYER;
    const size_t tensor_oh = ggml_tensor_overhead();
    if (tensor_oh > 0 && total_tensors > SIZE_MAX / tensor_oh) return NULL;
    const size_t tensors_bytes = tensor_oh * total_tensors;
    const size_t graph_bytes = ggml_graph_overhead_custom(total_tensors, false);
    if (tensors_bytes > SIZE_MAX - graph_bytes) return NULL;
    const size_t arena = tensors_bytes + graph_bytes;

    struct decoder_kv_structural_graph *g = calloc(1, sizeof(*g));
    if (!g) return NULL;
    g->layers = calloc((size_t) num_layers, sizeof(*g->layers));
    if (!g->layers) { free(g); return NULL; }

    g->ctx = ggml_init((struct ggml_init_params){arena, NULL, true});
    if (!g->ctx) { decoder_kv_structural_destroy(g); return NULL; }

    g->vocab = vocab;
    g->hidden = hidden;
    g->intermediate = intermediate;
    g->num_layers = num_layers;
    g->num_heads = num_heads;
    g->head_dim = head_dim;
    g->max_seq = max_seq;
    g->past_len = past_len;
    g->count = count;
    g->total_len = total_len;
    g->epsilon = epsilon;
    g->rope_theta = rope_theta;

    g->graph = ggml_new_graph_custom(g->ctx, total_tensors, false);
    if (!g->graph) { decoder_kv_structural_destroy(g); return NULL; }

    g->token_embedding = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, hidden, vocab);
    g->token_ids = ggml_new_tensor_1d(g->ctx, GGML_TYPE_I32, count);
    g->positions = ggml_new_tensor_1d(g->ctx, GGML_TYPE_I32, count);
    g->causal_mask = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, total_len, count);
    g->final_norm_w = ggml_new_tensor_1d(g->ctx, GGML_TYPE_F32, hidden);
    g->lm_head_w = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, hidden, vocab);
    if (!g->token_embedding || !g->token_ids || !g->positions ||
        !g->causal_mask || !g->final_norm_w || !g->lm_head_w) {
        decoder_kv_structural_destroy(g);
        return NULL;
    }

    g->emb = ggml_get_rows(g->ctx, g->token_embedding, g->token_ids);
    if (!g->emb) { decoder_kv_structural_destroy(g); return NULL; }

    const float attn_scale = 1.0f / sqrtf((float) head_dim);
    const size_t head_stride = (size_t) head_dim * sizeof(float);
    struct ggml_tensor *x = g->emb;

    for (int32_t l = 0; l < num_layers; ++l) {
        struct decoder_kv_layer_tensors *ly = &g->layers[l];
        ly->attn_norm_w = ggml_new_tensor_1d(g->ctx, GGML_TYPE_F32, hidden);
        ly->q_w = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, hidden, hidden);
        ly->k_w = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, hidden, hidden);
        ly->v_w = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, hidden, hidden);
        ly->o_w = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, hidden, hidden);
        ly->ffn_norm_w = ggml_new_tensor_1d(g->ctx, GGML_TYPE_F32, hidden);
        ly->gate_w = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, hidden, intermediate);
        ly->up_w = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, hidden, intermediate);
        ly->down_w = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, intermediate, hidden);
        ly->k_cache = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, hidden, max_seq);
        ly->v_cache = ggml_new_tensor_2d(g->ctx, GGML_TYPE_F32, hidden, max_seq);
        if (!ly->attn_norm_w || !ly->q_w || !ly->k_w || !ly->v_w || !ly->o_w ||
            !ly->ffn_norm_w || !ly->gate_w || !ly->up_w || !ly->down_w ||
            !ly->k_cache || !ly->v_cache) {
            decoder_kv_structural_destroy(g);
            return NULL;
        }

        ly->attn_norm_raw = ggml_rms_norm(g->ctx, x, epsilon);
        ly->xn = ggml_mul(g->ctx, ly->attn_norm_raw, ly->attn_norm_w);
        ly->q_proj = mul_mat_f32(g->ctx, ly->q_w, ly->xn);
        ly->k_proj = mul_mat_f32(g->ctx, ly->k_w, ly->xn);
        ly->v_proj = mul_mat_f32(g->ctx, ly->v_w, ly->xn);
        if (!ly->q_proj || !ly->k_proj || !ly->v_proj) {
            decoder_kv_structural_destroy(g);
            return NULL;
        }

        ly->q_3d = ggml_reshape_3d(g->ctx, ly->q_proj, head_dim, num_heads, count);
        ly->k_3d = ggml_reshape_3d(g->ctx, ly->k_proj, head_dim, num_heads, count);
        ly->q_rope = ggml_rope_ext(
            g->ctx, ly->q_3d, g->positions, NULL, head_dim,
            GGML_ROPE_TYPE_NORMAL, max_seq, rope_theta,
            1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ly->k_rope = ggml_rope_ext(
            g->ctx, ly->k_3d, g->positions, NULL, head_dim,
            GGML_ROPE_TYPE_NORMAL, max_seq, rope_theta,
            1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        const size_t k_write_offs = (size_t) past_len * ly->k_cache->nb[1];
        const size_t v_write_offs = (size_t) past_len * ly->v_cache->nb[1];
        ly->k_dst = ggml_view_2d(
            g->ctx, ly->k_cache, hidden, count, ly->k_cache->nb[1], k_write_offs);
        ly->k_cpy = ggml_cpy(g->ctx, ly->k_rope, ly->k_dst);
        ly->v_dst = ggml_view_2d(
            g->ctx, ly->v_cache, hidden, count, ly->v_cache->nb[1], v_write_offs);
        ly->v_cpy = ggml_cpy(g->ctx, ly->v_proj, ly->v_dst);
        if (!ly->k_dst || !ly->k_cpy || !ly->v_dst || !ly->v_cpy) {
            decoder_kv_structural_destroy(g);
            return NULL;
        }
        // Expand KV cache writes before attention reads in this layer.
        ggml_build_forward_expand(g->graph, ly->k_cpy);
        ggml_build_forward_expand(g->graph, ly->v_cpy);

        ly->k_view = ggml_view_3d(
            g->ctx, ly->k_cache, head_dim, num_heads, total_len,
            head_stride, ly->k_cache->nb[1], 0);
        ly->v_view = ggml_view_3d(
            g->ctx, ly->v_cache, head_dim, num_heads, total_len,
            head_stride, ly->v_cache->nb[1], 0);
        ly->q_attn = ggml_permute(g->ctx, ly->q_rope, 0, 2, 1, 3);
        ly->k_attn = ggml_permute(g->ctx, ly->k_view, 0, 2, 1, 3);
        ly->kq = mul_mat_f32(g->ctx, ly->k_attn, ly->q_attn);
        if (!ly->kq) { decoder_kv_structural_destroy(g); return NULL; }
        ly->probs = ggml_soft_max_ext(g->ctx, ly->kq, g->causal_mask, attn_scale, 0.0f);
        ly->v_perm = ggml_permute(g->ctx, ly->v_view, 1, 2, 0, 3);
        ly->v_cont = ggml_cont(g->ctx, ly->v_perm);
        ly->kqv = mul_mat_f32(g->ctx, ly->v_cont, ly->probs);
        if (!ly->kqv) { decoder_kv_structural_destroy(g); return NULL; }
        ly->kqv_perm = ggml_permute(g->ctx, ly->kqv, 0, 2, 1, 3);
        ly->kqv_cont = ggml_cont_2d(g->ctx, ly->kqv_perm, hidden, count);
        ly->attn_out = mul_mat_f32(g->ctx, ly->o_w, ly->kqv_cont);
        if (!ly->attn_out) { decoder_kv_structural_destroy(g); return NULL; }
        ly->x_res1 = ggml_add(g->ctx, x, ly->attn_out);

        ly->ffn_norm_raw = ggml_rms_norm(g->ctx, ly->x_res1, epsilon);
        ly->fn = ggml_mul(g->ctx, ly->ffn_norm_raw, ly->ffn_norm_w);
        ly->gate = mul_mat_f32(g->ctx, ly->gate_w, ly->fn);
        ly->up = mul_mat_f32(g->ctx, ly->up_w, ly->fn);
        if (!ly->gate || !ly->up) { decoder_kv_structural_destroy(g); return NULL; }
        ly->gate_silu = ggml_silu(g->ctx, ly->gate);
        ly->act = ggml_mul(g->ctx, ly->gate_silu, ly->up);
        ly->ffn_out = mul_mat_f32(g->ctx, ly->down_w, ly->act);
        if (!ly->ffn_out) { decoder_kv_structural_destroy(g); return NULL; }
        ly->x_out = ggml_add(g->ctx, ly->x_res1, ly->ffn_out);
        x = ly->x_out;
    }

    g->final_norm_raw = ggml_rms_norm(g->ctx, x, epsilon);
    g->final_norm = ggml_mul(g->ctx, g->final_norm_raw, g->final_norm_w);
    g->logits = mul_mat_f32(g->ctx, g->lm_head_w, g->final_norm);
    if (!g->logits) { decoder_kv_structural_destroy(g); return NULL; }

    ggml_build_forward_expand(g->graph, g->logits);
    return g;
}

int32_t decoder_kv_structural_node_count(void *ptr) {
    const struct decoder_kv_structural_graph *g = ptr;
    if (!g || !g->graph) return -1;
    return (int32_t) ggml_graph_n_nodes(g->graph);
}

int decoder_kv_structural_inspect(void *ptr) {
    const struct decoder_kv_structural_graph *g = ptr;
    if (!g || !g->graph || !g->layers) return 0;

    if (!tensor_4d(g->token_embedding, GGML_TYPE_F32, g->hidden, g->vocab, 1, 1, 1) ||
        !tensor_4d(g->token_ids, GGML_TYPE_I32, g->count, 1, 1, 1, 1) ||
        !tensor_4d(g->positions, GGML_TYPE_I32, g->count, 1, 1, 1, 1) ||
        !tensor_4d(g->causal_mask, GGML_TYPE_F32, g->total_len, g->count, 1, 1, 1) ||
        !tensor_4d(g->final_norm_w, GGML_TYPE_F32, g->hidden, 1, 1, 1, 1) ||
        !tensor_4d(g->lm_head_w, GGML_TYPE_F32, g->hidden, g->vocab, 1, 1, 1)) {
        return 0;
    }

    if (!tensor_4d(g->emb, GGML_TYPE_F32, g->hidden, g->count, 1, 1, 1) ||
        g->emb->op != GGML_OP_GET_ROWS ||
        g->emb->src[0] != g->token_embedding || g->emb->src[1] != g->token_ids) {
        return 0;
    }

    const float expected_scale = 1.0f / sqrtf((float) g->head_dim);
    const size_t head_stride = (size_t) g->head_dim * sizeof(float);
    const struct ggml_tensor *x = g->emb;

    for (int32_t l = 0; l < g->num_layers; ++l) {
        const struct decoder_kv_layer_tensors *ly = &g->layers[l];
        if (!tensor_4d(ly->attn_norm_w, GGML_TYPE_F32, g->hidden, 1, 1, 1, 1) ||
            !tensor_4d(ly->q_w, GGML_TYPE_F32, g->hidden, g->hidden, 1, 1, 1) ||
            !tensor_4d(ly->k_w, GGML_TYPE_F32, g->hidden, g->hidden, 1, 1, 1) ||
            !tensor_4d(ly->v_w, GGML_TYPE_F32, g->hidden, g->hidden, 1, 1, 1) ||
            !tensor_4d(ly->o_w, GGML_TYPE_F32, g->hidden, g->hidden, 1, 1, 1) ||
            !tensor_4d(ly->ffn_norm_w, GGML_TYPE_F32, g->hidden, 1, 1, 1, 1) ||
            !tensor_4d(ly->gate_w, GGML_TYPE_F32, g->hidden, g->intermediate, 1, 1, 1) ||
            !tensor_4d(ly->up_w, GGML_TYPE_F32, g->hidden, g->intermediate, 1, 1, 1) ||
            !tensor_4d(ly->down_w, GGML_TYPE_F32, g->intermediate, g->hidden, 1, 1, 1) ||
            !tensor_4d(ly->k_cache, GGML_TYPE_F32, g->hidden, g->max_seq, 1, 1, 1) ||
            !tensor_4d(ly->v_cache, GGML_TYPE_F32, g->hidden, g->max_seq, 1, 1, 1)) {
            return 0;
        }

        if (!check_rms_norm(ly->attn_norm_raw, x, g->hidden, g->count, g->epsilon) ||
            !tensor_4d(ly->xn, GGML_TYPE_F32, g->hidden, g->count, 1, 1, 1) ||
            ly->xn->op != GGML_OP_MUL ||
            ly->xn->src[0] != ly->attn_norm_raw || ly->xn->src[1] != ly->attn_norm_w) {
            return 0;
        }

        if (!check_mul_mat_f32(ly->q_proj, ly->q_w, ly->xn, g->hidden, g->count, 1) ||
            !check_mul_mat_f32(ly->k_proj, ly->k_w, ly->xn, g->hidden, g->count, 1) ||
            !check_mul_mat_f32(ly->v_proj, ly->v_w, ly->xn, g->hidden, g->count, 1)) {
            return 0;
        }

        if (!tensor_4d(ly->q_3d, GGML_TYPE_F32, g->head_dim, g->num_heads, g->count, 1, 1) ||
            ly->q_3d->op != GGML_OP_RESHAPE || ly->q_3d->src[0] != ly->q_proj ||
            !tensor_4d(ly->k_3d, GGML_TYPE_F32, g->head_dim, g->num_heads, g->count, 1, 1) ||
            ly->k_3d->op != GGML_OP_RESHAPE || ly->k_3d->src[0] != ly->k_proj) {
            return 0;
        }

        if (!check_rope_normal(ly->q_rope, ly->q_3d, g->positions,
                               g->head_dim, g->num_heads, g->count, g->max_seq, g->rope_theta) ||
            !check_rope_normal(ly->k_rope, ly->k_3d, g->positions,
                               g->head_dim, g->num_heads, g->count, g->max_seq, g->rope_theta)) {
            return 0;
        }

        const size_t k_write_offs = (size_t) g->past_len * ly->k_cache->nb[1];
        const size_t v_write_offs = (size_t) g->past_len * ly->v_cache->nb[1];
        if (!tensor_4d(ly->k_dst, GGML_TYPE_F32, g->hidden, g->count, 1, 1, 1) ||
            ly->k_dst->op != GGML_OP_VIEW || ly->k_dst->src[0] != ly->k_cache ||
            ly->k_dst->view_src != ly->k_cache || ly->k_dst->view_offs != k_write_offs ||
            !tensor_4d(ly->k_cpy, GGML_TYPE_F32, g->hidden, g->count, 1, 1, 1) ||
            ly->k_cpy->op != GGML_OP_CPY ||
            ly->k_cpy->src[0] != ly->k_rope || ly->k_cpy->src[1] != ly->k_dst ||
            ly->k_cpy->view_src != ly->k_cache || ly->k_cpy->view_offs != k_write_offs ||
            !tensor_4d(ly->v_dst, GGML_TYPE_F32, g->hidden, g->count, 1, 1, 1) ||
            ly->v_dst->op != GGML_OP_VIEW || ly->v_dst->src[0] != ly->v_cache ||
            ly->v_dst->view_src != ly->v_cache || ly->v_dst->view_offs != v_write_offs ||
            !tensor_4d(ly->v_cpy, GGML_TYPE_F32, g->hidden, g->count, 1, 1, 1) ||
            ly->v_cpy->op != GGML_OP_CPY ||
            ly->v_cpy->src[0] != ly->v_proj || ly->v_cpy->src[1] != ly->v_dst ||
            ly->v_cpy->view_src != ly->v_cache || ly->v_cpy->view_offs != v_write_offs) {
            return 0;
        }

        if (!tensor_4d(ly->k_view, GGML_TYPE_F32, g->head_dim, g->num_heads, g->total_len, 1, 1) ||
            ly->k_view->op != GGML_OP_VIEW || ly->k_view->src[0] != ly->k_cache ||
            ly->k_view->view_src != ly->k_cache || ly->k_view->view_offs != 0 ||
            ly->k_view->nb[1] != head_stride || ly->k_view->nb[2] != ly->k_cache->nb[1] ||
            !tensor_4d(ly->v_view, GGML_TYPE_F32, g->head_dim, g->num_heads, g->total_len, 1, 1) ||
            ly->v_view->op != GGML_OP_VIEW || ly->v_view->src[0] != ly->v_cache ||
            ly->v_view->view_src != ly->v_cache || ly->v_view->view_offs != 0 ||
            ly->v_view->nb[1] != head_stride || ly->v_view->nb[2] != ly->v_cache->nb[1]) {
            return 0;
        }

        if (!tensor_4d(ly->q_attn, GGML_TYPE_F32, g->head_dim, g->count, g->num_heads, 1, 0) ||
            ly->q_attn->op != GGML_OP_PERMUTE || ly->q_attn->src[0] != ly->q_rope ||
            !tensor_4d(ly->k_attn, GGML_TYPE_F32, g->head_dim, g->total_len, g->num_heads, 1, 0) ||
            ly->k_attn->op != GGML_OP_PERMUTE || ly->k_attn->src[0] != ly->k_view ||
            !check_mul_mat_f32(ly->kq, ly->k_attn, ly->q_attn, g->total_len, g->count, g->num_heads)) {
            return 0;
        }

        if (!tensor_4d(ly->probs, GGML_TYPE_F32, g->total_len, g->count, g->num_heads, 1, 1) ||
            ly->probs->op != GGML_OP_SOFT_MAX ||
            ly->probs->src[0] != ly->kq || ly->probs->src[1] != g->causal_mask ||
            op_param_f32(ly->probs, 0) != expected_scale ||
            op_param_f32(ly->probs, 1) != 0.0f) {
            return 0;
        }

        if (!tensor_4d(ly->v_perm, GGML_TYPE_F32, g->total_len, g->head_dim, g->num_heads, 1, 0) ||
            ly->v_perm->op != GGML_OP_PERMUTE || ly->v_perm->src[0] != ly->v_view ||
            !tensor_4d(ly->v_cont, GGML_TYPE_F32, g->total_len, g->head_dim, g->num_heads, 1, 1) ||
            ly->v_cont->op != GGML_OP_CONT || ly->v_cont->src[0] != ly->v_perm ||
            !check_mul_mat_f32(ly->kqv, ly->v_cont, ly->probs, g->head_dim, g->count, g->num_heads) ||
            !tensor_4d(ly->kqv_perm, GGML_TYPE_F32, g->head_dim, g->num_heads, g->count, 1, 0) ||
            ly->kqv_perm->op != GGML_OP_PERMUTE || ly->kqv_perm->src[0] != ly->kqv ||
            !tensor_4d(ly->kqv_cont, GGML_TYPE_F32, g->hidden, g->count, 1, 1, 1) ||
            ly->kqv_cont->op != GGML_OP_CONT || ly->kqv_cont->src[0] != ly->kqv_perm ||
            !check_mul_mat_f32(ly->attn_out, ly->o_w, ly->kqv_cont, g->hidden, g->count, 1) ||
            !tensor_4d(ly->x_res1, GGML_TYPE_F32, g->hidden, g->count, 1, 1, 1) ||
            ly->x_res1->op != GGML_OP_ADD ||
            ly->x_res1->src[0] != x || ly->x_res1->src[1] != ly->attn_out) {
            return 0;
        }

        // Enforce topological write-before-read ordering for KV cache updates.
        const int k_cpy_idx = graph_node_index(g->graph, ly->k_cpy);
        const int kq_idx = graph_node_index(g->graph, ly->kq);
        const int v_cpy_idx = graph_node_index(g->graph, ly->v_cpy);
        const int v_cont_idx = graph_node_index(g->graph, ly->v_cont);
        const int kqv_idx = graph_node_index(g->graph, ly->kqv);
        if (k_cpy_idx < 0 || kq_idx <= k_cpy_idx ||
            v_cpy_idx < 0 || v_cont_idx <= v_cpy_idx || kqv_idx <= v_cont_idx) {
            return 0;
        }

        if (!check_rms_norm(ly->ffn_norm_raw, ly->x_res1, g->hidden, g->count, g->epsilon) ||
            !tensor_4d(ly->fn, GGML_TYPE_F32, g->hidden, g->count, 1, 1, 1) ||
            ly->fn->op != GGML_OP_MUL ||
            ly->fn->src[0] != ly->ffn_norm_raw || ly->fn->src[1] != ly->ffn_norm_w ||
            !check_mul_mat_f32(ly->gate, ly->gate_w, ly->fn, g->intermediate, g->count, 1) ||
            !check_mul_mat_f32(ly->up, ly->up_w, ly->fn, g->intermediate, g->count, 1) ||
            !tensor_4d(ly->gate_silu, GGML_TYPE_F32, g->intermediate, g->count, 1, 1, 1) ||
            ly->gate_silu->op != GGML_OP_UNARY ||
            ggml_get_unary_op(ly->gate_silu) != GGML_UNARY_OP_SILU ||
            ly->gate_silu->src[0] != ly->gate ||
            !tensor_4d(ly->act, GGML_TYPE_F32, g->intermediate, g->count, 1, 1, 1) ||
            ly->act->op != GGML_OP_MUL ||
            ly->act->src[0] != ly->gate_silu || ly->act->src[1] != ly->up ||
            !check_mul_mat_f32(ly->ffn_out, ly->down_w, ly->act, g->hidden, g->count, 1) ||
            !tensor_4d(ly->x_out, GGML_TYPE_F32, g->hidden, g->count, 1, 1, 1) ||
            ly->x_out->op != GGML_OP_ADD ||
            ly->x_out->src[0] != ly->x_res1 || ly->x_out->src[1] != ly->ffn_out) {
            return 0;
        }

        x = ly->x_out;
    }

    if (!check_rms_norm(g->final_norm_raw, x, g->hidden, g->count, g->epsilon) ||
        !tensor_4d(g->final_norm, GGML_TYPE_F32, g->hidden, g->count, 1, 1, 1) ||
        g->final_norm->op != GGML_OP_MUL ||
        g->final_norm->src[0] != g->final_norm_raw || g->final_norm->src[1] != g->final_norm_w ||
        !check_mul_mat_f32(g->logits, g->lm_head_w, g->final_norm, g->vocab, g->count, 1)) {
        return 0;
    }

    const int expected_nodes = DECODER_FIXED_NODES + g->num_layers * DECODER_KV_NODES_PER_LAYER;
    return ggml_graph_n_nodes(g->graph) == expected_nodes &&
        ggml_graph_node(g->graph, 0) == g->emb &&
        ggml_graph_node(g->graph, expected_nodes - 1) == g->logits;
}
