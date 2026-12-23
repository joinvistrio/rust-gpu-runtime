// llama.cpp competitor harness for benchmarks/compare/PROTOCOL.md.
//
// Prompt token[i] = (i*7+1) % vocab, positions 0..P-1, one prefill call with logits
// only for the last prompt token, then G greedy single-token decode steps (argmax,
// ties to the lowest index), 1 untimed warmup + R timed reps, each from an empty
// KV cache. Model loading and context creation are excluded from timing.
//
// Generation semantics: generated[0] = argmax(prefill logits); decode step s
// (s = 0..G-1) feeds generated[s] at position P+s and its argmax becomes
// generated[s+1]. Decode time covers the G decode calls including logit readout
// and argmax. Prefill time covers the prefill llama_decode call and the readout of
// the last-token logits (which synchronizes the backend).
//
// Build: see README.md. Usage:
//   bench MODEL.gguf [--threads 4] [--kv f16|f32] [--fa on|off|auto]
//         [--prompt 128] [--gen 128] [--reps 5] [--ctx N] [--ubatch N]
//         [--load-mode auto|none|mmap|mlock|mmap+mlock|dio]
//         [--poll 0..100] [--prio -1..3] [--strict-cpu]
//         [--ngl N] [--warmup N] [--dump-logits FILE] [--verbose]
//
// --ngl N > 0 (GPU builds, see ../gpu/README.md) puts N layers, the KV cache and every op on the
// GPU; the default 0 keeps the CPU-only behaviour of the CPU benchmark.

#include "llama.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <string>
#include <vector>

#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

#ifndef LLAMA_COMMIT_STR
#define LLAMA_COMMIT_STR "unknown"
#endif

namespace {

struct Options {
    std::string model;
    int threads = 4;
    std::string kv = "f16";
    std::string fa = "off";
    int prompt = 128;
    int gen = 128;
    int reps = 5;
    int warmup = 1;
    int ngl = 0;     // 0 = CPU only
    int ctx = 0;     // 0 = prompt + gen
    int ubatch = 0;  // 0 = max(512, prompt)
    std::string load_mode = "auto";  // llama_model_params.load_mode (auto = llama.cpp's default)
    // Any of these attaches a persistent ggml threadpool, as llama-cli and llama-bench do. By
    // default none is attached and ggml creates its own per graph (OpenMP builds: a libgomp team).
    int poll = -1;  // -1 = ggml default
    int prio = 0;
    bool strict_cpu = false;
    bool threadpool = false;
    std::string dump_logits;
    bool verbose = false;
};

[[noreturn]] void usage(const char * argv0) {
    std::fprintf(stderr,
                 "usage: %s MODEL.gguf [--threads N] [--kv f16|f32] [--fa on|off|auto] [--prompt N] [--gen N]\n"
                 "          [--reps N] [--ctx N] [--ubatch N] [--load-mode auto|none|mmap|mlock|mmap+mlock|dio]\n"
                 "          [--poll 0..100] [--prio -1..3] [--strict-cpu] [--ngl N] [--warmup N]\n"
                 "          [--dump-logits FILE] [--verbose]\n",
                 argv0);
    std::exit(2);
}

Options parse(int argc, char ** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) usage(argv[0]);
            return argv[++i];
        };
        if (a == "--threads") o.threads = std::atoi(next().c_str());
        else if (a == "--kv") o.kv = next();
        else if (a == "--fa") o.fa = next();
        else if (a == "--prompt") o.prompt = std::atoi(next().c_str());
        else if (a == "--gen") o.gen = std::atoi(next().c_str());
        else if (a == "--reps") o.reps = std::atoi(next().c_str());
        else if (a == "--warmup") o.warmup = std::atoi(next().c_str());
        else if (a == "--ngl") o.ngl = std::atoi(next().c_str());
        else if (a == "--ctx") o.ctx = std::atoi(next().c_str());
        else if (a == "--ubatch") o.ubatch = std::atoi(next().c_str());
        else if (a == "--load-mode") o.load_mode = next();
        else if (a == "--poll") { o.poll = std::atoi(next().c_str()); o.threadpool = true; }
        else if (a == "--prio") { o.prio = std::atoi(next().c_str()); o.threadpool = true; }
        else if (a == "--strict-cpu") { o.strict_cpu = true; o.threadpool = true; }
        else if (a == "--dump-logits") o.dump_logits = next();
        else if (a == "--verbose") o.verbose = true;
        else if (!a.empty() && a[0] == '-') usage(argv[0]);
        else if (o.model.empty()) o.model = a;
        else usage(argv[0]);
    }
    if (o.model.empty() || o.prompt < 1 || o.gen < 0 || o.reps < 1 || o.threads < 1 || o.warmup < 1 || o.ngl < 0) usage(argv[0]);
    if (o.kv != "f16" && o.kv != "f32") usage(argv[0]);
    static const char * const load_modes[] = {"auto", "none", "mmap", "mlock", "mmap+mlock", "dio"};
    if (std::find(std::begin(load_modes), std::end(load_modes), o.load_mode) == std::end(load_modes)) usage(argv[0]);
    if (o.poll < -1 || o.poll > 100 || o.prio < -1 || o.prio > 3) usage(argv[0]);
    if (o.fa != "on" && o.fa != "off" && o.fa != "auto") usage(argv[0]);
    return o;
}

int argmax(const float * v, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) {
        if (v[i] > v[best]) best = i;  // strict: ties keep the lowest index
    }
    return best;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

using Clock = std::chrono::steady_clock;

struct RunResult {
    double prefill_s = 0;
    double decode_s = 0;
    std::vector<llama_token> generated;
    std::vector<float> last_prompt_logits;
};

void fail(const char * what) {
    std::fprintf(stderr, "error: %s\n", what);
    std::exit(1);
}

RunResult run_once(llama_context * ctx, const Options & o, int n_vocab, bool keep_logits) {
    RunResult r;
    llama_memory_clear(llama_get_memory(ctx), false);

    llama_batch prompt = llama_batch_init(o.prompt, 0, 1);
    for (int i = 0; i < o.prompt; ++i) {
        prompt.token[i] = (llama_token) (((long long) i * 7 + 1) % n_vocab);
        prompt.pos[i] = i;
        prompt.n_seq_id[i] = 1;
        prompt.seq_id[i][0] = 0;
        prompt.logits[i] = (i == o.prompt - 1);
    }
    prompt.n_tokens = o.prompt;

    llama_batch step = llama_batch_init(1, 0, 1);
    step.n_tokens = 1;
    step.n_seq_id[0] = 1;
    step.seq_id[0][0] = 0;
    step.logits[0] = 1;

    r.generated.reserve(o.gen + 1);

    auto t0 = Clock::now();
    if (llama_decode(ctx, prompt) != 0) fail("prefill llama_decode failed");
    const float * logits = llama_get_logits_ith(ctx, -1);  // synchronizes
    auto t1 = Clock::now();
    if (!logits) fail("no prefill logits");
    if (keep_logits) r.last_prompt_logits.assign(logits, logits + n_vocab);
    r.generated.push_back(argmax(logits, n_vocab));

    auto t2 = Clock::now();
    for (int s = 0; s < o.gen; ++s) {
        step.token[0] = r.generated.back();
        step.pos[0] = o.prompt + s;
        if (llama_decode(ctx, step) != 0) fail("decode llama_decode failed");
        const float * l = llama_get_logits_ith(ctx, -1);
        if (!l) fail("no decode logits");
        r.generated.push_back(argmax(l, n_vocab));
    }
    auto t3 = Clock::now();

    r.prefill_s = std::chrono::duration<double>(t1 - t0).count();
    r.decode_s = std::chrono::duration<double>(t3 - t2).count();
    llama_batch_free(prompt);
    llama_batch_free(step);
    return r;
}

void quiet_log(ggml_log_level level, const char * text, void * user) {
    bool verbose = *static_cast<bool *>(user);
    if (verbose || level >= GGML_LOG_LEVEL_WARN) std::fputs(text, stderr);
}

std::string json_array(const std::vector<double> & v) {
    std::string s = "[";
    char buf[64];
    for (size_t i = 0; i < v.size(); ++i) {
        std::snprintf(buf, sizeof buf, "%s%.3f", i ? ", " : "", v[i]);
        s += buf;
    }
    return s + "]";
}

}  // namespace

int main(int argc, char ** argv) {
    Options o = parse(argc, argv);
    llama_log_set(quiet_log, &o.verbose);
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = o.ngl;
    if (o.ngl > 0 && !llama_supports_gpu_offload()) fail("--ngl needs a GPU build of llama.cpp and a visible GPU");
    if (o.load_mode != "auto") mp.load_mode = llama_load_mode_from_str(o.load_mode.c_str());
    llama_model * model = llama_model_load_from_file(o.model.c_str(), mp);
    if (!model) fail("failed to load model");
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    const int n_ctx = o.ctx > 0 ? o.ctx : o.prompt + o.gen;
    const int n_ubatch = o.ubatch > 0 ? o.ubatch : std::max(512, o.prompt);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = std::max(n_ubatch, o.prompt);
    cp.n_ubatch = n_ubatch;
    cp.n_seq_max = 1;
    cp.n_threads = o.threads;
    cp.n_threads_batch = o.threads;
    cp.type_k = o.kv == "f32" ? GGML_TYPE_F32 : GGML_TYPE_F16;
    cp.type_v = cp.type_k;
    cp.flash_attn_type = o.fa == "on"    ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                         : o.fa == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                                         : LLAMA_FLASH_ATTN_TYPE_AUTO;
    cp.no_perf = true;
    cp.offload_kqv = o.ngl > 0;
    cp.op_offload = o.ngl > 0;

    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) fail("failed to create context");

    ggml_threadpool * pool = nullptr;
    if (o.threadpool) {
        ggml_threadpool_params tp = ggml_threadpool_params_default(o.threads);
        if (o.poll >= 0) tp.poll = (uint32_t) o.poll;
        tp.prio = (ggml_sched_priority) o.prio;
        tp.strict_cpu = o.strict_cpu;
        if (o.strict_cpu) {
            for (int i = 0; i < o.threads; ++i) tp.cpumask[i] = true;
        }
        pool = ggml_threadpool_new(&tp);
        if (!pool) fail("failed to create threadpool");
        llama_attach_threadpool(ctx, pool, pool);
    }

    // Warmup (untimed), keeping its logits for --dump-logits.
    RunResult warm = run_once(ctx, o, n_vocab, true);
    for (int i = 1; i < o.warmup; ++i) run_once(ctx, o, n_vocab, false);

    std::vector<double> prefill, decode;
    std::vector<llama_token> generated;
    for (int rep = 0; rep < o.reps; ++rep) {
        RunResult r = run_once(ctx, o, n_vocab, rep == 0);
        prefill.push_back(o.prompt / r.prefill_s);
        decode.push_back(o.gen > 0 ? o.gen / r.decode_s : 0.0);
        if (rep == 0) {
            generated = r.generated;
            if (r.generated != warm.generated) std::fprintf(stderr, "warning: generation differs between runs\n");
        }
    }

    if (!o.dump_logits.empty()) {
        FILE * f = std::fopen(o.dump_logits.c_str(), "wb");
        if (!f) fail("cannot open --dump-logits file");
        // x86 is little-endian, so raw float bytes are f32 LE.
        if (std::fwrite(warm.last_prompt_logits.data(), sizeof(float), n_vocab, f) != (size_t) n_vocab) fail("short write");
        std::fclose(f);
    }

    auto env_or = [](const char * k) { const char * v = std::getenv(k); return std::string(v ? v : ""); };
    const std::string omp_wait = env_or("OMP_WAIT_POLICY"), gomp_spin = env_or("GOMP_SPINCOUNT");
    const std::string pool_desc = !o.threadpool ? "default"
        : "poll=" + (o.poll < 0 ? std::string("default") : std::to_string(o.poll)) + " prio=" + std::to_string(o.prio) +
          (o.strict_cpu ? " strict" : "");
    const char * fa_used = o.fa == "on" ? "on" : o.fa == "off" ? "off" : "auto";
    std::printf("{\"engine\": \"llama.cpp\", \"config\": {\"model\": \"%s\", \"weights\": \"f32\", \"kv_cache_type\": \"%s\", "
                "\"flash_attn\": \"%s\", \"n_ctx\": %u, \"n_batch\": %u, \"n_ubatch\": %u, \"load_mode\": \"%s\", \"threadpool\": \"%s\", \"n_gpu_layers\": %d, \"warmup\": %d, \"prompt_tokens\": %d, "
                "\"decode_tokens\": %d, \"OMP_WAIT_POLICY\": \"%s\", \"GOMP_SPINCOUNT\": \"%s\", \"build\": \"%s\", \"system_info\": \"%s\"}, \"threads\": %d, ",
                o.model.c_str(), o.kv.c_str(), fa_used, llama_n_ctx(ctx), llama_n_batch(ctx), llama_n_ubatch(ctx),
                o.load_mode.c_str(), pool_desc.c_str(), o.ngl, o.warmup,
                o.prompt, o.gen, omp_wait.c_str(), gomp_spin.c_str(), LLAMA_COMMIT_STR, llama_print_system_info(), o.threads);
    std::printf("\"prefill_tok_s\": %s, \"decode_tok_s\": %s, \"median_prefill_tok_s\": %.3f, \"median_decode_tok_s\": %.3f, ",
                json_array(prefill).c_str(), json_array(decode).c_str(), median(prefill), median(decode));
    std::printf("\"generated\": [");
    for (size_t i = 0; i < std::min<size_t>(32, generated.size()); ++i) std::printf("%s%d", i ? ", " : "", generated[i]);
    std::printf("]}\n");

    llama_free(ctx);
    if (pool) ggml_threadpool_free(pool);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
