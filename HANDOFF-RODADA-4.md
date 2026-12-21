# Handoff: rodada 4 (interrompida em 2026-12-21, 23:27 UTC)

O usuário parou a rodada 4 no meio e pediu para continuar numa tarefa nova.
Esta branch (`claude/rodada-4-wip`) guarda o trabalho parcial. A branch do PR #1
(`feat/fast-cpu-decoder`, head `e2ea692`) não foi alterada.

## Onde o projeto estava (rodada 3, aprovada)

- `crates/runtime-fast`: decoder F32 multithread (pool persistente, GEMM/GEMV AVX-512
  com pesos em painéis de 32 colunas, QKV e gate/up fundidos, poda da última camada
  no prefill, um job do pool por token no decode).
- Resultado (14 rodadas intercaladas, regra pré-registrada em `benchmarks/compare/STATS.md`):
  prefill 2522 tok/s contra 1742 do melhor llama.cpp (1,49x) e 942 do candle MKL (2,72x);
  decode 99,4 contra 77,1 (1,35x) e 62,6 (1,68x). Relatórios em
  `benchmarks/compare/results/round{1,2,3}.md`.
- Folga restante (`docs/fast-cpu-performance-model.md`): prefill tem teto realista de
  3300–3600 tok/s (GEMM a 600–650 GFLOP/s; pico medido 764); o GEMM dentro do modelo
  roda 10–25% mais devagar que isolado. Decode já está em 92–97% da banda de memória
  (teto ~115 tok/s), sobra pouco.

## O que a rodada 4 tentou

Dois engenheiros começaram em paralelo; foram parados antes de reportar.

- **Kernels (`gemm.rs`, `examples/gemm_bench.rs`) — deixou código, salvo aqui:**
  - Kernel de prefill AVX-512 `14 x 32` (28 acumuladores zmm), linhas cortadas em
    blocos balanceados (`m = 128`: 8 blocos de 13 e 2 de 12), itens de trabalho por
    painel divididos em dois segmentos de linhas para balancear os 4 threads.
  - Variantes selecionáveis para A/B (`apply_variant`: `r3` = caminho da rodada 3,
    `new`, `+kcN`, `+auto|+pack|+row`).
  - Novos modos no `gemm_bench`: `--model-seq` (sequência real de GEMMs do modelo
    com buffers de ativação entre as chamadas, para explicar a diferença
    dentro-do-modelo vs isolado), `--scaling`, `--dispatch`, `--ab-variants A,B`.
- **Decoder (`decoder.rs`, `ops.rs`)**: não deixou mudanças no disco.

## Estado do código parcial

- Compila. `cargo test --release -p runtime-fast` passa (9 + 12 + 17 testes),
  rodado só uma vez na passagem.
- **Não medido**: nenhum A/B nem avaliação foi feito com este código; não se sabe se
  é mais rápido. Clippy e precisão (`accuracy.py`) também não foram rodados.
- Próximo passo sugerido: rodar `gemm_bench --ab-variants r3,new` e `--model-seq`,
  depois o bench do modelo inteiro contra o binário da rodada 3, e só então decidir
  se entra no PR.

## O que falta

1. Medir o kernel 14x32 e decidir; fechar a diferença dentro-do-modelo vs isolado.
2. Prefill fora do GEMM (atenção, RoPE/KV, normas, lm_head, barreiras: ~6–9 ms de ~50),
   por exemplo um job do pool por camada como no decode.
3. Cauda do decode (barreiras ~1–2%, lm_head ~14% do token).
4. Gravar no JSON do bench qual caminho de prefill/decode e qual prefetch rodou.
5. Avaliar pela mesma regra (`STATS.md`/`stats.py`) e atualizar o PR #1.

## Como montar os benchmarks

Máquina usada: Xeon Sapphire Rapids de 4 núcleos (AVX-512, AMX), 15 GB, sem GPU.

```sh
# Modelos sintéticos (s: numérica; m: benchmark principal, ~123M parâmetros F32)
python3 tools/bench_model.py s /home/claude/bench-models/s
python3 tools/bench_model.py m /home/claude/bench-models/m

# Nosso runtime
cargo build --release -p runtime-fast --example bench
target/release/examples/bench --model /home/claude/bench-models/m --threads 4 --warmup 1 --reps 5

# llama.cpp (commit 6a72ead8115d); detalhes, build com MKL e knobs em benchmarks/compare/llamacpp/README.md
git clone https://github.com/ggml-org/llama.cpp /home/claude/competitors/llama.cpp
cmake -S /home/claude/competitors/llama.cpp -B /home/claude/competitors/llama.cpp/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DGGML_CUDA=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build /home/claude/competitors/llama.cpp/build -j4 --target llama
benchmarks/compare/llamacpp/build.sh
python3 benchmarks/compare/llamacpp/convert_gguf.py /home/claude/bench-models/m /home/claude/competitors/gguf/m-f32.gguf

# candle 0.11.1 (padrão e MKL; MKL vem das wheels do PyPI mkl-static, mkl-include e
# intel-openmp desempacotadas em /home/claude/competitors/mkl/mklroot)
cd benchmarks/compare/candle && ./run.sh build

# Precisão (oráculo FP64) e comparação intercalada
python3 -I benchmarks/compare/accuracy.py /home/claude/bench-models/m runtime-fast=LOGITS.f32
python3 -I benchmarks/compare/run_all.py --rounds 12 --exact ... --out results/roundN_screen.json
python3 -I benchmarks/compare/stats.py screen results/roundN_screen.json --out results/roundN_plan.json
```

Regras de medição: só um processo pesado por vez na CPU; A/B sempre intercalado na
mesma janela; a regra de decisão está em `benchmarks/compare/STATS.md`.

Notas de trabalho da tarefa anterior:
`/mnt/project-files/.task-notes/cmsg_01T5yqD7Tp5U1BP2BGHgxv6KQuowh7KAbgn1ESGVqdbko7/working-notes.md`.
