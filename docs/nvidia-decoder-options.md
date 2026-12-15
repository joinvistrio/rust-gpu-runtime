# Decoder NVIDIA: rota sem kernels próprios

Revisão de fontes e código em 2026-12-13. Esta entrega é somente documental:
não adiciona dependências, não compila, não instala SDK, não executa GPU e não
altera o plano aprovado. Hardware, precisão e distribuição continuam pendentes.

## Recomendação

Avaliar **ggml CUDA via API C, com revisão exata fixada**, como executor opcional
do grafo completo do `tiny_decoder`. É uma rota tecnicamente concreta para as
operações faltantes, sem escrever ou modificar kernels. O núcleo ggml é MIT,
compatível em princípio com GPL-2.0-only, preservados os avisos. Isso **não**
aprova automaticamente o conjunto compilado, os headers do Toolkit nem a
distribuição NVIDIA. Não encontrei uma rota completa já aprovada no grafo atual.

Revisão examinada: ggml `4b326040f9303c302abf1ab9703261be2286b167`, cujo
CMake declara versão-base **1.2.0**. Fixar pelo commit, não apenas por esse número:
há mudanças de API de precisão e o header marca interfaces para remoção na v2.
Maturidade operacional vem do uso/sincronização com llama.cpp, não de garantia de
ABI estável nem de suporte comprovado ao nosso fixture.

O caminho recomendado é um executor privado separado do `CudaSession` existente.
ggml deve possuir seus buffers, contexto de grafo e alocador. Não compartilhar
ponteiros, streams ou ownership com cudarc no primeiro incremento. O SGEMM atual
continua sendo uma capacidade independente; não é necessário removê-lo.

```text
Weights/ModelConfig já validados pelo loader Rust
                 |
       adaptador privado Rust -> API C ggml
                 |
      grafo + alocador + backend CUDA único
                 |
     kernels upstream ggml e bibliotecas NVIDIA
                 |
       logits finais -> comparação com referência
```

CPU pode construir o grafo, validar IDs e enviar entradas/metadados. Nenhum
operador numérico do decoder pode ser executado na CPU. Não registrar backend
CPU de execução, não usar scheduler com fallback e verificar cada nó por
`ggml_backend_dev_supports_op` antes de chamar `ggml_backend_graph_compute` no
backend CUDA. Views/reshape são metadados, não fallback numérico. Rejeitar o
grafo inteiro quando um dtype/layout/op não for suportado; não reparar na CPU.

## O que já existe no projeto

- `backend-nvidia/src/cuda_adapter.rs`: contexto/stream privado, buffers F32,
  cópias, sincronização e SGEMM; sem embedding, normalização, RoPE ou decoder.
- `runtime-reference/src/lib.rs`: RMSNorm ponderada, RoPE em pares adjacentes,
  atenção causal MHA, SwiGLU, residual e logits; acumulação FP64 e saída F32.
- `runtime-model/src/lib.rs`: pesos F32, projeções `[out,in]`, cabeças de mesmo
  tamanho e dimensão de cabeça par; não exige GGUF nem arquitetura Llama.
- Cache de referência é vinculado ao decoder e só confirma novas posições/K/V
  depois de logits finitos. Esse contrato deve ser preservado também na GPU.
- `cudarc =0.19.10`, MIT selecionada, apenas driver/cuBLAS: bindings não fornecem
  o restante dos operadores. A auditoria existente distingue uso local e release.

## Cobertura por operação

As entradas abaixo são evidência de código upstream, não testes executados.

| Operação necessária | Rota ggml CUDA examinada | Integração/limite ainda faltante |
| --- | --- | --- |
| Embedding | `ggml_get_rows`; dispatch CUDA GET_ROWS e fonte F32 | IDs I32 validados, upload na GPU; tabela `[h,vocab]` em dimensões ggml |
| Linear e logits | `ggml_mul_mat`, dispatch MUL_MAT | Layout `[in,out]` ggml corresponde aos bytes `[out,in]` atuais; testar transposição e política de precisão |
| RMSNorm ponderada | `ggml_rms_norm` + `ggml_mul` por peso | F32 e linhas contíguas; epsilon da configuração convertido/validado para F32 |
| RoPE | `ggml_rope_ext`, dispatch ROPE F32 | NORMAL, não NEOX; dimensão rotativa = head_dim, freq_base=theta, freq_scale=1, ext_factor=0, attn_factor=1, sem fatores extras |
| Softmax causal | `ggml_soft_max_ext` com máscara e escala | Máscara aditiva 0/-inf com offset do prefixo; max_bias=0, sem ALiBi/sinks; upload de máscara declarada como entrada |
| SiLU/SwiGLU | `ggml_silu` (UNARY/SILU) + `ggml_mul` | `silu(gate)*up`; usar composição básica, sem depender de fusão |
| Residual | `ggml_add`, dispatch ADD | Verificar broadcasting/layout; não usar in-place inicialmente |
| Atenção MHA | MUL_MAT QK + softmax + MUL_MAT PV | Reshape/permute/contiguous por cabeça; fator 1/sqrt(head_dim); não requer FlashAttention |
| KV cache F32 | buffers persistentes, views e `ggml_cpy`/CPY | Política de append/commit é nossa; rollback do comprimento, propriedade por sessão e limite de contexto |

Há fontes CUDA para todos os operadores numéricos dessa composição. Isso não
prova que qualquer combinação de shapes/strides será aceita. O gate por nó e os
testes diferenciais ainda precisam demonstrar o grafo concreto. Atenção composta
materializa scores quadraticamente no prefill: é um caminho de correção, sem
promessa de baixa memória ou desempenho competitivo.

RoPE da referência usa pares `(0,1), (2,3), ...`; o header ggml distingue
explicitamente NORMAL (pares adjacentes) de NEOX (metades). `positions` e IDs
cabem em I32 pelos limites atuais, mas ainda exigem conversão verificada.
Evitar misturar esse fixture com um loader de modelo pronto do llama.cpp.
ggml aceita tensores construídos diretamente; GGUF não é requisito dessa rota.

F32 no armazenamento não garante cálculo F32. Esta revisão tem
`ggml_prec_set_acc` e `ggml_prec_set_src`; solicitar F32 para acumulação e fontes
das projeções, conferir os retornos e suporte do backend e registrar qualquer
override de ambiente. O CUDA pode escolher algoritmos por shape/dispositivo.
Validar todos os logits contra o envelope numérico do projeto, sem alegar
equivalência bit a bit com a referência FP64.

Cache: reservar capacidade máxima K/V por camada, escrever somente a região
nova, ler o prefixo confirmado e o trecho novo e só avançar o comprimento após
sucesso/finitude. Em falha, bytes fora do comprimento confirmado são descartáveis;
o prefixo não pode ser sobrescrito. Views/strides e ordem dos nós CPY precisam
de testes de dependência e de falha. Não é cache paginado nem serviço pronto.

## Licenças, build e alternativas

| Candidato/versão examinada | Licença/fonte verificada | Avaliação para este incremento |
| --- | --- | --- |
| ggml commit acima, base 1.2.0 | LICENSE MIT; APIs/dispatch e CMake no mesmo commit | Melhor candidato para inferência estreita; requer C/C++, CMake e nvcc em ambiente aprovado, além de auditoria do conjunto |
| cudarc 0.19.10 existente | MIT OR Apache-2.0, opção MIT já registrada | Adequado para contexto/cópias/GEMM; não é biblioteca completa de decoder |
| tch 0.22.0 + torch-sys 0.22.0 + LibTorch 2.9.0 | Crates declaram MIT/Apache-2.0; documentação exige LibTorch 2.9.0; LICENSE principal PyTorch com condições BSD | Alternativa maior, interessante para treino futuro; não aprovada: auditar grafo transitivo e artefato LibTorch CUDA inteiro, incluindo terceiros |
| Candle inalterado | Veto já registrado por safetensors Apache-only obrigatório | Excluído; licença de formato não elimina dependência transitiva |
| cuBLAS atual isolado | Termos NVIDIA, auditoria existente | GEMM não resolve normalizações/softmax/RoPE; wrappers adicionais não criam os operadores |
| cuDNN/engine pronto | Nenhum pacote/versão aprovado nesta revisão | Não recomendável como solução automática: precisaria demonstrar embedding/RoPE/cache e suporte ao F32/T4 do fixture, além dos termos próprios |

Não converter a licença principal de PyTorch ou ggml em aprovação de todos os
terceiros. Não selecionei tch porque isso amplia bastante a superfície de build e
auditoria para resolver um único decoder; sua vantagem de autograd pertence ao
plano de treinamento, não é exigência para Task6.

No ggml examinado, `src/ggml-cuda/CMakeLists.txt` liga cudart, cuBLAS e cuBLASLt
(e driver, salvo configuração específica). NCCL tem opção ligada por padrão:
excluir explicitamente. Também excluir CPU, backends extras, FlashAttention e
CUDA graphs nesta primeira avaliação; desativar descoberta dinâmica de plugins.
Alvo de build proposto: CUDA 12.8 e SM75/T4, coerente com o candidato existente,
mas nenhum Toolkit patch/driver/biblioteca é aprovado ou testado por este texto.
Não usar arquitetura `native` em host sem GPU.

O CMake pode buscar CCCL se `GGML_CUDA_CCCL_VERSION` for preenchido; deixá-lo
vazio usa headers do Toolkit, não elimina suas obrigações. Inspecionei como
exemplo os textos CCCL/libcu++ 2.7.0: contêm Apache-2.0 **com LLVM Exceptions**
para libcu++, incluindo cláusula específica GPLv2. Não equivalem ao veto
Apache-only de safetensors. Isso também não identifica a versão incluída no
Toolkit futuro: inventariar headers efetivamente compilados, código incorporado
e exceções do pacote real. Continuam válidos os gates NVIDIA/GPL da auditoria
existente; carregamento dinâmico não é dispensa automática.

## Menor próximo incremento

**Decisão técnica faltante:** selecionar formalmente ggml no commit examinado
como dependência candidata para desenvolvimento local e autorizar, em tarefa
posterior, seu build nativo e bindings C privados. Não há necessidade técnica de
relaxar GPL-2.0-only, escrever kernels ou permitir CPU fallback. Aprovação de
distribuição é uma decisão separada. Se novas dependências continuarem proibidas
também na implementação seguinte, o conjunto driver+cuBLAS atual não completa
esse decoder sob a proibição de kernels próprios.

Após essa seleção e auditoria delimitada, o menor incremento útil é
**embedding F32 por GET_ROWS com IDs repetidos, seguido de RMSNorm ponderada**
em um backend CUDA único, com pesos/IDs residentes e somente saída de teste
copiada para comparação. Não criar outro loader ou alterar a API pública.

Critérios: dtype/layout explícitos; IDs fora da tabela rejeitados antes de FFI;
checagem de suporte por nó; falha explícita sem CUDA ou com op indisponível;
destruição segura; contabilidade declarada para pesos, grafo e workspace. O
budget atual de `CudaSession` não cobre alocações ggml e não pode ser anunciado
como limite deste novo executor. O wrapper C também deve validar antes de
chamadas upstream com asserts/abort; não prometer converter todo erro em Result.

Depois: RoPE/projeções, atenção composta sem cache, logits completos, cache
incremental e comparação prefill/decode. Em host sem driver, só contratos/build
podem ser verificados quando autorizados. Suporte GPU continua pendente até
execução no runner registrado. Task6 não deve ser marcada concluída pela pesquisa.

## Fontes públicas consultadas

- [ggml: revisão exata](https://github.com/ggml-org/ggml/commit/4b326040f9303c302abf1ab9703261be2286b167).
- [LICENSE MIT](https://github.com/ggml-org/ggml/blob/4b326040f9303c302abf1ab9703261be2286b167/LICENSE).
- [API de operadores, RoPE e precisão](https://github.com/ggml-org/ggml/blob/4b326040f9303c302abf1ab9703261be2286b167/include/ggml.h).
- [API de backend e consulta de suporte](https://github.com/ggml-org/ggml/blob/4b326040f9303c302abf1ab9703261be2286b167/include/ggml-backend.h).
- [CUDA: dispatch, suporte e precisão](https://github.com/ggml-org/ggml/blob/4b326040f9303c302abf1ab9703261be2286b167/src/ggml-cuda/ggml-cuda.cu).
- [Embedding CUDA](https://github.com/ggml-org/ggml/blob/4b326040f9303c302abf1ab9703261be2286b167/src/ggml-cuda/getrows.cu), [RoPE CUDA](https://github.com/ggml-org/ggml/blob/4b326040f9303c302abf1ab9703261be2286b167/src/ggml-cuda/rope.cu), [softmax CUDA](https://github.com/ggml-org/ggml/blob/4b326040f9303c302abf1ab9703261be2286b167/src/ggml-cuda/softmax.cu).
- [Opções e versão ggml](https://github.com/ggml-org/ggml/blob/4b326040f9303c302abf1ab9703261be2286b167/CMakeLists.txt), [build/links CUDA](https://github.com/ggml-org/ggml/blob/4b326040f9303c302abf1ab9703261be2286b167/src/ggml-cuda/CMakeLists.txt).
- [tch 0.22.0: requisitos](https://docs.rs/crate/tch/0.22.0), [licença declarada tch](https://crates.io/api/v1/crates/tch/0.22.0), [torch-sys](https://crates.io/api/v1/crates/torch-sys/0.22.0), [PyTorch 2.9.0 LICENSE](https://github.com/pytorch/pytorch/blob/v2.9.0/LICENSE).
- [CCCL 2.7.0 LICENSE](https://github.com/NVIDIA/cccl/blob/v2.7.0/LICENSE), [libcu++ e LLVM Exceptions](https://github.com/NVIDIA/cccl/blob/v2.7.0/libcudacxx/LICENSE.TXT).
- Auditoria local: [dependency-licenses.md](dependency-licenses.md); estado do adaptador: [nvidia-adapter.md](nvidia-adapter.md).

Leitura de código/fontes apenas. Licenças principais e declarações foram
verificadas nas URLs indicadas; não houve auditoria integral de arquivo-fonte,
resolução de dependências novas, compilação ou teste numérico nesta entrega.
