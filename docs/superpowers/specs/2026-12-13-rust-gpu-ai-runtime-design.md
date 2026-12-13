# Rust GPU AI Runtime Design

## Intent

Construir uma base aberta, escrita principalmente em Rust, para executar e treinar modelos transformer com foco em desempenho mensurável, baixa latência e uso eficiente de GPUs NVIDIA. A ambição é competir no topo em cargas específicas, sem declarar superioridade geral antes de medições reproduzíveis.

O primeiro caminho será estreito e verificável: um transformer decoder-only denso, uma GPU, um processo e Linux x86_64. Inferência e treinamento farão parte da mesma plataforma, mas serão modos independentes e não disputarão a mesma GPU no primeiro ciclo.

## Objetivos

- Oferecer uma API Rust pequena para carregar pesos, executar inferência e iniciar um treino controlado.
- Manter uma referência CPU para correção numérica e testes diferenciais.
- Usar bibliotecas GPU maduras antes de criar kernels próprios.
- Medir latência, throughput, memória, correção e estabilidade sob uma metodologia pública.
- Permitir substituição de backend sem expor CUDA, Python ou detalhes internos na API pública.
- Usar formatos abertos e versionados para pesos e checkpoints.
- Evoluir para múltiplas GPUs e mais famílias de GPU somente quando testes e necessidades reais justificarem.
- Publicar o código do projeto sob `GPL-2.0-only`, sujeito à auditoria das licenças das dependências e dos artefatos de modelo.

## Não objetivos do primeiro ciclo

- Substituir PyTorch, vLLM, Candle, TensorRT-LLM ou todo o ecossistema de IA.
- Prometer suporte a todas as GPUs NVIDIA, todos os drivers ou todas as versões CUDA antes de testá-los.
- Implementar do zero GEMM, atenção otimizada, autograd geral, coletivas distribuídas ou sharding.
- Treinar um modelo de produção do zero ou manter serving e treino simultaneamente na mesma GPU.
- Suportar todos os formatos, arquiteturas, tokenizers, quantizações e APIs compatíveis com OpenAI.
- Criar uma ABI binária de plugins antes de existir uma segunda implementação mantida.

## Anti-objetivos

- Não usar Rust como argumento suficiente de desempenho.
- Não esconder fallback para CPU ou outro backend quando isso alterar semântica ou latência.
- Não transformar um benchmark de uma configuração em alegação geral de liderança.
- Não aceitar checkpoints, configurações ou código de modelo não confiáveis como se fossem executáveis.
- Não incluir binários proprietários do CUDA Toolkit no pacote sem verificação de redistribuição.

## Escopo aprovado por releases

### Release 0: correção e contratos

- Workspace Rust com licença e documentação.
- Contratos de dispositivo, dtype, layout, capacidades, erros e ownership.
- Modelo transformer pequeno e sintético.
- Backend CPU de referência.
- Pesos `safetensors` e configuração JSON validada.
- Forward, logits e comparação diferencial contra uma referência independente.

### Release 1: inferência em GPU

- Linux x86_64, uma GPU NVIDIA e um processo.
- NVIDIA T4 como primeiro alvo de smoke test quando o ambiente de teste estiver disponível.
- Um runtime CUDA compatível com o ambiente escolhido, registrado no manifesto de suporte; nenhuma faixa ampla será anunciada sem teste.
- Backend GPU inicialmente baseado em bibliotecas maduras ou adaptador existente; FFI CUDA direto só onde o perfilamento justificar.
- Prefill e decode básicos, primeiro para uma solicitação e depois para lote estático.
- CLI local e interface de serving pequena.
- TTFT, latência entre tokens, p50/p95/p99, tokens/s, VRAM e erros observáveis.

### Release 2: treinamento independente

- Mesmo modelo e formatos da inferência.
- CPU FP32 como referência.
- Autograd e AdamW de uma dependência escolhida e fixada no plano de execução.
- Gradcheck, tiny-overfit, acumulação, clipping e verificação de finitude.
- Checkpoint com pesos, estados do otimizador e scheduler, RNG, passo, cursor de dados e checksums.
- Execução em uma GPU depois da aprovação da referência CPU.

### Releases posteriores

- Batching contínuo e KV cache paginado quando o perfilamento mostrar necessidade.
- Kernels CUDA C++/CUTLASS, Triton ou CUDA Rust/CuTile somente por benchmark de gargalo.
- DDP, NCCL, FSDP/ZeRO, tensor/pipeline parallel e multinó conforme os limites de memória e comunicação.
- Backends AMD e outros somente com uma matriz de testes própria.

## Arquitetura

```text
API Rust: Model, Device, Backend, InferenceSession, TrainingSession
                              │
Runtime: execução, memória, scheduler, streams/eventos, telemetria
                              │
Tensor e allocator: shapes, strides, dtype, device, ownership
                              │
Backend por capacidades: CPU de referência, GPU NVIDIA inicial
                              │
Bibliotecas e kernels: Candle/adaptador inicial, cuBLASLt/cuDNN quando medido
                              │
Serving ou treinamento, em modos separados
```

Os contratos devem declarar capacidades, não fingir que todos os dispositivos são iguais. Cada backend informará operações, dtypes, layouts, limites de memória, streams, precisão, determinismo e fallbacks permitidos. A API Rust pública não exporá tipos CUDA, Python, `Vec` interno, traits não versionados ou ABI Rust como promessa binária.

No início, os backends serão crates estaticamente ligados por features Cargo. Uma ABI C com handles opacos, structs `repr(C)`, handshake de versão e tabela de capacidades será considerada somente após uma segunda implementação externa real.

## Formatos e segurança

- Pesos: `safetensors`, com nomes, shapes, dtype, checksum e arquitetura aceitos validados.
- Configuração: JSON versionado e explicitamente limitado ao modelo suportado.
- Checkpoint de treino: tensores mais manifesto JSON contendo versão do schema, configuração, passo, optimizer, scheduler, RNG, sampler, layouts, topologia e checksums.
- Tokenizer e chat template serão identificados e versionados separadamente dos pesos.
- O loader não executará código vindo do repositório do modelo.
- A gravação de checkpoint será atômica e rejeitará estados parciais ou corrompidos.

## Desempenho e aceitação

O objetivo estratégico é superar alternativas em cargas comparáveis, não receber uma medalha por intenção. Cada alegação deverá indicar modelo, pesos, hardware, driver, runtime, dtype, batch, contexto, warm-up, repetições, comando e baseline.

- Inferência: TTFT, latência entre tokens, p50/p95/p99, tokens/s por prefill/decode, VRAM e tempo de fila.
- Treino: tempo por passo, tokens/s, tempo de dados/forward/backward/update, VRAM, loss, grad norm e retomada.
- Correção: forward, logits, gradientes, causalidade, finitude, cache incremental e estado do optimizer.
- Um ganho competitivo só será publicado quando a mediana superar o baseline em uma carga definida e a cauda e a correção permanecerem dentro dos limites ratificados.
- Ausência de benchmark ou hardware adequado será reportada como pendente, nunca como suporte.

## Licença e manutenção

O código do projeto será `GPL-2.0-only`. A compatibilidade da licença do código com cada dependência, wrapper CUDA, biblioteca proprietária, binding, ferramenta de build e modelo será auditada antes da distribuição. O projeto não redistribuirá o CUDA Toolkit sem confirmar os termos aplicáveis.

O repositório terá matriz de suporte separando planejado, compilável, testado e suportado; CI CPU para lógica e CI GPU para execução real; SBOM/proveniência; mantenedores nomeados; política de versões; `CONTRIBUTING`, `SECURITY` e documentação de diagnóstico.

## Decisões abertas antes do primeiro benchmark

1. Modelo de demonstração e licença dos pesos.
2. Versão exata do Rust, CUDA e dependências do primeiro runner NVIDIA.
3. Biblioteca de autograd/AdamW do Release 2.
4. Metas de latência, memória e throughput por workload.
5. Resultado da auditoria de licença do backend NVIDIA e dos artefatos de modelo.

Nenhum código, benchmark, instalação ou execução no Colab faz parte deste documento. O Colab poderá ser usado depois para smoke tests autorizados, sem tratar uma T4 eventual como prova de suporte a todas as GPUs NVIDIA.
