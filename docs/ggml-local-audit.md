# ggml CUDA: auditoria delimitada para desenvolvimento local

Data: 2026-12-13. Revisão: `4b326040f9303c302abf1ab9703261be2286b167`.
Leitura de fontes públicas e inspeção do host somente. Nenhuma dependência foi
adicionada, nenhum build/configure foi executado, nenhum SDK foi instalado e
nenhum termo foi aceito. Este documento é a única escrita intencional no projeto.

**Recomendação:** candidato tecnicamente adequado para avançar com um contrato
privado de GET_ROWS F32 → RMSNorm → multiplicação pelo peso. O MIT principal é
compatível em princípio com o projeto GPL-2.0-only, preservados os avisos.
Isso não aprova o conjunto CUDA para distribuição nem equivale a conclusão jurídica.
Sem SDK não é possível compilar o backend CUDA upstream. Sem CMake neste host,
nem o build oficial sem backends está pronto para ser executado como está.

## Revisão, origem e integridade

Fontes obtidas de ggml-org/ggml pelo commit completo, sem seguir main:

- [Commit](https://github.com/ggml-org/ggml/commit/4b326040f9303c302abf1ab9703261be2286b167).
- [Arquivo-fonte tar.gz](https://codeload.github.com/ggml-org/ggml/tar.gz/4b326040f9303c302abf1ab9703261be2286b167),
  5.285.187 bytes, 2.619 arquivos regulares; SHA-256 observado
  `551c1f83c226d1ccd13f9be851f509791a98e81ad9b6f24ff262289dbaa7cdbd`.
  Inspecionado em memória, sem extrair/vendorizar. O hash identifica a resposta
  observada, não é assinatura upstream nem promessa de estabilidade do tarball.
- [LICENSE](https://github.com/ggml-org/ggml/blob/4b326040f9303c302abf1ab9703261be2286b167/LICENSE):
  MIT, Copyright (c) 2023–2026 The ggml authors; exige preservar copyright e licença.
  SHA-256 `94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d`.
- [CMake raiz](https://github.com/ggml-org/ggml/blob/4b326040f9303c302abf1ab9703261be2286b167/CMakeLists.txt):
  versão-base 1.2.0, não substitui o pin do commit.
  SHA-256 `5ebf57639f30e81256b9cc3ff795872ff8f9e935a9d3e060094b2f13acc769e4`.
- [CMake CUDA](https://github.com/ggml-org/ggml/blob/4b326040f9303c302abf1ab9703261be2286b167/src/ggml-cuda/CMakeLists.txt):
  SHA-256 `2ded7ecb6f9aecc42621724c8a134a6ce0a1804a0bec2b9d738a319b64f734bb`.

`.gitmodules` neste commit é vazio. Não há submódulo obrigatório a baixar nessa
rota. O tarball tem outros backends e avisos por arquivo: por exemplo OpenVINO
contém Apache-2.0, SYCL contém MIT e trechos Apache com LLVM-exception, e rope.cu
preserva crédito MIT de Jeffrey Quesnelle e Bowen Peng. A licença raiz não elimina
esses termos. O levantamento por padrões não é uma auditoria integral de todos
os arquivos ou do binário; excluir backends do build não remove seus termos de
um tarball completo redistribuído.

## Requisitos nativos efetivamente visíveis

| Camada | Requisito demonstrado na revisão | Estado/limite |
| --- | --- | --- |
| Núcleo | CMake >=3.14; C11, C++17, projeto C/C++/ASM; Threads; bibliotecas de sistema | Sem Rust/crate novo obrigatório para ler APIs; ligação FFI posterior precisa do ABI C |
| CUDA | CMake >=3.18; find_package(CUDAToolkit), enable_language(CUDA), nvcc e host compiler compatível | Sem SDK a configuração termina em CUDA Toolkit not found; GPU física não é necessária para compilar com SDK e arquitetura explícita |
| Link CUDA padrão | cudart, cuBLAS, cuBLASLt e driver CUDA | cuBLAS/Lt continuam exigidos pelo alvo upstream mesmo se o grafo usar apenas GET_ROWS/RMSNorm/MUL |
| Link de sistema Linux | runtime C/C++, Threads, m e dl conforme alvos | Licenças do toolchain/runtime final ainda devem entrar na auditoria de distribuição |
| Headers | cuda_runtime.h, cuda.h, cublas_v2.h, cublasLt.h, tipos FP16/BF16/FP8 e FP4 conforme versão, nvml.h | Escolher F32 no teste não elimina headers de outros tipos compilados |
| Opcionais excluíveis | NCCL, OpenMP, CCCL externo, CPU/KleidiAI, backends alternativos | Desativar explicitamente, não confiar em descoberta automática |

O candidato CUDA 12.8/SM75 do parecer de arquitetura é coerente como configuração
de avaliação, não um mínimo upstream ou SDK aprovado. `CMAKE_CUDA_ARCHITECTURES=75`
evita detecção `native` sem GPU. O nvcc deve aceitar o compilador host e o pacote
SDK deve corresponder à arquitetura host; aarch64 não vira Linux x86_64 por mudar
essa opção, que seleciona a arquitetura da GPU. Defaults podem incluir SM120 em
CUDA 12.8, com exigências adicionais de CMake: restringir a 75 evita essa seleção,
sem demonstrar que qualquer compilador/driver é compatível.

Fontes: CMake raiz:1–3, 294–302; [src/CMakeLists.txt](https://github.com/ggml-org/ggml/blob/4b326040f9303c302abf1ab9703261be2286b167/src/CMakeLists.txt):186–203, 618–629;
CMake CUDA:16–18, 21–73, 162–191;
[vendors/cuda.h](https://github.com/ggml-org/ggml/blob/4b326040f9303c302abf1ab9703261be2286b167/src/ggml-cuda/vendors/cuda.h):3–24;
[ggml-cuda.cu](https://github.com/ggml-org/ggml/blob/4b326040f9303c302abf1ab9703261be2286b167/src/ggml-cuda/ggml-cuda.cu):98–100, 319–348.
NVML usa carregamento dinâmico para informação do dispositivo; o header continua
necessário. Não confundir isso com uma nova dependência de link obrigatória em
libnvidia-ml: não há tal alvo no CMake CUDA examinado.

## Configuração estreita e sem downloads implícitos

Use diretório de build novo, ambiente controlado e source previamente verificado.
Não reutilize cache que possa conservar backends habilitados. Parâmetros propostos,
não executados, para a etapa posterior com SDK aprovado:

```text
GGML_CUDA=ON
GGML_CPU=OFF
GGML_CPU_ALL_VARIANTS=OFF
GGML_BACKEND_DL=OFF
GGML_BACKEND_DIR=
GGML_NATIVE=OFF
CMAKE_CUDA_ARCHITECTURES=75
GGML_CUDA_NCCL=OFF
GGML_CUDA_FA=OFF
GGML_CUDA_GRAPHS=OFF
GGML_CUDA_CCCL_VERSION=
GGML_OPENMP=OFF
GGML_OPENMP_FETCH=OFF
GGML_CPU_KLEIDIAI=OFF
GGML_LLAMAFILE=OFF
GGML_CPU_HBM=OFF
GGML_BLAS=OFF
GGML_ACCELERATE=OFF
GGML_BUILD_TESTS=OFF
GGML_BUILD_EXAMPLES=OFF
GGML_CCACHE=OFF
GGML_STATIC=OFF
FETCHCONTENT_FULLY_DISCONNECTED=ON
```

Também manter OFF todas as opções de backend: CANN, HIP, HRX, METAL, MUSA, RPC,
VIRTGPU, VIRTGPU_BACKEND, SYCL, VULKAN, WEBGPU, ZDNN, OPENCL, HEXAGON, ZENDNN,
OPENVINO e ET. Desativar GGML_OPENCL_ADRENO_BIN_KERNELS_FETCH como defesa adicional.
BUILD_SHARED_LIBS deve ser escolhido e registrado separadamente: GGML_BACKEND_DL
controla plugins, GGML_STATIC controla bibliotecas externas; nenhum deles prova
isolamento numérico ou aprovação de distribuição. Para uma primeira configuração
de desenvolvimento é razoável BUILD_SHARED_LIBS=ON, GGML_STATIC=OFF, sem plugins.

NCCL é ON por padrão; OFF remove sua procura/link. GGML_CUDA_NO_VMM=ON pode retirar
o link direto do driver no CMake, mas não retira cudart/cuBLAS/Lt, nvcc ou SDK.
Não é uma dispensa de termos e não é necessário mudar VMM para o pequeno grafo.

Download encontrado no caminho CUDA: FetchContent de CCCL somente quando
GGML_CUDA_CCCL_VERSION não vazio. Vazio usa headers do SDK, não uma implementação
livre de termos NVIDIA. Outros caminhos de download encontrados: OpenMP fetch,
CPU/KleidiAI, OpenCL/Adreno, Hexagon, VirtGPU, Vulkan e ZenDNN; seus alvos ficam
excluídos. Tests/examples desligados evitam ampliar a superfície. A opção
FETCHCONTENT_FULLY_DISCONNECTED não bloqueia todo `file(DOWNLOAD)`/ExternalProject:
validar CMakeCache/trace e bloquear egress na execução futura é a verificação
adequada, sem presumir que esse parâmetro sozinho garante build offline.

O upstream usa glob de muitos arquivos .cu e instâncias MMQ/MMF. Desligar FA
reduz seu ramo, mas não cria um build de apenas três operadores. Não foi
encontrada opção CMake para remover cuBLAS/Lt só por o grafo não precisar delas.
Não proponho manter um fork de kernels ou selecionar manualmente .cu nesta fase.

## Como impedir fallback CPU

GGML_CPU=OFF não impede construção de grafo/metadados no host e não equivale a
remover todo código que roda na CPU. Ele exclui o backend de execução CPU.
Não usar scheduler com backend CPU, `ggml_backend_init_best` nem descoberta por
`ggml_backend_load_all`/GGML_BACKEND_PATH. O init_best tenta GPU, IGPU e depois
CPU na revisão examinada. GGML_BACKEND_DL=OFF impede o ramo de plugins compilados,
mas a integração deve também evitar APIs explícitas de carregamento arbitrário.

Usar `ggml_backend_cuda_init(ordinal)` explicitamente, conferir que o backend é
CUDA e consultar supports_op para cada nó antes da submissão direta ao mesmo
backend. Alocar pesos, IDs, intermediários e saída nesse domínio. Op indisponível,
driver ausente ou inicialização falha devem retornar erro, nunca executar a
operação de referência como reparo. Metadados/views e validação de IDs no host
são permitidos; cálculo de embedding/RMSNorm/MUL no host não é fallback aceitável.

Fontes: [registro de backends](https://github.com/ggml-org/ggml/blob/4b326040f9303c302abf1ab9703261be2286b167/src/ggml-backend-reg.cpp):389–396, 574–605;
[API CUDA](https://github.com/ggml-org/ggml/blob/4b326040f9303c302abf1ab9703261be2286b167/include/ggml-cuda.h):23–28;
[API backend](https://github.com/ggml-org/ggml/blob/4b326040f9303c302abf1ab9703261be2286b167/include/ggml-backend.h):199.

## Headers CUDA, CCCL e distribuição

O grant MIT do ggml cobre o código ggml sob esse grant, não headers/objetos CUDA,
cuBLAS, cuBLASLt, driver, NVML, libc++/CCCL ou runtime compilado. O EULA CUDA 12.8.1
e suas seções relevantes já estão em [dependency-licenses.md](dependency-licenses.md).
Desenvolvimento/testes OSI são previstos sujeito aos termos; redistribuição tem
condições separadas. Não se instalou/aceitou SDK nesta auditoria.

CCCL/libcu++ pode ter Apache-2.0 WITH LLVM-exception, inclusive exceção GPLv2,
não o mesmo caso de Apache-only. O exemplo v2.7.0 citado por Arquitetura não prova
a versão embutida no Toolkit a usar. Antes de compilar CUDA, identificar pacote,
headers realmente incluídos, versões, licenças por arquivo e código incorporado.
Antes de distribuir, fechar a análise do conjunto GPL-2.0-only/NVIDIA, avisos,
corresponding source e inventário binário. Carregar bibliotecas do usuário não é
aprovação jurídica automática. Tampouco esta leitura declara incompatibilidade
universal de CUDA. Distribuição continua **audit-pending**.

## O que este host permite e próximo passo executável

Inspeção efetiva por `platform.machine/system`, `shutil.which` e `--version`:
Linux aarch64; cc/c++ Debian GCC 12.2.0, GNU Make 4.3 presentes; cmake, ninja,
nvcc e nvidia-smi ausentes no PATH. Ausência de PATH não é inventário exaustivo
do disco; não procurei SDKs em locais de outras equipes. Não houve teste de build.

1. **Agora, sem instalar nada:** implementar em tarefa própria testes Rust de
   validação e contrato para o pequeno grafo: F32, dimensões/strides, IDs I32
   repetidos e rejeitados fora de faixa, epsilon finito/positivo/conversão F32,
   bytes com checked arithmetic, erro explícito quando executor não compilado.
   Preparar o desenho do ABI C privado e casos esperados a partir da referência,
   sem incluir dependência ggml no Cargo nem implementar kernels.
2. **Etapa nativa sem SDK:** após disponibilizar CMake por processo autorizado,
   ggml-base e ggml com todos os backends OFF podem em princípio compilar C11/C++17
   e permitir teste estrutural de construção do grafo. Não computar esse grafo na
   CPU, não confundir com prova CUDA. Ainda não compilado/verificado; não fornecer
   um comando manual de link como substituto validado do CMake.
3. **Etapa CUDA posterior:** SDK/compilador e termos exatos avaliados, build fixado
   e runner registrado. Construir GET_ROWS F32 com tabela ggml `[hidden,vocab]`,
   IDs I32 repetidos; RMSNorm com epsilon do modelo, depois MUL por peso F32
   `[hidden]`. Para hidden=8/token IDs repetidos, comparar saídas finitas com
   referência independente, declarar tolerâncias e verificar todos os nós CUDA.
   [GET_ROWS CUDA](https://github.com/ggml-org/ggml/blob/4b326040f9303c302abf1ab9703261be2286b167/src/ggml-cuda/getrows.cu)
   indexa linhas sem validar limites de IDs no kernel: checar antes de FFI/upload.
   [RMSNorm CUDA](https://github.com/ggml-org/ggml/blob/4b326040f9303c302abf1ab9703261be2286b167/src/ggml-cuda/norm.cu)
   e supports_op exigem layouts aceitos; não inferir suporte de qualquer stride.

Não compartilhar buffers/streams/ownership de cudarc com ggml nesse incremento.
Testar falha de alocação, destruição segura, sincronização e uso após fechamento;
contabilizar separadamente pesos/grafo/workspace. Wrapper deve validar antes de
asserts/abort upstream, sem prometer transformar todos em Result. A compilação
CUDA futura pode ocorrer sem GPU física com SDK adequado e SM explícito; a prova
numérica não. GPU/decoder completo, cache, desempenho e Task6 permanecem pendentes.

Escopo concluído: pesquisa fixada, opções e caminho de implementação identificados.
Não concluídos: build real, grafo transitivo binário/header definitivo, auditoria
integral por arquivo, teste GPU, suporte ou aprovação de distribuição.
