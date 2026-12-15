# CUDA 12.8.1: pré-requisitos de compilação Linux aarch64/SBSA

Pesquisa em 2026-12-14. Escopo: documentação pública NVIDIA, metadados e
inspeção do host; ggml fixado em `4b326040f9303c302abf1ab9703261be2286b167`.
Nenhum arquivo executável/SDK foi baixado, instalado ou executado; nenhum termo
foi aceito. Somente este documento foi criado no projeto. Não é aprovação de
distribuição nem conclusão jurídica.

**Resultado:** existe um conjunto oficial CUDA **12.8.1 / linux-sbsa** com nvcc
**12.8.93**, runtime/CCCL/NVML **12.8.90** e cuBLAS **12.8.4.1**. A documentação
desse Toolkit admite `compute_75`/`sm_75` (Turing), e a NVIDIA identifica T4 como
compute capability 7.5. Isso permite propor compilação sem GPU com arquitetura
explícita. Porém **Debian 12 aarch64 deste host não é uma combinação SBSA
qualificada na tabela NVIDIA**. Build/link reais, conteúdo dos arquivos e
execução das ferramentas permanecem sem teste.

## Fontes oficiais e identificação

- [Manifesto CUDA 12.8.1](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.1.json):
  `release_label=12.8.1`, `release_date=2025-03-06`; SHA-256 do JSON recebido:
  `249e28a83008d711d5f72880541c8be6253f6d61608461de4fcb715554a6cf17`.
- [Guia Linux arquivado 12.8.1](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-installation-guide-linux/index.html):
  §§1.1, 1.3, 3.8–3.9, 9–9.2; SHA-256 HTML recebido:
  `673d89604dc5e56c273bf390b60d47725bb1db4db697a09138edcfbade88c6e1`.
- [nvcc 12.8.1](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-compiler-driver-nvcc/index.html):
  listas de arquiteturas reais/virtuais e opções de geração; SHA-256 HTML:
  `8462e1aae8c2f3645390f91e455c9303cdadf00674ebf76174db1395de873ba7`.
- [Release notes 12.8.1](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-toolkit-release-notes/index.html):
  componentes por plataforma e requisitos de execução; SHA-256 HTML:
  `6d534a8b5616b12e63cdde178993a1743875067b73416303a598fac53b4ed020`.
- [Tabela NVIDIA de GPUs](https://developer.nvidia.com/cuda-gpus): T4 na linha 7.5.
- [cuBLAS 12.8.1](https://docs.nvidia.com/cuda/archive/12.8.1/cublas/index.html):
  referências explícitas a Turing 7.5 e cubins sm_75; isso não comprova todo
  operador/dtype de ggml nessa GPU.
- [Índice DEB Ubuntu 22.04 SBSA](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/sbsa/Packages.gz):
  confirma versões e dependências nativas arm64 abaixo; índice mutável, lido
  apenas como metadado. Não habilitado como repositório deste Debian.

Hashes de páginas identificam respostas observadas, não assinaturas. Os hashes
dos arquivos binários abaixo são **declarados pela NVIDIA**, ainda não conferidos
contra downloads. Requisições HTTP HEAD aos cinco URLs retornaram **200**, com
Content-Length igual ao tamanho no manifesto, sem ler os corpos binários.

## Conjunto estreito de componentes

Base para todos os caminhos relativos:
`https://developer.download.nvidia.com/compute/cuda/redist/`.
Cada URL é base + caminho da tabela. Não substituir por `linux-aarch64`.

| Componente | Versão | Caminho relativo SBSA | Bytes declarados |
| --- | --- | --- | ---: |
| nvcc | 12.8.93 | cuda_nvcc/linux-sbsa/cuda_nvcc-linux-sbsa-12.8.93-archive.tar.xz | 70623544 |
| cudart | 12.8.90 | cuda_cudart/linux-sbsa/cuda_cudart-linux-sbsa-12.8.90-archive.tar.xz | 1353824 |
| CCCL | 12.8.90 | cuda_cccl/linux-sbsa/cuda_cccl-linux-sbsa-12.8.90-archive.tar.xz | 928384 |
| NVML development | 12.8.90 | cuda_nvml_dev/linux-sbsa/cuda_nvml_dev-linux-sbsa-12.8.90-archive.tar.xz | 125616 |
| cuBLAS e cuBLASLt | 12.8.4.1 | libcublas/linux-sbsa/libcublas-linux-sbsa-12.8.4.1-archive.tar.xz | 937337100 |

SHA-256 por componente, na mesma ordem:

```text
cuda_nvcc      dc0b713ce69fd921aa53ac68610717d126fc273a3c554b0465cf44d7e379f467
cuda_cudart    9e54c6686b193efa9642e7f6609ce78b064c5d576946478bcff4c024e1acdea7
cuda_cccl      c4fa12bac07c50f81da2089ec1dd2c228350dbd9125075e5c0dde384bf4b0c0f
cuda_nvml_dev  375839df1c69c3eadfabd0b426dd317993b355a272c3371f52b7a265f9bfbb17
libcublas      429803c0ea8aec1db0050f7bfd807d519e22c9bf223c19000d6018d930741028
```

É o **conjunto candidato mínimo por função** para o backend upstream, não um
fechamento binário já demonstrado. Após aprovação, conferir os arquivos efetivos:

- **nvcc:** compilador e ferramentas auxiliares, incluindo ptxas/fatbinary/nvlink,
  NVVM/libdevice e headers internos CRT. Não basta copiar somente bin/nvcc.
- **cudart:** headers CUDA (`cuda.h`, `cuda_runtime.h`, FP16/BF16/FP8/FP4 conforme
  Toolkit), libcudart e stub de libcuda para link sem driver. Verificar localização
  efetiva do stub e headers, sem supor o layout pelo nome do arquivo.
- **CCCL:** headers Thrust/CUB/libcu++ fornecidos pelo Toolkit. 12.8.90 é versão
  do componente Toolkit, não uma versão semântica upstream comprovada de CCCL.
- **NVML:** `nvml.h`; ggml usa carregamento dinâmico de NVML, sem link obrigatório
  a uma biblioteca NVML instalada para compilar esse alvo.
- **cuBLAS:** headers `cublas_v2.h`/`cublasLt.h`, bibliotecas compartilhadas
  libcublas e libcublasLt e symlinks de desenvolvimento. Ambas continuam no link
  de ggml mesmo para GET_ROWS F32 + RMSNorm ponderada.

Evidência suplementar DEB, não receita de instalação: no índice SBSA,
`cuda-nvcc-12-8=12.8.93-1` depende de `cuda-nvvm-12-8=12.8.93-1`,
`cuda-crt-12-8=12.8.93-1`, `cuda-cudart-dev-12-8` e build-essential;
`cuda-cudart-dev-12-8=12.8.90-1` depende de cudart >=12.8.90, CCCL e
`cuda-driver-dev-12-8` >=12.8.90 (stub, não driver de kernel).
`cuda-nvml-dev-12-8=12.8.90-1` fornece headers/links;
`libcublas-dev-12-8=12.8.4.1-1` depende de libcublas >=12.8.4.1.
O tarball nvcc pode agrupar conteúdos separados nesses DEBs; isso deverá ser
confirmado no inventário futuro. Não tratar resolução com `>=` como pin exato.

NCCL, cuDNN, NVRTC, cuFFT, cuRAND, cuSOLVER, cuSPARSE, Nsight, Fabric Manager,
driver de kernel e compat L4T não são requisitos identificados para este build
estreito. Não baixar/instalar o metapacote completo `cuda` para obter o compilador.
Ver [auditoria ggml](ggml-local-audit.md) para exclusões já aceitas.

## Arquitetura host, sistema e SM75

`linux-sbsa` é o pacote para Arm64 SBSA. O manifesto oferece separadamente
`linux-aarch64` para o caminho Jetson; o guia distingue Arm64 SBSA, Jetson dGPU
e Jetson iGPU/L4T. Não inferir Jetson só porque `uname -m` retorna aarch64.
Esta inspeção confirma arquitetura do processo, não certificação SBSA do hardware.

Host observado por `uname -m`, `/etc/os-release`, `gcc --version`,
`getconf GNU_LIBC_VERSION` e procura no PATH: **aarch64, Debian 12 bookworm,
GCC/G++ 12.2.0, glibc 2.36; cmake/ninja/nvcc ausentes do PATH**.
Não foi feita busca em diretórios de outras equipes nem inventário de GPU.

O guia 12.8 Update 1 admite GCC **6.x–14.x** e Clang **7.x–19.x** para SBSA,
com libstdc++ e C++17 suportados. GCC 12.2 cabe no intervalo; isso não qualifica
Debian aarch64. A tabela SBSA lista RHEL 8/9, SLES 15.6, Kylin e Ubuntu
20.04/22.04/24.04 nas revisões especificadas pelo guia. Debian 12.9 consta
somente em **x86_64**. Não existe comprovação nesta pesquisa de pacote Debian 12
SBSA oficialmente qualificado, embora os arquivos SBSA existam.

`CMAKE_CUDA_ARCHITECTURES=75` seleciona instruções da **GPU**, sem converter o
host ou binário final em x86_64. Um build nativo aqui produzirá código host
aarch64 + código GPU SM75; não é o artefato Linux x86_64 da especificação.
Para produzir esse artefato, usar futuramente toolchain/runner x86_64 aprovado
ou uma cadeia de cross-compilation explicitamente validada. Os pacotes CUDA
cross-SBSA descritos pela NVIDIA atendem a outro sentido de cross-compilation;
não são solução automática para aarch64 → x86_64.

**SM75 é suportado documentalmente pelo CUDA 12.8.1**, não apenas por CUDA em
geral: nvcc arquivado lista sm_75/compute_75 e Turing. Não há exclusão SBSA dessa
arquitetura nas fontes examinadas. Confirmar no executável SBSA futuro com
`nvcc --list-gpu-code`/`--list-gpu-arch`, depois compilar/linkar um smoke mínimo.
Compilação com alvo explícito não exige GPU física; execução e correção numérica
exigem T4 ou runner compatível, driver real e bibliotecas adequadas. Stub libcuda
serve somente para link. Não colocar stubs no caminho de execução.

## Termos e avisos antes de qualquer instalação

- Ler [EULA arquivado 12.8.1](https://docs.nvidia.com/cuda/archive/12.8.1/eula/index.html),
  §§1.1.1 (uso/desenvolvimento), 1.1.2 (distribuição), 1.1.6 (componentes com
  outros termos), 1.2 (limitações), suplemento 2.1–2.3 e Attachments A/B.
  Acesso público aos textos não constitui aceite executado por esta tarefa.
- Os cinco `license_path` do manifesto apontam a `COMPONENTE/LICENSE.txt` na
  base redist. Todos foram lidos como texto público e retornaram SHA-256
  `e2c71babfd18a8e69542dd7e9ca018f9caa438094001a58e6bc4d8c999bf0d07`.
  São URLs sem versão no caminho, portanto não substituem o LICENSE/notices
  dentro dos arquivos exatos nem o EULA arquivado.
- Conferir avisos por header CCCL, exceções efetivas e terceiros cuBLAS antes
  de compilar; preservar textos por componente, sem sobrescrevê-los ao juntar
  arquivos. Não presumir Apache-only ou uma versão upstream CCCL pelo rótulo
  12.8.90. A lista de arquivos efetivos ainda está pendente.
- Desenvolvimento local e redistribuição GPL-2.0-only são decisões separadas.
  Archives oficiais não significam que o Toolkit inteiro seja redistribuível.
  Fechar análise de headers incorporados, runtimes/link, avisos, corresponding
  source e conjunto binário antes de qualquer release. Sem aprovação jurídica
  automática por link dinâmico ou CUDA instalado pelo usuário.

## Plano futuro isolado, sem root, ainda não executado

O §9 do guia NVIDIA documenta arquivos por componente para integração em builds
e CI, com manifesto, SHA-256 e extração/estrutura colapsada. Declara que não são
instaladores nem substitutos gerais de DEB/RPM/runfile. Essa é uma rota oficial
de **entrada para build**, viável em diretório gravável sem root, condicionada à
verificação de conteúdo/layout. Não é uma garantia de suporte a este Debian.

1. Registrar decisão sobre termos e ambiente não qualificado. Preferir futuramente
   um ambiente SBSA qualificado para suporte; não criar container/VM nem alterar
   este host nesta tarefa. Disponibilizar CMake >=3.18 e ferramenta de build por
   processo separado aprovado. Com SM75 explícito não se depende de detecção native.
2. Em diretório exclusivo, obter apenas os cinco arquivos fixados acima, conferir
   SHA-256 e listar membros antes da extração. Rejeitar caminhos absolutos,
   `..` e symlinks que saiam da raiz. Guardar arquivos/avisos por componente;
   montar prefixo colapsado sem sobrescrever arquivos divergentes. Seguir layout
   documentado e conferir `bin/nvcc`, `nvvm/libdevice`, includes e lib/stubs.
   Nenhum download binário faz parte da execução atual.
3. No prefixo futuro, executar verificações explícitas (comandos propostos):

```sh
CUDA_STAGE=/var/lib/openbot/tmp/opencode/oss-cuda-12.8.1-sbsa/toolkit
"$CUDA_STAGE/bin/nvcc" --version
"$CUDA_STAGE/bin/nvcc" --list-gpu-code
"$CUDA_STAGE/bin/nvcc" --list-gpu-arch
gcc -dumpmachine
g++ --version
cmake --version
```

4. Exigir sm_75/compute_75 nas listas. Fazer smoke de compilação e link C++17
   com `-gencode arch=compute_75,code=sm_75`, usando host G++ aarch64 e runtime
   do prefixo. Conferir ELF aarch64/NEEDED e localizar libcublas/Lt/cudart/stub.
   Falha de loader/glibc ou layout é evidência a resolver, nunca motivo para
   `--allow-unsupported-compiler`/override. Não rodar o smoke GPU neste host.
5. Configurar ggml em build novo, prefixo explícito, rede bloqueada e **todas**
   as exclusões de [ggml-local-audit.md](ggml-local-audit.md), incluindo backends
   extras OFF. O trecho abaixo acrescenta a seleção do SDK a essa configuração;
   `ggml-reviewed-options.cmake` é um arquivo de cache **a preparar nessa etapa**
   com as opções completas da auditoria, não existe nem foi criado nesta tarefa.

```sh
GGML_SOURCE=/caminho/futuro/ggml-4b326040f9303c302abf1ab9703261be2286b167
GGML_BUILD=/var/lib/openbot/tmp/opencode/oss-cuda-12.8.1-sbsa/ggml-build
cmake -S "$GGML_SOURCE" -B "$GGML_BUILD" \
  -C /caminho/futuro/ggml-reviewed-options.cmake \
  -DCUDAToolkit_ROOT="$CUDA_STAGE" \
  -DCMAKE_CUDA_COMPILER="$CUDA_STAGE/bin/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCMAKE_CXX_STANDARD=17 \
  -DGGML_CUDA=ON -DGGML_CPU=OFF -DGGML_NATIVE=OFF \
  -DGGML_CUDA_NCCL=OFF -DGGML_CUDA_CCCL_VERSION= \
  -DGGML_CUDA_FA=OFF -DGGML_CUDA_GRAPHS=OFF \
  -DGGML_STATIC=OFF -DBUILD_SHARED_LIBS=ON \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON
cmake --build "$GGML_BUILD" --target ggml-cuda --parallel 2
```

Se FindCUDAToolkit não localizar o driver, apontar
`CUDA_cuda_driver_LIBRARY` ao **stub conferido dentro do prefixo**, sem instalar
driver. Não inventar seu caminho antes de inspecionar os arquivos. Manter VMM
conforme decisão da integração; sua remoção não é necessária para a pesquisa.
Registrar cache/trace sem downloads, comandos, versões, hashes, ELF/NEEDED,
avisos e resultado. Não executar init CUDA nem anunciar prova de T4 ao terminar
o build. Driver de execução será uma decisão separada: a tabela 3 das release
notes rotula os requisitos correspondentes como Linux **x86_64**; não copiar
esse número como qualificação de driver SBSA/T4 sem conferir o runner real.

## Pendências delimitadas

Pacotes existentes e suporte documental a SM75: verificados. Conteúdo interno,
hash real de binários, licença por header, dependências ELF, layout colapsado,
nvcc SBSA executável neste Debian, build/link ggml e artefato x86_64: pendentes.
GPU física/driver funcional não foram demonstrados nem são necessários para
esta pesquisa. Próximo passo técnico após disponibilidade aprovada das ferramentas
é inventário e smoke de compilação/link isolados; a pesquisa não depende de nova
ação do usuário e não autoriza instalação, custos ou publicação.
