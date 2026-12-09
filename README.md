# fine-tuning-c

Projeto em C com quatro versões do mesmo programa, uma para cada modelo de execução:

| Modo     | Tecnologia     | Compilador     |
|----------|----------------|----------------|
| `serial` | Sequencial     | `gcc`          |
| `omp`    | OpenMP         | `gcc -fopenmp` |
| `mpi`    | MPI + OpenMP   | `mpicc`        |
| `cuda`   | CUDA (GPU)     | `nvcc`         |

O problema é o fine-tuning LoRA do GPT-2 (pesos congelados, LoRA na projeção qkv)
em textos de Machado de Assis, baseado no [llm.c](https://github.com/karpathy/llm.c).

> Estado atual: `serial` implementada e validada (testes de corretude passando).
> `omp` e `mpi` implementadas (falta validar no NPAD). `cuda` ainda é *hello world*.

## Versão OpenMP

`openmp/main.c` inclui o mesmo laço de treino da serial; a paralelização está
nos `#pragma omp parallel for` dos kernels em `comum/gpt2_lora.c` e `comum/lora.c`
(ignorados sem `-fopenmp`, então a serial não muda). Todos os laços paralelos
escrevem em posições disjuntas, sem atomics nem reduções, para a loss ficar
igual à da serial. A exceção é o `attention_backward`: o passo `t` acumula em
`dkey`/`dvalue` de todos os `t2 <= t`, então os laços foram reordenados para
`(b, h)` paralelo e `t` sequencial.

Medição no NPAD (array de 100 a 500 passos; serial + OpenMP com 1, 2, 4, ... threads):

```bash
mkdir -p logs && sbatch scripts/npad_omp.sbatch
# teste rápido antes:
sbatch --array=0 --time=00:30:00 --export=ALL,STEPS_LIST=10,THREADS_LIST="1 8" scripts/npad_omp.sbatch
```

Resultados em `results/omp/resumo.csv` (uma linha por execução, médias sem o passo 0).

## Versão MPI + OpenMP

Paralelismo de dados: cada rank tem o modelo inteiro e processa `--B` linhas do
batch global (`nprocs * B`); dentro do rank os kernels usam os pragmas OpenMP.
Depois do backward, um único `MPI_Allreduce` soma o buffer contíguo de gradientes
do LoRA (média entre ranks) e cada rank aplica o mesmo AdamW, então os parâmetros
continuam iguais em todos. O tempo do allreduce vai em `t_comm`; no CSV, cada fase
é o tempo do rank mais lento.

`--B` é o batch **por rank**: 2 ranks com `--B 2` veem os mesmos tokens que a
serial com `--B 4` (teste de consistência).

```bash
mkdir -p logs && sbatch scripts/npad_mpi.sbatch        # escala forte, B global = 4
sbatch --export=ALL,ESCALA=fraca scripts/npad_mpi.sbatch
# teste rápido antes:
sbatch --array=0 --time=00:30:00 --export=ALL,STEPS_LIST=10 scripts/npad_mpi.sbatch
```

Resultados em `results/mpi/resumo.csv`.

## Preparação (uma vez)

```bash
pip install numpy requests tiktoken
python scripts/prepare_model.py              # models/gpt2_124M.bin + gpt2_tokenizer.bin
python scripts/prepare_model.py --model 355M # (opcional) 355M / 774M
python scripts/prepare_data.py               # data/machado_train.bin + machado_val.bin
```

Os `.bin` gerados ficam fora do git (ver `.gitignore`).

## Testes de corretude

```bash
make test         # gradient check do LoRA isolado
make test_grad    # gradient check do LoRA dentro do GPT-2
make correctness  # testes 1-3: grad checks, B=0 => loss igual ao GPT-2, overfit em 1 batch
make reference    # curva de loss da serial (config tiny) -> results/reference_loss.csv
```

## Estrutura

```
.
├── comum/        # código compartilhado: argumentos, LoRA, GPT-2, dataloader, timer
├── llmc/         # headers copiados do llm.c (licença MIT)
├── serial/       # versão sequencial
├── openmp/       # versão com OpenMP
├── mpi/          # versão híbrida MPI + OpenMP
├── cuda/         # versão para GPU NVIDIA
├── tests/        # gradient checks e testes de corretude
├── scripts/      # preparação do modelo e dos dados
├── results/      # CSVs de resultados (entram no git)
├── Makefile      # regras de compilação de cada versão
└── finetune.sh   # script que compila e executa as versões
```

## Requisitos

- `gcc` com suporte a OpenMP (serial e omp)
- OpenMPI para a versão MPI:
  ```bash
  sudo apt install openmpi-bin libopenmpi-dev
  ```
- CUDA Toolkit e uma GPU NVIDIA para a versão CUDA

Se faltar o compilador de algum modo, o script pula esse modo e continua com os outros.

## Como usar

Na raiz do repositório, rode:

```bash
./finetune.sh [modo] [opções do programa...]
```

- `modo`: `serial`, `omp`, `mpi`, `cuda` ou `all` (padrão: `all`)
- opções (repassadas ao binário; sem opções = config tiny: 124M, B=4, T=64, 20 passos):
  `--model --data --val --B --T --steps --lr --wd --rank --alpha --seed --threads --csv --save --val_batches --gen --overfit --no-lora --quiet`
  (`./finetune_serial --help` lista os padrões)

O CSV (`--csv`) tem uma linha por passo: `step,loss,t_compute,t_comm,t_transfer,t_update`.
O passo 0 é aquecimento e fica fora das médias.

Exemplos:

```bash
./finetune.sh                          # compila e roda todas as versões
./finetune.sh omp                      # só a versão OpenMP
./finetune.sh serial --steps 200 --val_batches 10 --gen 60   # treino maior + amostra de texto
OMP_NUM_THREADS=4 ./finetune.sh omp    # define o número de threads
NP=2 OMP_NUM_THREADS=8 ./finetune.sh mpi   # 2 processos MPI com 4 threads cada
```

Variáveis de ambiente:

| Variável          | Padrão | Função                                                     |
|-------------------|--------|------------------------------------------------------------|
| `OMP_NUM_THREADS` | `8`    | total de threads OpenMP                                    |
| `NP`              | `4`    | número de processos MPI (as threads são divididas entre eles) |

No final, o script mostra quais modos rodaram (`OK`), quais falharam (`FALHOU`) e quais foram pulados (`PULOU`).

### Compilação manual

```bash
make serial     # gera finetune_serial
make omp        # gera finetune_omp
make mpi        # gera finetune_mpi
make cuda       # gera finetune_cuda
make clean      # apaga os binários
```

## Observações

- O script usa `mpirun --oversubscribe -x`, que são opções do OpenMPI. Com MPICH ou `srun` (Slurm), a linha do MPI no script precisa ser adaptada.
- CUDA só roda em placa NVIDIA. Sem uma, teste num cluster com GPU ou no Google Colab.
