# fine-tunning-c

Projeto em C com quatro versões do mesmo programa, uma para cada modelo de execução:

| Modo     | Tecnologia     | Compilador     |
|----------|----------------|----------------|
| `serial` | Sequencial     | `gcc`          |
| `omp`    | OpenMP         | `gcc -fopenmp` |
| `mpi`    | MPI + OpenMP   | `mpicc`        |
| `cuda`   | CUDA (GPU)     | `nvcc`         |

> Estado atual: cada versão é um *hello world*, para validar o ambiente de compilação e execução.

## Estrutura

```
.
├── comum/        # código compartilhado entre as versões (leitura de argumentos)
├── serial/       # versão sequencial
├── openmp/       # versão com OpenMP
├── mpi/          # versão híbrida MPI + OpenMP
├── cuda/         # versão para GPU NVIDIA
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
./finetune.sh [modo] [N] [ITER] [SEED]
```

- `modo`: `serial`, `omp`, `mpi`, `cuda` ou `all` (padrão: `all`)
- `N`, `ITER`, `SEED`: parâmetros do programa (padrão: `256 10 15`)

Exemplos:

```bash
./finetune.sh                          # compila e roda todas as versões
./finetune.sh omp                      # só a versão OpenMP
./finetune.sh serial 512 20 42         # com parâmetros próprios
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
