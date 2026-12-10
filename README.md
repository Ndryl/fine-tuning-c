# fine-tuning-c

Projeto em C com cinco versões do mesmo programa, uma para cada modelo de execução:

| Modo     | Tecnologia     | Compilador     |
|----------|----------------|----------------|
| `serial` | Sequencial     | `gcc`          |
| `omp`    | OpenMP         | `gcc -fopenmp` |
| `mpi`    | MPI + OpenMP   | `mpicc`        |
| `cuda`   | CUDA (GPU)     | `nvcc`         |
| `omp_gpu` | OpenMP target (GPU) | `nvc -mp=gpu` (NVIDIA HPC SDK) |

O problema é o fine-tuning LoRA do GPT-2 (pesos congelados, LoRA na projeção qkv)
em textos de Machado de Assis, baseado no [llm.c](https://github.com/karpathy/llm.c).

> Estado atual: `serial` implementada e validada (testes de corretude passando).
> `omp_gpu` implementada (testes de corretude passando no fallback para CPU).
> `omp`, `mpi` e `cuda` ainda são *hello world* neste branch.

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
- NVIDIA HPC SDK (`nvc`) e uma GPU NVIDIA para a versão `omp_gpu`. Sem GPU, dá para
  testar a corretude com `OMPGPU_CC=gcc ./finetune.sh omp_gpu` (as regiões target rodam na CPU)

Se faltar o compilador de algum modo, o script pula esse modo e continua com os outros.

## Como usar

Na raiz do repositório, rode:

```bash
./finetune.sh [modo] [opções do programa...]
```

- `modo`: `serial`, `omp`, `mpi`, `cuda`, `omp_gpu` ou `all` (padrão: `all`)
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
make omp_gpu    # gera finetune_omp_gpu (GPU_ARCH=cc70|cc80|cc90; OMPGPU_CC=gcc sem GPU)
make correctness_omp_gpu   # testes de corretude com o binário omp_gpu
make clean      # apaga os binários
```

## Observações

- O script usa `mpirun --oversubscribe -x`, que são opções do OpenMPI. Com MPICH ou `srun` (Slurm), a linha do MPI no script precisa ser adaptada.
- CUDA só roda em placa NVIDIA. Sem uma, teste num cluster com GPU ou no Google Colab.
- No NPAD, a versão `omp_gpu` roda com `sbatch slurm_omp_gpu.sbatch` (compila no nó com GPU,
  roda os testes de corretude e o benchmark; tempos por passo em `logs/omp_gpu_*.csv`).
