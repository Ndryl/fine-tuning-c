.PHONY: all serial omp mpi cuda clean test test_grad bench correctness correctness_cuda reference

# -O3 -ffast-math -march=native ~ o -Ofast do llm.c. No NPAD, compile no nó de
# execução (dentro do sbatch) por causa do -march=native.
OPT    ?= -O3 -ffast-math -march=native
CFLAGS  = $(OPT) -Icomum -Illmc -Wno-unknown-pragmas
COMUM   = comum/*.c
# nvcc não aceita as flags do gcc acima. CUDA_ARCH=native precisa de CUDA >= 11.5
# e de uma GPU visível (compile dentro do job); senão: make cuda CUDA_ARCH=sm_70
# make cuda TF32=1 liga TF32 nos gemms (Ampere+): mais rápido, menos preciso.
CUDA_ARCH ?= native
NVFLAGS ?= -O3 -arch=$(CUDA_ARCH) -Icomum -Illmc $(if $(TF32),-DUSE_TF32)

all: serial omp mpi cuda

serial:
	gcc $(CFLAGS) $(COMUM) serial/*.c -o finetune_serial -lm

omp:
	gcc $(CFLAGS) -fopenmp $(COMUM) openmp/*.c -o finetune_omp -lm

mpi:
	mpicc $(CFLAGS) -fopenmp $(COMUM) mpi/*.c -o finetune_mpi -lm

# comum/*.c é C puro (o nvcc compilaria como C++ e o lora.c não passaria):
# gcc gera os .o e o nvcc liga tudo com o cuBLAS
cuda:
	@mkdir -p build/cuda
	for f in $(COMUM); do gcc $(CFLAGS) -c $$f -o build/cuda/$$(basename $$f .c).o || exit 1; done
	nvcc $(NVFLAGS) cuda/*.cu build/cuda/*.o -o finetune_cuda -lcublas -lm

# testes 2-3 na versão cuda (o teste 1 roda na CPU)
correctness_cuda: cuda tests/test_lora tests/test_gpt2_lora_grad
	BIN=./finetune_cuda bash tests/test_correctness.sh

# ---------------------------------------------------------------- testes
# 1) gradient check do LoRA (tem que passar sempre)
tests/test_lora: tests/test_lora.c comum/lora.c comum/lora.h
	gcc $(CFLAGS) tests/test_lora.c comum/lora.c -o $@ -lm

test: tests/test_lora
	./tests/test_lora

# benchmark só do LoRA (com OpenMP; OMP_NUM_THREADS=1 = sequencial)
tests/bench_lora: tests/bench_lora.c comum/lora.c comum/lora.h
	gcc $(CFLAGS) -fopenmp tests/bench_lora.c comum/lora.c -o $@ -lm

bench: tests/bench_lora
	for t in 1 2 4 8; do OMP_NUM_THREADS=$$t ./tests/bench_lora 1024 10; done

# gradient check do LoRA dentro do GPT-2 (precisa de models/ e data/)
tests/test_gpt2_lora_grad: tests/test_gpt2_lora_grad.c comum/gpt2_lora.c comum/lora.c comum/*.h
	gcc $(CFLAGS) -fopenmp tests/test_gpt2_lora_grad.c comum/gpt2_lora.c comum/lora.c -o $@ -lm

test_grad: tests/test_gpt2_lora_grad
	./tests/test_gpt2_lora_grad

# testes de corretude 1-3 na versão serial (ver tests/test_correctness.sh)
correctness: serial tests/test_lora tests/test_gpt2_lora_grad
	bash tests/test_correctness.sh

# 4) curva de referência da serial (config tiny), usada pelo teste de consistência
reference: serial
	@mkdir -p logs results
	./finetune_serial --B 4 --T 64 --steps 20 --seed 1337 --csv logs/reference_full.csv --quiet
	cut -d, -f1,2 logs/reference_full.csv > results/reference_loss.csv
	@echo "gravado results/reference_loss.csv"

clean:
	rm -rf build
	rm -f finetune_serial finetune_omp finetune_mpi finetune_cuda tests/test_lora tests/bench_lora tests/test_gpt2_lora_grad
