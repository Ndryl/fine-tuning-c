.PHONY: all serial omp mpi cuda omp_gpu clean test test_grad bench correctness correctness_omp_gpu reference

# -O3 -ffast-math -march=native ~ o -Ofast do llm.c. No NPAD, compile no nó de
# execução (dentro do sbatch) por causa do -march=native.
OPT    ?= -O3 -ffast-math -march=native
CFLAGS  = $(OPT) -Icomum -Illmc -Wno-unknown-pragmas
COMUM   = comum/*.c
# nvcc não aceita as flags do gcc acima
NVFLAGS ?= -O3 -Icomum -Illmc

all: serial omp mpi cuda

serial:
	gcc $(CFLAGS) $(COMUM) serial/*.c -o finetune_serial -lm

omp:
	gcc $(CFLAGS) -fopenmp $(COMUM) openmp/*.c -o finetune_omp -lm

mpi:
	mpicc $(CFLAGS) -fopenmp $(COMUM) mpi/*.c -o finetune_mpi -lm

cuda:
	nvcc $(NVFLAGS) $(COMUM) cuda/*.cu -o finetune_cuda -lm

# ---------------------------------------------------------------- OpenMP na GPU
# Padrão: nvc do NVIDIA HPC SDK (-mp=gpu). GPU_ARCH escolhe a placa:
#   cc70 (V100), cc80 (A100), cc90 (H200); vazio = a GPU do nó onde compila
#   (compile dentro do job). INFO=1 mostra como o nvc mapeou cada região.
# Teste local sem GPU:  make omp_gpu OMPGPU_CC=gcc
#   (as regiões target rodam na CPU: confere a corretude, não a velocidade)
# comum/*.c é compilado com gcc (sem OpenMP) como na versão cuda; o nvc liga tudo.
OMPGPU_CC ?= nvc
ifeq ($(OMPGPU_CC),nvc)
OMPGPU_FLAGS ?= -O3 -mp=gpu $(if $(GPU_ARCH),-gpu=$(GPU_ARCH)) $(if $(INFO),-Minfo=mp)
else
OMPGPU_FLAGS ?= -O3 -fopenmp
endif

omp_gpu:
	@mkdir -p build/omp_gpu
	for f in $(COMUM); do gcc $(CFLAGS) -c $$f -o build/omp_gpu/$$(basename $$f .c).o || exit 1; done
	$(OMPGPU_CC) $(OMPGPU_FLAGS) -Icomum -Illmc omp_gpu/*.c build/omp_gpu/*.o -o finetune_omp_gpu -lm

# testes 1-3 com o binário omp_gpu (o teste 1 roda na CPU)
correctness_omp_gpu: omp_gpu tests/test_lora tests/test_gpt2_lora_grad
	BIN=./finetune_omp_gpu bash tests/test_correctness.sh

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
	rm -f finetune_serial finetune_omp finetune_mpi finetune_cuda finetune_omp_gpu tests/test_lora tests/bench_lora tests/test_gpt2_lora_grad
