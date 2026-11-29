.PHONY: all serial omp mpi cuda clean

CFLAGS = -O2 -Icomum
COMUM  = comum/*.c

all: serial omp mpi cuda

serial:
	gcc $(CFLAGS) $(COMUM) serial/*.c -o finetune_serial -lm

omp:
	gcc $(CFLAGS) -fopenmp $(COMUM) openmp/*.c -o finetune_omp -lm

mpi:
	mpicc $(CFLAGS) -fopenmp $(COMUM) mpi/*.c -o finetune_mpi -lm

cuda:
	nvcc $(CFLAGS) $(COMUM) cuda/*.cu -o finetune_cuda -lm

clean:
	rm -f finetune_serial finetune_omp finetune_mpi finetune_cuda
