// openmp/main.c — fine-tuning LoRA do GPT-2, versão OpenMP (memória compartilhada)
//
// O laço de treino é exatamente o da serial (serial/main.c); incluímos o mesmo
// arquivo para as duas versões não divergirem. O que muda é a compilação:
// com -fopenmp os "#pragma omp parallel for" dos kernels em comum/gpt2_lora.c
// e comum/lora.c passam a valer, e VERSAO vira "openmp".
//
// Threads: OMP_NUM_THREADS ou --threads N.
#ifndef _OPENMP
#error "compile com -fopenmp (make omp)"
#endif

#include "../serial/main.c"
