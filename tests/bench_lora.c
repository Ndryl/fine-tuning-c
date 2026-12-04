// bench_lora.c — mede forward+backward+AdamW do LoRA nas 12 camadas do GPT-2 124M
// Tamanhos reais: N = B*T, C = 768, OC = 3*768 (projeção qkv), r = 8
//
//   seq:  gcc -O3 -o bench_seq tests/bench_lora.c comum/lora.c -lm
//   omp:  gcc -O3 -fopenmp -o bench_omp tests/bench_lora.c comum/lora.c -lm
//   for t in 1 2 4 8; do OMP_NUM_THREADS=$t ./bench_omp 1024 10; done
#include "../comum/lora.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    int N = argc > 1 ? atoi(argv[1]) : 1024;   // B*T (ex.: 8 x 128)
    int steps = argc > 2 ? atoi(argv[2]) : 10;
    const int L = 12, C = 768, OC = 3 * 768, r = 8;

    LoRAModel m;
    lora_init(&m, L, C, OC, r, 16.0f, N, 1337);
    srand(1);
    for (size_t i = 0; i < m.n_params; i++)          // B != 0 para o trabalho ser realista
        m.params[i] += 0.01f * ((float)rand() / RAND_MAX - 0.5f);

    float *x    = malloc(sizeof(float) * (size_t)N * C);
    float *out  = calloc((size_t)N * OC, sizeof(float));
    float *dout = malloc(sizeof(float) * (size_t)N * OC);
    float *dinp = calloc((size_t)N * C, sizeof(float));
    for (size_t i = 0; i < (size_t)N * C; i++) x[i] = (float)rand() / RAND_MAX - 0.5f;
    for (size_t i = 0; i < (size_t)N * OC; i++) dout[i] = (float)rand() / RAND_MAX - 0.5f;

    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    double t_fwd = 0, t_bwd = 0, t_opt = 0;
    for (int s = 0; s <= steps; s++) {               // passo 0 = aquecimento, não conta
        double t0 = now();
        for (int l = 0; l < L; l++) lora_forward(&m.layers[l], out, x, N);
        double t1 = now();
        lora_zero_grad(&m);
        for (int l = 0; l < L; l++) lora_backward(&m.layers[l], dinp, dout, x, m.dh, N);
        double t2 = now();
        lora_adamw(&m, 1e-4f, 0.9f, 0.999f, 1e-8f, 0.0f, s + 1);
        double t3 = now();
        if (s > 0) { t_fwd += t1 - t0; t_bwd += t2 - t1; t_opt += t3 - t2; }
    }
    double total = (t_fwd + t_bwd + t_opt) / steps;
    // checksum: tem que dar o MESMO valor com 1, 2, 4... threads
    double cs = 0;
    for (size_t i = 0; i < m.n_params; i++) cs += m.params[i];

    printf("threads=%d N=%d  fwd=%.2f ms  bwd=%.2f ms  adamw=%.2f ms  total=%.2f ms/passo  checksum=%.6f\n",
           threads, N, 1e3 * t_fwd / steps, 1e3 * t_bwd / steps, 1e3 * t_opt / steps,
           1e3 * total, cs);
    lora_free(&m);
    free(x); free(out); free(dout); free(dinp);
    return 0;
}
