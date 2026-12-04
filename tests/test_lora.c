// test_lora.c — checa o backward do LoRA por diferenças finitas
// perda de teste: L = sum(out ⊙ G), G aleatório  =>  dout = G
#include "../comum/lora.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static float frand(void) { return (float)rand() / RAND_MAX * 2.0f - 1.0f; }

static double loss_of(LoRALayer *L, const float *x, const float *G, int N) {
    int OC = L->OC;
    float *out = calloc((size_t)N * OC, sizeof(float));  // saída base = 0 (não muda os grads LoRA)
    lora_forward(L, out, x, N);
    double s = 0;
    for (size_t i = 0; i < (size_t)N * OC; i++) s += (double)out[i] * G[i];
    free(out);
    return s;
}

static double check(const char *name, float *p, const float *grad, size_t n,
                    LoRALayer *L, const float *x, const float *G, int N) {
    const float eps = 1e-1f;
    double worst = 0;
    for (size_t t = 0; t < 20; t++) {                // 20 elementos sorteados
        size_t i = (size_t)rand() % n;
        float old = p[i];
        p[i] = old + eps; double lp = loss_of(L, x, G, N);
        p[i] = old - eps; double lm = loss_of(L, x, G, N);
        p[i] = old;
        double num = (lp - lm) / (2.0 * eps);
        double rel = fabs(num - grad[i]) / (fabs(num) + fabs(grad[i]) + 1e-3);
        if (rel > worst) worst = rel;
    }
    printf("%-5s erro relativo máximo = %.2e  %s\n", name, worst, worst < 1e-3 ? "OK" : "FALHOU");
    return worst;
}

int main(void) {
    srand(42);
    const int N = 16, C = 32, OC = 96, r = 4;
    LoRAModel m;
    lora_init(&m, 1, C, OC, r, 8.0f, N, 7);
    LoRALayer *L = &m.layers[0];

    // teste 1: com B = 0 a camada LoRA não muda a saída
    float *x = malloc(sizeof(float) * N * C), *G = malloc(sizeof(float) * N * OC);
    for (int i = 0; i < N * C; i++) x[i] = frand();
    for (int i = 0; i < N * OC; i++) G[i] = frand();
    printf("B = 0 -> contribuição LoRA = %.1e  %s\n", loss_of(L, x, G, N),
           loss_of(L, x, G, N) == 0.0 ? "OK" : "FALHOU");

    // para checar dA, B precisa ser != 0
    for (int i = 0; i < OC * r; i++) L->B[i] = 0.1f * frand();

    // backward analítico
    float *out = calloc((size_t)N * OC, sizeof(float));
    float *dinp = calloc((size_t)N * C, sizeof(float));
    lora_zero_grad(&m);
    lora_forward(L, out, x, N);
    lora_backward(L, dinp, G, x, m.dh, N);

    int fail = 0;
    fail |= check("dA", L->A, L->dA, (size_t)r * C, L, x, G, N) > 1e-3;
    fail |= check("dB", L->B, L->dB, (size_t)OC * r, L, x, G, N) > 1e-3;
    fail |= check("dinp", x, dinp, (size_t)N * C, L, x, G, N) > 1e-3;

    // teste 3: AdamW reduz a perda quando minimizamos L
    double before = loss_of(L, x, G, N);
    for (int t = 1; t <= 50; t++) {
        lora_zero_grad(&m);
        for (int i = 0; i < N * OC; i++) out[i] = 0;
        lora_forward(L, out, x, N);
        for (int i = 0; i < N * C; i++) dinp[i] = 0;
        lora_backward(L, dinp, G, x, m.dh, N);
        lora_adamw(&m, 1e-2f, 0.9f, 0.999f, 1e-8f, 0.0f, t);
    }
    double after = loss_of(L, x, G, N);
    printf("AdamW: perda %.3f -> %.3f  %s\n", before, after, after < before ? "OK" : "FALHOU");
    fail |= !(after < before);

    // teste 4: salvar e carregar o adaptador
    lora_save(&m, "/tmp/adapter.bin");
    float keep = m.params[5];
    m.params[5] = 123.0f;
    int rc = lora_load(&m, "/tmp/adapter.bin");
    printf("save/load: %s\n", (rc == 0 && m.params[5] == keep) ? "OK" : "FALHOU");

    lora_free(&m);
    free(x); free(G); free(out); free(dinp);
    return fail;
}
