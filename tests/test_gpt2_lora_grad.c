// test_gpt2_lora_grad.c — gradient check do LoRA DENTRO do GPT-2
//
// O tests/test_lora.c checa o LoRA isolado. Este checa a integração: se
// lora_forward/lora_backward estão no lugar certo do gpt2_forward/backward e se
// o gradiente que chega na qkv (vindo da atenção, MLP, layernorms...) está certo.
// Compara dA e dB analíticos com diferenças finitas centrais da loss do modelo,
// nos elementos de maior |grad| (melhor relação sinal/ruído em fp32).
//
//   make test_grad          (usa models/gpt2_124M.bin e data/machado_train.bin)
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dataloader.h"
#include "gpt2_lora.h"
#include "lora.h"

static double loss_f64(GPT2 *m, const int *x, const int *y, int B, int T) {
    gpt2_forward(m, x, y, B, T);
    double s = 0;
    for (int i = 0; i < B * T; i++) { s += m->acts.losses[i]; }
    return s / (B * T);
}

// índices dos k maiores |g[i]| em [lo, hi)
static void top_k(const float *g, size_t lo, size_t hi, int k, size_t *out) {
    for (int j = 0; j < k; j++) {
        size_t best = lo;
        float bv = -1;
        for (size_t i = lo; i < hi; i++) {
            int usado = 0;
            for (int q = 0; q < j; q++) { if (out[q] == i) { usado = 1; } }
            if (!usado && fabsf(g[i]) > bv) { bv = fabsf(g[i]); best = i; }
        }
        out[j] = best;
    }
}

int main(int argc, char **argv) {
    const char *model_path = argc > 1 ? argv[1] : "models/gpt2_124M.bin";
    const char *data_path = argc > 2 ? argv[2] : "data/machado_train.bin";
    const int B = 2, T = 16, K = 4;
    const float eps = 1e-2f;

    GPT2 m;
    gpt2_build_from_checkpoint(&m, model_path);
    gpt2_alloc(&m, B, T, 8, 16.0f, 1337);
    DataLoader dl;
    dataloader_init(&dl, data_path, B, T, 0, 1);
    dataloader_next_batch(&dl);

    // B != 0 para dA também ser != 0
    srand(3);
    for (int l = 0; l < m.lora.n_layers; l++) {
        LoRALayer *Ly = &m.lora.layers[l];
        for (int i = 0; i < Ly->OC * Ly->r; i++) {
            Ly->B[i] = 0.05f * ((float)rand() / RAND_MAX - 0.5f);
        }
    }

    gpt2_forward(&m, dl.inputs, dl.targets, B, T);
    gpt2_zero_grad(&m);
    gpt2_backward(&m);
    size_t n = m.lora.n_params;
    float *g = malloc(n * sizeof(float));
    memcpy(g, m.lora.grads, n * sizeof(float));

    // camadas checadas: primeira, do meio e última
    int L = m.lora.n_layers, camadas[3] = {0, L / 2, L - 1};
    int falhou = 0;
    double pior = 0;
    for (int c = 0; c < 3; c++) {
        int l = camadas[c];
        LoRALayer *Ly = &m.lora.layers[l];
        size_t a0 = Ly->A - m.lora.params, b0 = Ly->B - m.lora.params;
        size_t nA = (size_t)Ly->r * Ly->C, nB = (size_t)Ly->OC * Ly->r;
        size_t idx[2 * K];
        top_k(g, a0, a0 + nA, K, idx);
        top_k(g, b0, b0 + nB, K, idx + K);
        for (int j = 0; j < 2 * K; j++) {
            size_t i = idx[j];
            float old = m.lora.params[i];
            m.lora.params[i] = old + eps; double lp = loss_f64(&m, dl.inputs, dl.targets, B, T);
            m.lora.params[i] = old - eps; double lm = loss_f64(&m, dl.inputs, dl.targets, B, T);
            m.lora.params[i] = old;
            double num = (lp - lm) / (2.0 * eps);
            double rel = fabs(num - g[i]) / (fabs(num) + fabs(g[i]) + 1e-8);
            if (rel > pior) { pior = rel; }
            int ok = rel < 1e-2;
            falhou |= !ok;
            printf("camada %2d %s[%6zu]  analítico % .6e  numérico % .6e  rel %.1e  %s\n", l,
                   j < K ? "dA" : "dB", j < K ? i - a0 : i - b0, g[i], num, rel, ok ? "OK" : "FALHOU");
        }
    }
    printf("gradiente LoRA no GPT-2: erro relativo máximo %.1e  %s\n", pior, falhou ? "FALHOU" : "OK");

    free(g);
    dataloader_free(&dl);
    gpt2_free(&m);
    return falhou;
}
