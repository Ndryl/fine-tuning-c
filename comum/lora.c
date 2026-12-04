// lora.c — implementação de referência
// Compilado SEM -fopenmp os pragmas são ignorados -> versão sequencial (v1_seq).
// Compilado COM -fopenmp -> versão OpenMP na CPU. Mesmo arquivo, mesmo resultado.
// Os laços já estão organizados para paralelizar sem condição de corrida:
// cada laço externo escreve em posições disjuntas, então as versões
// OpenMP / OpenMP-target só precisam acrescentar os pragmas.
#include "lora.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

// ---------------------------------------------------------------- RNG
static unsigned long long rng_state;
static float rand_uniform(void) {           // xorshift64* -> [0, 1)
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return (float)((rng_state * 2685821657736338717ULL) >> 40) / 16777216.0f;
}

// ---------------------------------------------------------------- init/free
void lora_init(LoRAModel *m, int n_layers, int C, int OC, int r, float alpha,
               int maxN, unsigned long long seed) {
    m->n_layers = n_layers;
    m->maxN = maxN;
    m->r = r;
    size_t per_layer = (size_t)r * C + (size_t)OC * r;
    m->n_params = per_layer * n_layers;
    m->params = calloc(m->n_params, sizeof(float));
    m->grads  = calloc(m->n_params, sizeof(float));
    m->m      = calloc(m->n_params, sizeof(float));
    m->v      = calloc(m->n_params, sizeof(float));
    m->dh     = calloc((size_t)maxN * r, sizeof(float));
    m->layers = calloc(n_layers, sizeof(LoRALayer));

    rng_state = seed ? seed : 1337;
    float bound = 1.0f / sqrtf((float)C);   // uniforme(-1/sqrt(C), 1/sqrt(C))
    for (int l = 0; l < n_layers; l++) {
        LoRALayer *L = &m->layers[l];
        L->C = C; L->OC = OC; L->r = r;
        L->scale = alpha / (float)r;
        size_t off = per_layer * l;
        L->A  = m->params + off;
        L->B  = m->params + off + (size_t)r * C;   // B fica em zero (calloc)
        L->dA = m->grads  + off;
        L->dB = m->grads  + off + (size_t)r * C;
        L->h  = calloc((size_t)maxN * r, sizeof(float));
        for (size_t i = 0; i < (size_t)r * C; i++)
            L->A[i] = (2.0f * rand_uniform() - 1.0f) * bound;
    }
}

void lora_free(LoRAModel *m) {
    for (int l = 0; l < m->n_layers; l++) free(m->layers[l].h);
    free(m->layers); free(m->params); free(m->grads);
    free(m->m); free(m->v); free(m->dh);
}

// ---------------------------------------------------------------- forward
// h   = inp · A^T            [N, r]
// out += s · h · B^T         [N, OC]
void lora_forward(LoRALayer *L, float *out, const float *inp, int N) {
    const int C = L->C, OC = L->OC, r = L->r;
    const float s = L->scale;

    #pragma omp parallel for
    for (int n = 0; n < N; n++) {                     // paralelizável em n
        const float *x = inp + (size_t)n * C;
        float *hn = L->h + (size_t)n * r;
        for (int k = 0; k < r; k++) {
            const float *a = L->A + (size_t)k * C;
            float acc = 0.0f;
            for (int c = 0; c < C; c++) acc += x[c] * a[c];
            hn[k] = acc;
        }
    }
    #pragma omp parallel for
    for (int n = 0; n < N; n++) {                     // paralelizável em (n, o)
        const float *hn = L->h + (size_t)n * r;
        float *y = out + (size_t)n * OC;
        for (int o = 0; o < OC; o++) {
            const float *b = L->B + (size_t)o * r;
            float acc = 0.0f;
            for (int k = 0; k < r; k++) acc += hn[k] * b[k];
            y[o] += s * acc;
        }
    }
}

// ---------------------------------------------------------------- backward
// dh   = s · dout · B        [N, r]
// dB  += s · dout^T · h      [OC, r]
// dA  += dh^T · inp          [r, C]
// dinp += dh · A             [N, C]
void lora_backward(LoRALayer *L, float *dinp, const float *dout, const float *inp,
                   float *dh, int N) {
    const int C = L->C, OC = L->OC, r = L->r;
    const float s = L->scale;

    // 1) dh  — paralelizável em (n, k)
    #pragma omp parallel for collapse(2)
    for (int n = 0; n < N; n++) {
        for (int k = 0; k < r; k++) {
            const float *dy = dout + (size_t)n * OC;
            float acc = 0.0f;
            for (int o = 0; o < OC; o++) acc += dy[o] * L->B[(size_t)o * r + k];
            dh[(size_t)n * r + k] = s * acc;
        }
    }
    // 2) dB  — paralelizável em (o, k): cada thread soma sobre n na sua célula
    #pragma omp parallel for collapse(2)
    for (int o = 0; o < OC; o++) {
        for (int k = 0; k < r; k++) {
            float acc = 0.0f;
            for (int n = 0; n < N; n++)
                acc += dout[(size_t)n * OC + o] * L->h[(size_t)n * r + k];
            L->dB[(size_t)o * r + k] += s * acc;
        }
    }
    // 3) dA  — paralelizável em (k, c)
    #pragma omp parallel for collapse(2)
    for (int k = 0; k < r; k++) {
        for (int c = 0; c < C; c++) {
            float acc = 0.0f;
            for (int n = 0; n < N; n++)
                acc += dh[(size_t)n * r + k] * inp[(size_t)n * C + c];
            L->dA[(size_t)k * C + c] += acc;
        }
    }
    // 4) dinp — paralelizável em (n, c)
    #pragma omp parallel for
    for (int n = 0; n < N; n++) {
        const float *dhn = dh + (size_t)n * r;
        float *dx = dinp + (size_t)n * C;
        for (int c = 0; c < C; c++) {
            float acc = 0.0f;
            for (int k = 0; k < r; k++) acc += dhn[k] * L->A[(size_t)k * C + c];
            dx[c] += acc;
        }
    }
}

// ---------------------------------------------------------------- otimizador
void lora_zero_grad(LoRAModel *m) {
    memset(m->grads, 0, m->n_params * sizeof(float));
}

// AdamW igual ao do llm.c, aplicado só nos parâmetros LoRA (t começa em 1)
void lora_adamw(LoRAModel *m, float lr, float beta1, float beta2, float eps,
                float weight_decay, int t) {
    float bc1 = 1.0f - powf(beta1, (float)t);
    float bc2 = 1.0f - powf(beta2, (float)t);
    #pragma omp parallel for
    for (size_t i = 0; i < m->n_params; i++) {        // paralelizável em i
        float g = m->grads[i];
        m->m[i] = beta1 * m->m[i] + (1.0f - beta1) * g;
        m->v[i] = beta2 * m->v[i] + (1.0f - beta2) * g * g;
        float mhat = m->m[i] / bc1;
        float vhat = m->v[i] / bc2;
        m->params[i] -= lr * (mhat / (sqrtf(vhat) + eps) + weight_decay * m->params[i]);
    }
}

// ---------------------------------------------------------------- I/O
// formato: int32[4] = {magic 20261123, n_layers, r, n_params} + float params[]
int lora_save(const LoRAModel *m, const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int header[4] = {20261123, m->n_layers, m->r, (int)m->n_params};
    fwrite(header, sizeof(int), 4, f);
    fwrite(m->params, sizeof(float), m->n_params, f);
    fclose(f);
    return 0;
}

int lora_load(LoRAModel *m, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    int header[4];
    if (fread(header, sizeof(int), 4, f) != 4 || header[0] != 20261123 ||
        header[1] != m->n_layers || header[2] != m->r || header[3] != (int)m->n_params) {
        fclose(f);
        return -2;
    }
    size_t got = fread(m->params, sizeof(float), m->n_params, f);
    fclose(f);
    return got == m->n_params ? 0 : -3;
}
