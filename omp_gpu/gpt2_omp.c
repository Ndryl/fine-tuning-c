// gpt2_omp.c — GPT-2 + LoRA na GPU com OpenMP target offload (ver gpt2_omp.h)
//
// Cada "kernel" é uma função com uma região
//   #pragma omp target teams distribute parallel for ... is_device_ptr(...)
// sobre ponteiros alocados com omp_target_alloc. is_device_ptr diz ao OpenMP
// que os ponteiros já são endereços da GPU: nada é copiado na entrada/saída
// da região. Os dados só trafegam em omp_target_memcpy (h2d / d2h).
//
// Dois padrões de paralelismo:
//  - elemento a elemento (matmul, GeLU, residual, atenção...): um laço
//    "teams distribute parallel for collapse(k)" com uma thread por saída;
//  - redução por linha (layernorm, softmax do vocabulário): um time por linha
//    ("teams distribute") e as threads do time dividem a linha com
//    um laço paralelo de RED_NP somas parciais (ver abaixo).
// Tudo em layout row-major, como no llm.c e na versão serial.
#include "gpt2_omp.h"

#include <assert.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ----------------------------------------------------------------------------
// memória no dispositivo

static void *dev_alloc(GPT2Omp *m, size_t bytes) {
    void *p = omp_target_alloc(bytes, m->dev);
    if (p == NULL) {
        fprintf(stderr, "[omp_gpu] omp_target_alloc de %zu bytes falhou (memória da GPU?)\n", bytes);
        exit(EXIT_FAILURE);
    }
    return p;
}

static void h2d(GPT2Omp *m, void *dst, const void *src, size_t bytes) {
    if (omp_target_memcpy(dst, (void *)src, bytes, 0, 0, m->dev, m->host_dev) != 0) {
        fprintf(stderr, "[omp_gpu] omp_target_memcpy H2D de %zu bytes falhou\n", bytes);
        exit(EXIT_FAILURE);
    }
}

static void d2h(GPT2Omp *m, void *dst, const void *src, size_t bytes) {
    if (omp_target_memcpy(dst, (void *)src, bytes, 0, 0, m->host_dev, m->dev) != 0) {
        fprintf(stderr, "[omp_gpu] omp_target_memcpy D2H de %zu bytes falhou\n", bytes);
        exit(EXIT_FAILURE);
    }
}

// x[0..n) = 0 na GPU
static void dev_zero(float *x, size_t n) {
    #pragma omp target teams distribute parallel for is_device_ptr(x)
    for (size_t i = 0; i < n; i++) { x[i] = 0.0f; }
}

// ----------------------------------------------------------------------------
// Redução determinística dentro de um time
//
// "parallel for reduction(+:s)" combina as parciais em ordem que muda de uma
// execução para outra, e em float isso muda os últimos bits do resultado
// (o teste de corretude 2 compara a loss com e sem LoRA bit a bit). Aqui cada
// uma das RED_NP parciais soma sempre os mesmos elementos (i = k, k+RED_NP, ...;
// threads vizinhas leem posições vizinhas) e a soma final das parciais é feita
// por uma thread, em ordem fixa. O resultado não depende de quantas threads o
// time recebeu. (max não precisa disso: o resultado não depende da ordem.)
#define RED_NP 128

// ----------------------------------------------------------------------------
// kernels: forward

// out(N,C) = wte[inp] + wpe[t]
static void encoder_forward(float *out, const int *inp, const float *wte, const float *wpe,
                            int N, int T, int C) {
    #pragma omp target teams distribute parallel for collapse(2) is_device_ptr(out, inp, wte, wpe)
    for (int n = 0; n < N; n++) {
        for (int c = 0; c < C; c++) {
            out[(size_t)n * C + c] = wte[(size_t)inp[n] * C + c] + wpe[(size_t)(n % T) * C + c];
        }
    }
}

// um time por linha; duas passadas (média, depois variância) como na serial
static void layernorm_forward(float *out, float *mean, float *rstd, const float *inp,
                              const float *w, const float *b, int N, int C) {
    #pragma omp target teams distribute is_device_ptr(out, mean, rstd, inp, w, b)
    for (int n = 0; n < N; n++) {
        const float *x = inp + (size_t)n * C;
        float *o = out + (size_t)n * C;
        float part[RED_NP];
        #pragma omp parallel for
        for (int k = 0; k < RED_NP; k++) {
            float acc = 0.0f;
            for (int i = k; i < C; i += RED_NP) { acc += x[i]; }
            part[k] = acc;
        }
        float s = 0.0f;
        for (int k = 0; k < RED_NP; k++) { s += part[k]; }
        float mu = s / C;
        #pragma omp parallel for
        for (int k = 0; k < RED_NP; k++) {
            float acc = 0.0f;
            for (int i = k; i < C; i += RED_NP) { float d = x[i] - mu; acc += d * d; }
            part[k] = acc;
        }
        float v = 0.0f;
        for (int k = 0; k < RED_NP; k++) { v += part[k]; }
        float r = 1.0f / sqrtf(v / C + 1e-5f);
        #pragma omp parallel for
        for (int i = 0; i < C; i++) { o[i] = (r * (x[i] - mu)) * w[i] + b[i]; }
        mean[n] = mu;
        rstd[n] = r;
    }
}

// Cada thread calcula MM_TILE linhas seguidas de uma coluna o: cada peso lido
// da memória é reaproveitado MM_TILE vezes (no fim, linhas além de N repetem a
// última linha e não são gravadas).
#define MM_TILE 4

// out(N,OC) = inp(N,C) · W(OC,C)^T + bias   (bias pode ser NULL)
static void matmul_forward(float *out, const float *inp, const float *W, const float *bias,
                           int N, int C, int OC) {
    int NT = (N + MM_TILE - 1) / MM_TILE;
    #pragma omp target teams distribute parallel for collapse(2) is_device_ptr(out, inp, W, bias)
    for (int nt = 0; nt < NT; nt++) {
        for (int o = 0; o < OC; o++) {
            const float *wr = W + (size_t)o * C;
            const float *x[MM_TILE];
            float acc[MM_TILE];
            for (int j = 0; j < MM_TILE; j++) {
                int n = nt * MM_TILE + j;
                x[j] = inp + (size_t)(n < N ? n : N - 1) * C;
                acc[j] = bias != NULL ? bias[o] : 0.0f;
            }
            for (int i = 0; i < C; i++) {
                float wi = wr[i];
                for (int j = 0; j < MM_TILE; j++) { acc[j] += x[j][i] * wi; }
            }
            for (int j = 0; j < MM_TILE; j++) {
                int n = nt * MM_TILE + j;
                if (n < N) { out[(size_t)n * OC + o] = acc[j]; }
            }
        }
    }
}

// dinp(N,C) = dout(N,OC) · W(OC,C)   (sobrescreve: os buffers de rascunho não acumulam)
// threads vizinhas (c, c+1) leem pesos vizinhos: acesso coalescido a W
static void matmul_backward_input(float *dinp, const float *dout, const float *W,
                                  int N, int C, int OC) {
    int NT = (N + MM_TILE - 1) / MM_TILE;
    #pragma omp target teams distribute parallel for collapse(2) is_device_ptr(dinp, dout, W)
    for (int nt = 0; nt < NT; nt++) {
        for (int c = 0; c < C; c++) {
            const float *dy[MM_TILE];
            float acc[MM_TILE];
            for (int j = 0; j < MM_TILE; j++) {
                int n = nt * MM_TILE + j;
                dy[j] = dout + (size_t)(n < N ? n : N - 1) * OC;
                acc[j] = 0.0f;
            }
            for (int o = 0; o < OC; o++) {
                float wv = W[(size_t)o * C + c];
                for (int j = 0; j < MM_TILE; j++) { acc[j] += dy[j][o] * wv; }
            }
            for (int j = 0; j < MM_TILE; j++) {
                int n = nt * MM_TILE + j;
                if (n < N) { dinp[(size_t)n * C + c] = acc[j]; }
            }
        }
    }
}

#define GELU_SCALING_FACTOR 0.7978845608028654f   // sqrt(2/pi)
static void gelu_forward(float *out, const float *inp, size_t n) {
    #pragma omp target teams distribute parallel for is_device_ptr(out, inp)
    for (size_t i = 0; i < n; i++) {
        float x = inp[i];
        float cube = 0.044715f * x * x * x;
        out[i] = 0.5f * x * (1.0f + tanhf(GELU_SCALING_FACTOR * (x + cube)));
    }
}

static void residual_forward(float *out, const float *a, const float *b, size_t n) {
    #pragma omp target teams distribute parallel for is_device_ptr(out, a, b)
    for (size_t i = 0; i < n; i++) { out[i] = a[i] + b[i]; }
}

// out (B,T,C) e att (B,NH,T,T) a partir de qkv (B,T,3C), em três regiões:
// pré-atenção, softmax causal e soma ponderada dos values
static void attention_forward(float *out, float *att, const float *qkv,
                              int B, int T, int C, int NH) {
    int C3 = 3 * C, hs = C / NH;
    float scale = 1.0f / sqrtf((float)hs);

    // 1) att[b,h,t,t2] = scale * q_t · k_t2   (só t2 <= t)
    #pragma omp target teams distribute parallel for collapse(4) is_device_ptr(att, qkv)
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < NH; h++) {
            for (int t = 0; t < T; t++) {
                for (int t2 = 0; t2 < T; t2++) {
                    if (t2 > t) { continue; }
                    const float *q = qkv + ((size_t)b * T + t) * C3 + h * hs;
                    const float *k = qkv + ((size_t)b * T + t2) * C3 + h * hs + C;
                    float val = 0.0f;
                    for (int i = 0; i < hs; i++) { val += q[i] * k[i]; }
                    att[(((size_t)b * NH + h) * T + t) * T + t2] = val * scale;
                }
            }
        }
    }
    // 2) softmax causal in-place, uma thread por linha (b,h,t); 0 para t2 > t
    int rows = B * NH * T;
    #pragma omp target teams distribute parallel for is_device_ptr(att)
    for (int row = 0; row < rows; row++) {
        int t = row % T;
        float *a = att + (size_t)row * T;
        float mx = -10000.0f;
        for (int t2 = 0; t2 <= t; t2++) { if (a[t2] > mx) { mx = a[t2]; } }
        float s = 0.0f;
        for (int t2 = 0; t2 <= t; t2++) { float e = expf(a[t2] - mx); a[t2] = e; s += e; }
        float inv = s == 0.0f ? 0.0f : 1.0f / s;
        for (int t2 = 0; t2 < T; t2++) { a[t2] = t2 <= t ? a[t2] * inv : 0.0f; }
    }
    // 3) out[b,t,h,i] = sum_{t2<=t} att[b,h,t,t2] * v[b,t2,h,i]
    #pragma omp target teams distribute parallel for collapse(4) is_device_ptr(out, att, qkv)
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < NH; h++) {
                for (int i = 0; i < hs; i++) {
                    const float *a = att + (((size_t)b * NH + h) * T + t) * T;
                    const float *v = qkv + (size_t)b * T * C3 + 2 * C + h * hs + i;
                    float acc = 0.0f;
                    for (int t2 = 0; t2 <= t; t2++) { acc += a[t2] * v[(size_t)t2 * C3]; }
                    out[((size_t)b * T + t) * C + h * hs + i] = acc;
                }
            }
        }
    }
}

// softmax do vocabulário + cross-entropy; um time por linha (b,t)
static void softmax_ce(float *probs, float *losses, const float *logits, const int *targets,
                       int has_targets, int N, int V, int Vp) {
    #pragma omp target teams distribute is_device_ptr(probs, losses, logits, targets)
    for (int n = 0; n < N; n++) {
        const float *x = logits + (size_t)n * Vp;
        float *p = probs + (size_t)n * Vp;
        float mx = -10000.0f;
        #pragma omp parallel for reduction(max:mx)
        for (int i = 0; i < V; i++) { mx = x[i] > mx ? x[i] : mx; }
        float part[RED_NP];
        #pragma omp parallel for
        for (int k = 0; k < RED_NP; k++) {
            float acc = 0.0f;
            for (int i = k; i < V; i += RED_NP) { float e = expf(x[i] - mx); p[i] = e; acc += e; }
            part[k] = acc;
        }
        float s = 0.0f;
        for (int k = 0; k < RED_NP; k++) { s += part[k]; }
        #pragma omp parallel for
        for (int i = 0; i < Vp; i++) { p[i] = i < V ? p[i] / s : 0.0f; }
        if (has_targets) { losses[n] = -logf(p[targets[n]]); }
    }
}

// ----------------------------------------------------------------------------
// kernels: backward

// dlogits (in-place sobre logits) = (probs - 1[i == target]) * dloss; padding = 0
static void crossentropy_softmax_backward(float *dlogits, const float *probs, const int *targets,
                                          float dloss, int N, int V, int Vp) {
    #pragma omp target teams distribute parallel for collapse(2) is_device_ptr(dlogits, probs, targets)
    for (int n = 0; n < N; n++) {
        for (int i = 0; i < Vp; i++) {
            size_t idx = (size_t)n * Vp + i;
            if (i < V) {
                float ind = i == targets[n] ? 1.0f : 0.0f;
                dlogits[idx] = (probs[idx] - ind) * dloss;
            } else {
                dlogits[idx] = 0.0f;
            }
        }
    }
}

// dinp += layernorm_backward(dout) — só o gradiente da entrada; um time por linha
static void layernorm_backward(float *dinp, const float *dout, const float *inp, const float *w,
                               const float *mean, const float *rstd, int N, int C) {
    #pragma omp target teams distribute is_device_ptr(dinp, dout, inp, w, mean, rstd)
    for (int n = 0; n < N; n++) {
        const float *dy = dout + (size_t)n * C;
        const float *x = inp + (size_t)n * C;
        float *dx = dinp + (size_t)n * C;
        float mu = mean[n], r = rstd[n];
        float part1[RED_NP], part2[RED_NP];
        #pragma omp parallel for
        for (int k = 0; k < RED_NP; k++) {
            float a1 = 0.0f, a2 = 0.0f;
            for (int i = k; i < C; i += RED_NP) {
                float norm = (x[i] - mu) * r;
                float dn = w[i] * dy[i];
                a1 += dn;
                a2 += dn * norm;
            }
            part1[k] = a1;
            part2[k] = a2;
        }
        float dmean = 0.0f, dnorm_mean = 0.0f;
        for (int k = 0; k < RED_NP; k++) { dmean += part1[k]; dnorm_mean += part2[k]; }
        dmean = dmean / C;
        dnorm_mean = dnorm_mean / C;
        #pragma omp parallel for
        for (int i = 0; i < C; i++) {
            float norm = (x[i] - mu) * r;
            float dn = w[i] * dy[i];
            dx[i] += (dn - dmean - norm * dnorm_mean) * r;
        }
    }
}

// d = gelu'(inp) * d  (in-place: dl_fch_gelu -> dl_fch)
static void gelu_backward_inplace(float *d, const float *inp, size_t n) {
    #pragma omp target teams distribute parallel for is_device_ptr(d, inp)
    for (size_t i = 0; i < n; i++) {
        float x = inp[i];
        float cube = 0.044715f * x * x * x;
        float tanh_arg = GELU_SCALING_FACTOR * (x + cube);
        float tanh_out = tanhf(tanh_arg);
        float cosh_out = coshf(tanh_arg);
        float sech_out = 1.0f / (cosh_out * cosh_out);
        float local_grad = 0.5f * (1.0f + tanh_out)
                         + x * 0.5f * sech_out * GELU_SCALING_FACTOR * (1.0f + 3.0f * 0.044715f * x * x);
        d[i] = local_grad * d[i];
    }
}

// dqkv (B,T,3C) a partir de datty (B,T,C); usa qkv e att guardados no forward.
// datt é rascunho (B,NH,T,T). Sobrescreve dqkv inteiro.
static void attention_backward(float *dqkv, float *datt, const float *datty, const float *qkv,
                               const float *att, int B, int T, int C, int NH) {
    int C3 = 3 * C, hs = C / NH;
    float scale = 1.0f / sqrtf((float)hs);

    // 1) datt[b,h,t,t2] = datty_t · v_t2   (t2 <= t; o resto fica 0)
    #pragma omp target teams distribute parallel for collapse(4) is_device_ptr(datt, datty, qkv)
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < NH; h++) {
            for (int t = 0; t < T; t++) {
                for (int t2 = 0; t2 < T; t2++) {
                    float val = 0.0f;
                    if (t2 <= t) {
                        const float *dy = datty + ((size_t)b * T + t) * C + h * hs;
                        const float *v = qkv + ((size_t)b * T + t2) * C3 + 2 * C + h * hs;
                        for (int i = 0; i < hs; i++) { val += dy[i] * v[i]; }
                    }
                    datt[(((size_t)b * NH + h) * T + t) * T + t2] = val;
                }
            }
        }
    }
    // 2) datt -> dpreatt in-place: dpre[t3] = att[t3] * (datt[t3] - sum_t2 att[t2] datt[t2])
    int rows = B * NH * T;
    #pragma omp target teams distribute parallel for is_device_ptr(datt, att)
    for (int row = 0; row < rows; row++) {
        int t = row % T;
        float *d = datt + (size_t)row * T;
        const float *a = att + (size_t)row * T;
        float s = 0.0f;
        for (int t2 = 0; t2 <= t; t2++) { s += a[t2] * d[t2]; }
        for (int t3 = 0; t3 < T; t3++) { d[t3] = t3 <= t ? a[t3] * (d[t3] - s) : 0.0f; }
    }
    // 3) para cada posição p = (b, t, h, i), sem condição de corrida (cada thread
    //    escreve só dq, dk e dv da sua posição):
    //    dq[t]  = scale * sum_{t2<=t} dpre[t][t2] * k[t2]
    //    dk[t]  = scale * sum_{t3>=t} dpre[t3][t] * q[t3]
    //    dv[t]  =         sum_{t3>=t} att[t3][t]  * datty[t3]
    #pragma omp target teams distribute parallel for collapse(4) is_device_ptr(dqkv, datt, datty, qkv, att)
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < NH; h++) {
                for (int i = 0; i < hs; i++) {
                    const float *dpre = datt + ((size_t)b * NH + h) * T * T;   // (T,T) da cabeça
                    const float *a = att + ((size_t)b * NH + h) * T * T;
                    const float *qkv_b = qkv + (size_t)b * T * C3 + h * hs + i;
                    const float *dy_b = datty + (size_t)b * T * C + h * hs + i;
                    float dq = 0.0f, dk = 0.0f, dv = 0.0f;
                    for (int t2 = 0; t2 <= t; t2++) {
                        dq += dpre[(size_t)t * T + t2] * qkv_b[(size_t)t2 * C3 + C];    // k[t2]
                    }
                    for (int t3 = t; t3 < T; t3++) {
                        dk += dpre[(size_t)t3 * T + t] * qkv_b[(size_t)t3 * C3];        // q[t3]
                        dv += a[(size_t)t3 * T + t] * dy_b[(size_t)t3 * C];             // datty[t3]
                    }
                    float *dst = dqkv + ((size_t)b * T + t) * C3 + h * hs + i;
                    dst[0] = dq * scale;
                    dst[C] = dk * scale;
                    dst[2 * C] = dv;
                }
            }
        }
    }
}

// AdamW igual a lora_adamw (comum/lora.c)
static void adamw(float *params, const float *grads, float *mm, float *vv, size_t n,
                  float lr, float beta1, float beta2, float eps, float wd, float bc1, float bc2) {
    #pragma omp target teams distribute parallel for is_device_ptr(params, grads, mm, vv)
    for (size_t i = 0; i < n; i++) {
        float g = grads[i];
        float mi = beta1 * mm[i] + (1.0f - beta1) * g;
        float vi = beta2 * vv[i] + (1.0f - beta2) * g * g;
        mm[i] = mi;
        vv[i] = vi;
        float mhat = mi / bc1;
        float vhat = vi / bc2;
        params[i] -= lr * (mhat / (sqrtf(vhat) + eps) + wd * params[i]);
    }
}

// ---------------------------------------------------------------- LoRA na GPU
// Mesmos laços de comum/lora.c, cada um virando uma região target.

// h = inp·A^T (N,r);  out += s · h·B^T (N,OC)
static void lora_forward_dev(float *out, float *h, const float *inp, const float *A,
                             const float *Bw, float s, int N, int C, int OC, int r) {
    #pragma omp target teams distribute parallel for collapse(2) is_device_ptr(h, inp, A)
    for (int n = 0; n < N; n++) {
        for (int k = 0; k < r; k++) {
            const float *x = inp + (size_t)n * C;
            const float *a = A + (size_t)k * C;
            float acc = 0.0f;
            for (int c = 0; c < C; c++) { acc += x[c] * a[c]; }
            h[(size_t)n * r + k] = acc;
        }
    }
    #pragma omp target teams distribute parallel for collapse(2) is_device_ptr(out, h, Bw)
    for (int n = 0; n < N; n++) {
        for (int o = 0; o < OC; o++) {
            const float *hn = h + (size_t)n * r;
            const float *bo = Bw + (size_t)o * r;
            float acc = 0.0f;
            for (int k = 0; k < r; k++) { acc += hn[k] * bo[k]; }
            out[(size_t)n * OC + o] += s * acc;
        }
    }
}

// dh = s·dout·B;  dB += s·dout^T·h;  dA += dh^T·inp;  dinp += dh·A (se dinp != NULL)
static void lora_backward_dev(float *dinp, float *dA, float *dB, float *dh, const float *dout,
                              const float *inp, const float *h, const float *A, const float *Bw,
                              float s, int N, int C, int OC, int r) {
    // 1) dh — (n, k)
    #pragma omp target teams distribute parallel for collapse(2) is_device_ptr(dh, dout, Bw)
    for (int n = 0; n < N; n++) {
        for (int k = 0; k < r; k++) {
            const float *dy = dout + (size_t)n * OC;
            float acc = 0.0f;
            for (int o = 0; o < OC; o++) { acc += dy[o] * Bw[(size_t)o * r + k]; }
            dh[(size_t)n * r + k] = s * acc;
        }
    }
    // 2) dB — (o, k): cada thread soma sobre n na sua célula
    #pragma omp target teams distribute parallel for collapse(2) is_device_ptr(dB, dout, h)
    for (int o = 0; o < OC; o++) {
        for (int k = 0; k < r; k++) {
            float acc = 0.0f;
            for (int n = 0; n < N; n++) { acc += dout[(size_t)n * OC + o] * h[(size_t)n * r + k]; }
            dB[(size_t)o * r + k] += s * acc;
        }
    }
    // 3) dA — (k, c)
    #pragma omp target teams distribute parallel for collapse(2) is_device_ptr(dA, dh, inp)
    for (int k = 0; k < r; k++) {
        for (int c = 0; c < C; c++) {
            float acc = 0.0f;
            for (int n = 0; n < N; n++) { acc += dh[(size_t)n * r + k] * inp[(size_t)n * C + c]; }
            dA[(size_t)k * C + c] += acc;
        }
    }
    // 4) dinp — (n, c)
    if (dinp != NULL) {
        #pragma omp target teams distribute parallel for collapse(2) is_device_ptr(dinp, dh, A)
        for (int n = 0; n < N; n++) {
            for (int c = 0; c < C; c++) {
                const float *dhn = dh + (size_t)n * r;
                float acc = 0.0f;
                for (int k = 0; k < r; k++) { acc += dhn[k] * A[(size_t)k * C + c]; }
                dinp[(size_t)n * C + c] += acc;
            }
        }
    }
}

static float *lora_A(OmpLoRA *L, float *base, int l) { return base + L->per_layer * l; }
static float *lora_B(OmpLoRA *L, float *base, int l) { return base + L->per_layer * l + (size_t)L->r * L->C; }

// ----------------------------------------------------------------------------
// alocação: um omp_target_alloc por grupo, fatiado em tensores

static float *dev_alloc_carve(GPT2Omp *m, float ***ptrs, const size_t *sizes, int n) {
    size_t total = 0;
    for (int i = 0; i < n; i++) { total += sizes[i]; }
    float *mem = (float *)dev_alloc(m, total * sizeof(float));
    float *it = mem;
    for (int i = 0; i < n; i++) { *ptrs[i] = it; it += sizes[i]; }
    return mem;
}

void gpt2o_init(GPT2Omp *m, const char *checkpoint, int B, int T, int rank, float alpha,
                unsigned long long seed) {
    memset(m, 0, sizeof(*m));
    // sem GPU visível o "dispositivo" é o próprio host (fallback do OpenMP)
    m->host_dev = omp_get_initial_device();
    m->dev = omp_get_num_devices() > 0 ? omp_get_default_device() : m->host_dev;

    // CPU: checkpoint e LoRA idênticos aos da serial
    gpt2_build_from_checkpoint(&m->host, checkpoint);
    m->config = m->host.config;
    GPT2Config c = m->config;
    if (T > c.max_seq_len) {
        fprintf(stderr, "Erro: T=%d maior que max_seq_len=%d\n", T, c.max_seq_len);
        exit(1);
    }
    if (c.channels % c.num_heads != 0) { fprintf(stderr, "Erro: C não divisível por NH\n"); exit(1); }
    m->B = B; m->T = T;
    m->host.batch_size = B; m->host.seq_len = T;
    size_t N = (size_t)B * T;
    size_t C = c.channels, L = c.num_layers, NH = c.num_heads, Vp = c.padded_vocab_size;
    lora_init(&m->host.lora, (int)L, (int)C, (int)(3 * C), rank, alpha, (int)N, seed);
    m->use_lora = 1;
    m->mean_loss = -1.0f;

    // pesos: mesmo layout contíguo da CPU -> uma única cópia
    m->params_memory = (float *)dev_alloc(m, m->host.num_parameters * sizeof(float));
    h2d(m, m->params_memory, m->host.params_memory, m->host.num_parameters * sizeof(float));
    {
        float **dst[] = {
            &m->params.wte, &m->params.wpe, &m->params.ln1w, &m->params.ln1b, &m->params.qkvw,
            &m->params.qkvb, &m->params.attprojw, &m->params.attprojb, &m->params.ln2w,
            &m->params.ln2b, &m->params.fcw, &m->params.fcb, &m->params.fcprojw,
            &m->params.fcprojb, &m->params.lnfw, &m->params.lnfb
        };
        float *it = m->params_memory;
        for (int i = 0; i < NUM_PARAMETER_TENSORS; i++) { *dst[i] = it; it += m->host.param_sizes[i]; }
    }
    // os pesos ficam só na GPU daqui em diante (no fallback para CPU, a cópia acima é outra)
    free(m->host.params_memory);
    m->host.params_memory = NULL;

    // ativações
    {
        OmpActs *a = &m->acts;
        float **p[] = { &a->encoded, &a->ln1, &a->ln1_mean, &a->ln1_rstd, &a->qkv, &a->atty,
                        &a->att, &a->residual2, &a->ln2, &a->ln2_mean, &a->ln2_rstd, &a->fch,
                        &a->fch_gelu, &a->residual3, &a->lnf, &a->lnf_mean, &a->lnf_rstd,
                        &a->logits, &a->probs, &a->losses, &a->proj };
        size_t s[] = { N * C, L * N * C, L * N, L * N, L * N * 3 * C, L * N * C,
                       L * B * NH * T * T, L * N * C, L * N * C, L * N, L * N, L * N * 4 * C,
                       L * N * 4 * C, L * N * C, N * C, N, N,
                       N * Vp, N * Vp, N, N * C };
        m->acts_memory = dev_alloc_carve(m, p, s, (int)(sizeof(s) / sizeof(s[0])));
    }
    // gradientes de ativação (rascunho de uma camada)
    {
        OmpGrads *g = &m->grads;
        float **p[] = { &g->dresidual, &g->dC, &g->d4C, &g->dqkv, &g->datt };
        size_t s[] = { N * C, N * C, N * 4 * C, N * 3 * C, B * NH * T * T };
        m->grads_memory = dev_alloc_carve(m, p, s, (int)(sizeof(s) / sizeof(s[0])));
    }
    // LoRA
    {
        OmpLoRA *dl = &m->lora;
        LoRAModel *hl = &m->host.lora;
        dl->n_layers = (int)L; dl->C = (int)C; dl->OC = (int)(3 * C); dl->r = rank;
        dl->scale = hl->layers[0].scale;
        dl->n_params = hl->n_params;
        dl->per_layer = (size_t)rank * C + (size_t)(3 * C) * rank;
        size_t P = dl->n_params;
        dl->params = (float *)dev_alloc(m, P * sizeof(float));
        dl->grads = (float *)dev_alloc(m, P * sizeof(float));
        dl->m = (float *)dev_alloc(m, P * sizeof(float));
        dl->v = (float *)dev_alloc(m, P * sizeof(float));
        dl->h = (float *)dev_alloc(m, L * N * rank * sizeof(float));
        dl->dh = (float *)dev_alloc(m, N * rank * sizeof(float));
        h2d(m, dl->params, hl->params, P * sizeof(float));
        dev_zero(dl->grads, P);
        dev_zero(dl->m, P);
        dev_zero(dl->v, P);
    }
    m->inputs = (int *)dev_alloc(m, N * sizeof(int));
    m->targets = (int *)dev_alloc(m, N * sizeof(int));
    m->losses_host = (float *)malloc(N * sizeof(float));
    if (m->losses_host == NULL) { fprintf(stderr, "Erro: malloc falhou\n"); exit(1); }
}

void gpt2o_free(GPT2Omp *m) {
    omp_target_free(m->params_memory, m->dev);
    omp_target_free(m->acts_memory, m->dev);
    omp_target_free(m->grads_memory, m->dev);
    omp_target_free(m->lora.params, m->dev); omp_target_free(m->lora.grads, m->dev);
    omp_target_free(m->lora.m, m->dev); omp_target_free(m->lora.v, m->dev);
    omp_target_free(m->lora.h, m->dev); omp_target_free(m->lora.dh, m->dev);
    omp_target_free(m->inputs, m->dev); omp_target_free(m->targets, m->dev);
    free(m->losses_host);
    gpt2_free(&m->host);
}

// ----------------------------------------------------------------------------
// passo de treino

void gpt2o_upload(GPT2Omp *m, const int *inputs, const int *targets) {
    int N = m->B * m->T, V = m->config.vocab_size;
    for (int i = 0; i < N; i++) {
        assert(0 <= inputs[i] && inputs[i] < V);
        if (targets != NULL) { assert(0 <= targets[i] && targets[i] < V); }
    }
    h2d(m, m->inputs, inputs, N * sizeof(int));
    if (targets != NULL) { h2d(m, m->targets, targets, N * sizeof(int)); }
    m->has_targets = targets != NULL;
}

void gpt2o_forward(GPT2Omp *m) {
    int B = m->B, T = m->T, N = B * T;
    int C = m->config.channels, L = m->config.num_layers, NH = m->config.num_heads;
    int V = m->config.vocab_size, Vp = m->config.padded_vocab_size;
    size_t NC = (size_t)N * C;
    ParameterTensors p = m->params;
    OmpActs a = m->acts;

    encoder_forward(a.encoded, m->inputs, p.wte, p.wpe, N, T, C);
    for (int l = 0; l < L; l++) {
        const float *residual = l == 0 ? a.encoded : a.residual3 + (size_t)(l - 1) * NC;
        float *ln1 = a.ln1 + (size_t)l * NC;
        float *ln1_mean = a.ln1_mean + (size_t)l * N, *ln1_rstd = a.ln1_rstd + (size_t)l * N;
        float *qkv = a.qkv + (size_t)l * 3 * NC;
        float *atty = a.atty + (size_t)l * NC;
        float *att = a.att + (size_t)l * B * NH * T * T;
        float *residual2 = a.residual2 + (size_t)l * NC;
        float *ln2 = a.ln2 + (size_t)l * NC;
        float *ln2_mean = a.ln2_mean + (size_t)l * N, *ln2_rstd = a.ln2_rstd + (size_t)l * N;
        float *fch = a.fch + (size_t)l * 4 * NC;
        float *fch_gelu = a.fch_gelu + (size_t)l * 4 * NC;
        float *residual3 = a.residual3 + (size_t)l * NC;

        layernorm_forward(ln1, ln1_mean, ln1_rstd, residual, p.ln1w + (size_t)l * C, p.ln1b + (size_t)l * C, N, C);
        matmul_forward(qkv, ln1, p.qkvw + (size_t)l * 3 * C * C, p.qkvb + (size_t)l * 3 * C, N, C, 3 * C);
        if (m->use_lora) {
            OmpLoRA *lo = &m->lora;
            lora_forward_dev(qkv, lo->h + (size_t)l * N * lo->r, ln1, lora_A(lo, lo->params, l),
                             lora_B(lo, lo->params, l), lo->scale, N, lo->C, lo->OC, lo->r);
        }
        attention_forward(atty, att, qkv, B, T, C, NH);
        matmul_forward(a.proj, atty, p.attprojw + (size_t)l * C * C, p.attprojb + (size_t)l * C, N, C, C);
        residual_forward(residual2, residual, a.proj, NC);
        layernorm_forward(ln2, ln2_mean, ln2_rstd, residual2, p.ln2w + (size_t)l * C, p.ln2b + (size_t)l * C, N, C);
        matmul_forward(fch, ln2, p.fcw + (size_t)l * 4 * C * C, p.fcb + (size_t)l * 4 * C, N, C, 4 * C);
        gelu_forward(fch_gelu, fch, 4 * NC);
        matmul_forward(a.proj, fch_gelu, p.fcprojw + (size_t)l * C * 4 * C, p.fcprojb + (size_t)l * C, N, 4 * C, C);
        residual_forward(residual3, residual2, a.proj, NC);
    }
    const float *residual = a.residual3 + (size_t)(L - 1) * NC;
    layernorm_forward(a.lnf, a.lnf_mean, a.lnf_rstd, residual, p.lnfw, p.lnfb, N, C);
    matmul_forward(a.logits, a.lnf, p.wte, NULL, N, C, Vp);
    softmax_ce(a.probs, a.losses, a.logits, m->targets, m->has_targets, N, V, Vp);
}

float gpt2o_fetch_loss(GPT2Omp *m) {
    if (!m->has_targets) { m->mean_loss = -1.0f; return m->mean_loss; }
    int N = m->B * m->T;
    d2h(m, m->losses_host, m->acts.losses, N * sizeof(float));
    float s = 0.0f;
    for (int i = 0; i < N; i++) { s += m->losses_host[i]; }   // mesma ordem da serial
    m->mean_loss = s / N;
    return m->mean_loss;
}

void gpt2o_zero_grad(GPT2Omp *m) {
    // só o LoRA acumula; os gradientes de ativação são sobrescritos camada a camada
    dev_zero(m->lora.grads, m->lora.n_params);
}

void gpt2o_backward(GPT2Omp *m) {
    if (!m->has_targets) {
        fprintf(stderr, "Erro: backward precisa de um forward com targets\n");
        exit(1);
    }
    int B = m->B, T = m->T, N = B * T;
    int C = m->config.channels, L = m->config.num_layers, NH = m->config.num_heads;
    int V = m->config.vocab_size, Vp = m->config.padded_vocab_size;
    size_t NC = (size_t)N * C;
    ParameterTensors p = m->params;
    OmpActs a = m->acts;
    OmpGrads g = m->grads;
    OmpLoRA *lo = &m->lora;

    dev_zero(g.dresidual, NC);
    // logits vira dlogits
    crossentropy_softmax_backward(a.logits, a.probs, m->targets, 1.0f / N, N, V, Vp);
    matmul_backward_input(g.dC, a.logits, p.wte, N, C, Vp);                       // dl_lnf
    layernorm_backward(g.dresidual, g.dC, a.residual3 + (size_t)(L - 1) * NC, p.lnfw,
                       a.lnf_mean, a.lnf_rstd, N, C);

    for (int l = L - 1; l >= 0; l--) {
        const float *residual = l == 0 ? a.encoded : a.residual3 + (size_t)(l - 1) * NC;
        float *ln1 = a.ln1 + (size_t)l * NC;
        float *qkv = a.qkv + (size_t)l * 3 * NC;
        float *att = a.att + (size_t)l * B * NH * T * T;
        float *residual2 = a.residual2 + (size_t)l * NC;
        float *fch = a.fch + (size_t)l * 4 * NC;

        // dresidual = d(residual3) na entrada da iteração
        matmul_backward_input(g.d4C, g.dresidual, p.fcprojw + (size_t)l * C * 4 * C, N, 4 * C, C);
        gelu_backward_inplace(g.d4C, fch, 4 * NC);
        matmul_backward_input(g.dC, g.d4C, p.fcw + (size_t)l * 4 * C * C, N, C, 4 * C);     // dl_ln2
        // dresidual vira d(residual2) = d(residual3) + ln2_backward
        layernorm_backward(g.dresidual, g.dC, residual2, p.ln2w + (size_t)l * C,
                           a.ln2_mean + (size_t)l * N, a.ln2_rstd + (size_t)l * N, N, C);
        matmul_backward_input(g.dC, g.dresidual, p.attprojw + (size_t)l * C * C, N, C, C);   // dl_atty
        attention_backward(g.dqkv, g.datt, g.dC, qkv, att, B, T, C, NH);

        // congelado: na camada 0 o gradiente não precisa descer até ln1
        if (l > 0) { matmul_backward_input(g.dC, g.dqkv, p.qkvw + (size_t)l * 3 * C * C, N, C, 3 * C); }
        if (m->use_lora) {
            lora_backward_dev(l > 0 ? g.dC : NULL, lora_A(lo, lo->grads, l), lora_B(lo, lo->grads, l),
                              lo->dh, g.dqkv, ln1, lo->h + (size_t)l * N * lo->r,
                              lora_A(lo, lo->params, l), lora_B(lo, lo->params, l),
                              lo->scale, N, lo->C, lo->OC, lo->r);
        }
        if (l > 0) {
            // dresidual vira d(residual3 da camada l-1)
            layernorm_backward(g.dresidual, g.dC, residual, p.ln1w + (size_t)l * C,
                               a.ln1_mean + (size_t)l * N, a.ln1_rstd + (size_t)l * N, N, C);
        }
    }
}

void gpt2o_adamw(GPT2Omp *m, float lr, float beta1, float beta2, float eps,
                 float weight_decay, int t) {
    float bc1 = 1.0f - powf(beta1, (float)t);
    float bc2 = 1.0f - powf(beta2, (float)t);
    OmpLoRA *L = &m->lora;
    adamw(L->params, L->grads, L->m, L->v, L->n_params, lr, beta1, beta2, eps, weight_decay, bc1, bc2);
}

void gpt2o_probs_row(GPT2Omp *m, int b, int t, float *host_row) {
    size_t Vp = m->config.padded_vocab_size;
    d2h(m, host_row, m->acts.probs + ((size_t)b * m->T + t) * Vp, Vp * sizeof(float));
}

void gpt2o_download_lora(GPT2Omp *m) {
    d2h(m, m->host.lora.params, m->lora.params, m->lora.n_params * sizeof(float));
}
