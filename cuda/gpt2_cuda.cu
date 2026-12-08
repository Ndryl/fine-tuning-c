// gpt2_cuda.cu — GPT-2 + LoRA na GPU (ver gpt2_cuda.h)
//
// Convenção de layout: tudo row-major como no llm.c. O cuBLAS é column-major,
// então uma matriz row-major (R, Cc) é vista por ele como (Cc, R) com ld = Cc.
// Cada chamada de gemm abaixo traz um comentário com a operação row-major.
#include "gpt2_cuda.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ----------------------------------------------------------------------------
// verificação de erros

#define CUDA_CHECK(x) cuda_check((x), __FILE__, __LINE__)
static void cuda_check(cudaError_t e, const char *file, int line) {
    if (e != cudaSuccess) {
        fprintf(stderr, "[CUDA] %s:%d: %s\n", file, line, cudaGetErrorString(e));
        exit(EXIT_FAILURE);
    }
}
#define CUBLAS_CHECK(x) cublas_check((x), __FILE__, __LINE__)
static void cublas_check(cublasStatus_t s, const char *file, int line) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[cuBLAS] %s:%d: status %d\n", file, line, (int)s);
        exit(EXIT_FAILURE);
    }
}
#define KERNEL_CHECK() CUDA_CHECK(cudaGetLastError())

static inline int ceil_div(size_t a, int b) { return (int)((a + b - 1) / b); }
static const int BLOCK = 256;

// ----------------------------------------------------------------------------
// reduções

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xffffffff, v, o); }
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) { v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o)); }
    return v;
}
// redução no bloco inteiro (blockDim.x múltiplo de 32, <= 1024); todos recebem o resultado
template <bool IS_MAX>
__device__ float block_reduce(float v) {
    __shared__ float sh[32];
    __shared__ float result;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, nw = blockDim.x / 32;
    v = IS_MAX ? warp_max(v) : warp_sum(v);
    if (lane == 0) { sh[warp] = v; }
    __syncthreads();
    if (warp == 0) {
        float x = lane < nw ? sh[lane] : (IS_MAX ? -INFINITY : 0.0f);
        x = IS_MAX ? warp_max(x) : warp_sum(x);
        if (lane == 0) { result = x; }
    }
    __syncthreads();
    return result;
}

// ----------------------------------------------------------------------------
// kernels: forward

// out(N,C) = wte[inp] + wpe[t]
__global__ void encoder_forward_kernel(float *out, const int *inp, const float *wte,
                                       const float *wpe, int N, int T, int C) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)N * C) { return; }
    int n = idx / C, c = idx % C;
    out[idx] = wte[(size_t)inp[n] * C + c] + wpe[(size_t)(n % T) * C + c];
}

// um warp por linha; duas passadas (média, depois variância) como na serial
__global__ void layernorm_forward_kernel(float *out, float *mean, float *rstd,
                                         const float *inp, const float *w, const float *b,
                                         int N, int C) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    if (row >= N) { return; }
    const float *x = inp + (size_t)row * C;
    float s = 0.0f;
    for (int i = lane; i < C; i += 32) { s += x[i]; }
    float m = warp_sum(s) / C;
    float v = 0.0f;
    for (int i = lane; i < C; i += 32) { float d = x[i] - m; v += d * d; }
    v = warp_sum(v) / C;
    float r = 1.0f / sqrtf(v + 1e-5f);
    float *o = out + (size_t)row * C;
    for (int i = lane; i < C; i += 32) { o[i] = (r * (x[i] - m)) * w[i] + b[i]; }
    if (lane == 0) { mean[row] = m; rstd[row] = r; }
}

// out(N,OC) += bias(OC)
__global__ void add_bias_kernel(float *out, const float *bias, int N, int OC) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)N * OC) { return; }
    out[idx] += bias[idx % OC];
}

#define GELU_SCALING_FACTOR 0.7978845608028654f   // sqrt(2/pi)
__global__ void gelu_forward_kernel(float *out, const float *inp, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    float x = inp[i];
    float cube = 0.044715f * x * x * x;
    out[i] = 0.5f * x * (1.0f + tanhf(GELU_SCALING_FACTOR * (x + cube)));
}

__global__ void residual_forward_kernel(float *out, const float *a, const float *b, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { out[i] = a[i] + b[i]; }
}

// qkv (B,T,3,NH,hs) -> q, k, v (B,NH,T,hs)
__global__ void permute_kernel(float *q, float *k, float *v, const float *qkv,
                               int B, int T, int NH, int hs) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)B * NH * T * hs) { return; }
    int i = idx % hs;
    int t = (idx / hs) % T;
    int h = (idx / ((size_t)hs * T)) % NH;
    int b = idx / ((size_t)hs * T * NH);
    int C = NH * hs;
    size_t src = ((size_t)b * T + t) * 3 * C + (size_t)h * hs + i;
    q[idx] = qkv[src];
    k[idx] = qkv[src + C];
    v[idx] = qkv[src + 2 * C];
}

// vacc (B,NH,T,hs) -> out (B,T,C)
__global__ void unpermute_kernel(float *out, const float *vacc, int B, int T, int NH, int hs) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)B * NH * T * hs) { return; }
    int i = idx % hs;
    int t = (idx / hs) % T;
    int h = (idx / ((size_t)hs * T)) % NH;
    int b = idx / ((size_t)hs * T * NH);
    out[((size_t)b * T + t) * NH * hs + (size_t)h * hs + i] = vacc[idx];
}

// softmax causal por linha (b,h,t): att[t2] = softmax(preatt[0..t]), 0 para t2 > t.
// preatt já vem multiplicado por 1/sqrt(hs) (alpha do gemm). Um warp por linha.
__global__ void softmax_causal_kernel(float *att, const float *preatt, int rows, int T) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    if (row >= rows) { return; }
    int t = row % T;
    const float *x = preatt + (size_t)row * T;
    float *y = att + (size_t)row * T;
    float mx = -INFINITY;
    for (int t2 = lane; t2 <= t; t2 += 32) { mx = fmaxf(mx, x[t2]); }
    mx = warp_max(mx);
    float s = 0.0f;
    for (int t2 = lane; t2 <= t; t2 += 32) { float e = expf(x[t2] - mx); y[t2] = e; s += e; }
    s = warp_sum(s);
    float inv = s == 0.0f ? 0.0f : 1.0f / s;
    for (int t2 = lane; t2 < T; t2 += 32) { y[t2] = t2 <= t ? y[t2] * inv : 0.0f; }
}

// softmax do vocabulário + cross-entropy (targets pode ser NULL). Um bloco por linha.
__global__ void softmax_ce_kernel(float *probs, float *losses, const float *logits,
                                  const int *targets, int V, int Vp) {
    int row = blockIdx.x;
    const float *x = logits + (size_t)row * Vp;
    float *p = probs + (size_t)row * Vp;
    float mx = -INFINITY;
    for (int i = threadIdx.x; i < V; i += blockDim.x) { mx = fmaxf(mx, x[i]); }
    mx = block_reduce<true>(mx);
    float s = 0.0f;
    for (int i = threadIdx.x; i < V; i += blockDim.x) { float e = expf(x[i] - mx); p[i] = e; s += e; }
    s = block_reduce<false>(s);
    for (int i = threadIdx.x; i < Vp; i += blockDim.x) { p[i] = i < V ? p[i] / s : 0.0f; }
    if (targets != NULL) {
        __syncthreads();
        if (threadIdx.x == 0) { losses[row] = -logf(p[targets[row]]); }
    }
}

// ----------------------------------------------------------------------------
// kernels: backward

// dlogits (in-place sobre logits) = (probs - 1[i == target]) * dloss; padding = 0
__global__ void crossentropy_softmax_backward_kernel(float *dlogits, const float *probs,
                                                     const int *targets, float dloss,
                                                     int N, int V, int Vp) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)N * Vp) { return; }
    int row = idx / Vp, i = idx % Vp;
    if (i < V) {
        float ind = i == targets[row] ? 1.0f : 0.0f;
        dlogits[idx] = (probs[idx] - ind) * dloss;
    } else {
        dlogits[idx] = 0.0f;
    }
}

// dinp += layernorm_backward(dout) — só gradiente da entrada; um warp por linha
__global__ void layernorm_backward_kernel(float *dinp, const float *dout, const float *inp,
                                          const float *w, const float *mean, const float *rstd,
                                          int N, int C) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    if (row >= N) { return; }
    const float *dy = dout + (size_t)row * C;
    const float *x = inp + (size_t)row * C;
    float *dx = dinp + (size_t)row * C;
    float m = mean[row], r = rstd[row];
    float dmean = 0.0f, dnorm_mean = 0.0f;
    for (int i = lane; i < C; i += 32) {
        float norm = (x[i] - m) * r;
        float dn = w[i] * dy[i];
        dmean += dn;
        dnorm_mean += dn * norm;
    }
    dmean = warp_sum(dmean) / C;
    dnorm_mean = warp_sum(dnorm_mean) / C;
    for (int i = lane; i < C; i += 32) {
        float norm = (x[i] - m) * r;
        float dn = w[i] * dy[i];
        dx[i] += (dn - dmean - norm * dnorm_mean) * r;
    }
}

// d = gelu'(inp) * d  (in-place: dl_fch_gelu -> dl_fch)
__global__ void gelu_backward_inplace_kernel(float *d, const float *inp, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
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

// datt -> dpreatt in-place: dpre[t3] = att[t3] * (datt[t3] - sum_t2 att[t2] datt[t2])
__global__ void softmax_causal_backward_kernel(float *datt, const float *att, int rows, int T) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    if (row >= rows) { return; }
    int t = row % T;
    float *d = datt + (size_t)row * T;
    const float *a = att + (size_t)row * T;
    float s = 0.0f;
    for (int t2 = lane; t2 <= t; t2 += 32) { s += a[t2] * d[t2]; }
    s = warp_sum(s);
    for (int t3 = lane; t3 < T; t3 += 32) { d[t3] = t3 <= t ? a[t3] * (d[t3] - s) : 0.0f; }
}

// datty (B,T,C) -> dvacc (B,NH,T,hs)
__global__ void unpermute_backward_kernel(float *dvacc, const float *datty,
                                          int B, int T, int NH, int hs) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)B * NH * T * hs) { return; }
    int i = idx % hs;
    int t = (idx / hs) % T;
    int h = (idx / ((size_t)hs * T)) % NH;
    int b = idx / ((size_t)hs * T * NH);
    dvacc[idx] = datty[((size_t)b * T + t) * NH * hs + (size_t)h * hs + i];
}

// dq, dk, dv (B,NH,T,hs) -> dqkv (B,T,3,NH,hs)
__global__ void permute_backward_kernel(float *dqkv, const float *dq, const float *dk,
                                        const float *dv, int B, int T, int NH, int hs) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)B * NH * T * hs) { return; }
    int i = idx % hs;
    int t = (idx / hs) % T;
    int h = (idx / ((size_t)hs * T)) % NH;
    int b = idx / ((size_t)hs * T * NH);
    int C = NH * hs;
    size_t dst = ((size_t)b * T + t) * 3 * C + (size_t)h * hs + i;
    dqkv[dst] = dq[idx];
    dqkv[dst + C] = dk[idx];
    dqkv[dst + 2 * C] = dv[idx];
}

// AdamW igual a lora_adamw (comum/lora.c)
__global__ void adamw_kernel(float *params, const float *grads, float *m, float *v, size_t n,
                             float lr, float beta1, float beta2, float eps, float wd,
                             float bc1, float bc2) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    float g = grads[i];
    float mi = beta1 * m[i] + (1.0f - beta1) * g;
    float vi = beta2 * v[i] + (1.0f - beta2) * g * g;
    m[i] = mi;
    v[i] = vi;
    float mhat = mi / bc1;
    float vhat = vi / bc2;
    params[i] -= lr * (mhat / (sqrtf(vhat) + eps) + wd * params[i]);
}

// ----------------------------------------------------------------------------
// camadas (host): cada uma enfileira kernels / gemms no stream padrão

static const float ONE = 1.0f, ZERO = 0.0f;

// out(N,OC) = inp(N,C) · W(OC,C)^T + bias
static void matmul_forward(GPT2Cuda *m, float *out, const float *inp, const float *W,
                           const float *bias, int N, int C, int OC) {
    CUBLAS_CHECK(cublasSgemm(m->cublas, CUBLAS_OP_T, CUBLAS_OP_N, OC, N, C,
                             &ONE, W, C, inp, C, &ZERO, out, OC));
    if (bias != NULL) {
        add_bias_kernel<<<ceil_div((size_t)N * OC, BLOCK), BLOCK>>>(out, bias, N, OC);
        KERNEL_CHECK();
    }
}

// dinp(N,C) = dout(N,OC) · W(OC,C)   (sobrescreve: os buffers de rascunho não acumulam)
static void matmul_backward_input(GPT2Cuda *m, float *dinp, const float *dout, const float *W,
                                  int N, int C, int OC) {
    CUBLAS_CHECK(cublasSgemm(m->cublas, CUBLAS_OP_N, CUBLAS_OP_N, C, N, OC,
                             &ONE, W, C, dout, OC, &ZERO, dinp, C));
}

static void layernorm_forward(float *out, float *mean, float *rstd, const float *inp,
                              const float *w, const float *b, int N, int C) {
    layernorm_forward_kernel<<<ceil_div((size_t)N * 32, BLOCK), BLOCK>>>(out, mean, rstd, inp, w, b, N, C);
    KERNEL_CHECK();
}

static void layernorm_backward(float *dinp, const float *dout, const float *inp, const float *w,
                               const float *mean, const float *rstd, int N, int C) {
    layernorm_backward_kernel<<<ceil_div((size_t)N * 32, BLOCK), BLOCK>>>(dinp, dout, inp, w, mean, rstd, N, C);
    KERNEL_CHECK();
}

// batched gemm column-major sobre B*NH cabeças
static void gemm_batched(GPT2Cuda *m, cublasOperation_t ta, cublasOperation_t tb,
                         int M, int N, int K, float alpha,
                         const float *A, int lda, long long sA,
                         const float *Bm, int ldb, long long sB,
                         float *Cm, int ldc, long long sC, int batch) {
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasSgemmStridedBatched(m->cublas, ta, tb, M, N, K, &alpha, A, lda, sA,
                                           Bm, ldb, sB, &beta, Cm, ldc, sC, batch));
}

// out (B,T,C) e att (B,NH,T,T) a partir de qkv (B,T,3C)
static void attention_forward(GPT2Cuda *m, float *out, float *att, const float *qkv) {
    int B = m->B, T = m->T, C = m->config.channels, NH = m->config.num_heads, hs = C / NH;
    size_t NC = (size_t)B * T * C;
    float *q = m->acts.qkvr, *k = q + NC, *v = k + NC;
    float scale = 1.0f / sqrtf((float)hs);
    permute_kernel<<<ceil_div(NC, BLOCK), BLOCK>>>(q, k, v, qkv, B, T, NH, hs);
    KERNEL_CHECK();
    // preatt[t][t2] = scale * q[t]·k[t2]
    gemm_batched(m, CUBLAS_OP_T, CUBLAS_OP_N, T, T, hs, scale,
                 k, hs, (long long)T * hs, q, hs, (long long)T * hs,
                 m->acts.preatt, T, (long long)T * T, B * NH);
    int rows = B * NH * T;
    softmax_causal_kernel<<<ceil_div((size_t)rows * 32, BLOCK), BLOCK>>>(att, m->acts.preatt, rows, T);
    KERNEL_CHECK();
    // vacc[t] = sum_t2 att[t][t2] v[t2]
    gemm_batched(m, CUBLAS_OP_N, CUBLAS_OP_N, hs, T, T, 1.0f,
                 v, hs, (long long)T * hs, att, T, (long long)T * T,
                 m->acts.vacc, hs, (long long)T * hs, B * NH);
    unpermute_kernel<<<ceil_div(NC, BLOCK), BLOCK>>>(out, m->acts.vacc, B, T, NH, hs);
    KERNEL_CHECK();
}

// dqkv (B,T,3C) a partir de datty (B,T,C); usa qkv e att guardados no forward
static void attention_backward(GPT2Cuda *m, float *dqkv, const float *datty,
                               const float *qkv, const float *att) {
    int B = m->B, T = m->T, C = m->config.channels, NH = m->config.num_heads, hs = C / NH;
    size_t NC = (size_t)B * T * C;
    long long sTh = (long long)T * hs, sTT = (long long)T * T;
    float *q = m->acts.qkvr, *k = q + NC, *v = k + NC;
    float *dq = m->grads.dqkvr, *dk = dq + NC, *dv = dk + NC;
    float *dvacc = m->grads.dvacc, *datt = m->grads.datt;
    float scale = 1.0f / sqrtf((float)hs);
    int nb = B * NH;

    permute_kernel<<<ceil_div(NC, BLOCK), BLOCK>>>(q, k, v, qkv, B, T, NH, hs);
    KERNEL_CHECK();
    unpermute_backward_kernel<<<ceil_div(NC, BLOCK), BLOCK>>>(dvacc, datty, B, T, NH, hs);
    KERNEL_CHECK();
    // datt[t][t2] = dvacc[t]·v[t2]
    gemm_batched(m, CUBLAS_OP_T, CUBLAS_OP_N, T, T, hs, 1.0f, v, hs, sTh, dvacc, hs, sTh, datt, T, sTT, nb);
    // dv[t2] = sum_t att[t][t2] dvacc[t]
    gemm_batched(m, CUBLAS_OP_N, CUBLAS_OP_T, hs, T, T, 1.0f, dvacc, hs, sTh, att, T, sTT, dv, hs, sTh, nb);
    int rows = B * NH * T;
    softmax_causal_backward_kernel<<<ceil_div((size_t)rows * 32, BLOCK), BLOCK>>>(datt, att, rows, T);
    KERNEL_CHECK();
    // dq[t] = scale * sum_t2 dpre[t][t2] k[t2]
    gemm_batched(m, CUBLAS_OP_N, CUBLAS_OP_N, hs, T, T, scale, k, hs, sTh, datt, T, sTT, dq, hs, sTh, nb);
    // dk[t2] = scale * sum_t dpre[t][t2] q[t]
    gemm_batched(m, CUBLAS_OP_N, CUBLAS_OP_T, hs, T, T, scale, q, hs, sTh, datt, T, sTT, dk, hs, sTh, nb);
    permute_backward_kernel<<<ceil_div(NC, BLOCK), BLOCK>>>(dqkv, dq, dk, dv, B, T, NH, hs);
    KERNEL_CHECK();
}

// ---------------------------------------------------------------- LoRA na GPU
static float *lora_A(DevLoRA *L, float *base, int l) { return base + L->per_layer * l; }
static float *lora_B(DevLoRA *L, float *base, int l) { return base + L->per_layer * l + (size_t)L->r * L->C; }

// h = inp·A^T (N,r);  out += s · h·B^T (N,OC)
static void lora_forward_gpu(GPT2Cuda *m, int l, float *out, const float *inp) {
    DevLoRA *L = &m->lora;
    int N = m->B * m->T, C = L->C, OC = L->OC, r = L->r;
    float *A = lora_A(L, L->params, l), *Bw = lora_B(L, L->params, l);
    float *h = L->h + (size_t)l * N * r;
    CUBLAS_CHECK(cublasSgemm(m->cublas, CUBLAS_OP_T, CUBLAS_OP_N, r, N, C,
                             &ONE, A, C, inp, C, &ZERO, h, r));
    CUBLAS_CHECK(cublasSgemm(m->cublas, CUBLAS_OP_T, CUBLAS_OP_N, OC, N, r,
                             &L->scale, Bw, r, h, r, &ONE, out, OC));
}

// dh = s·dout·B;  dB += s·dout^T·h;  dA += dh^T·inp;  dinp += dh·A (se dinp != NULL)
static void lora_backward_gpu(GPT2Cuda *m, int l, float *dinp, const float *dout, const float *inp) {
    DevLoRA *L = &m->lora;
    int N = m->B * m->T, C = L->C, OC = L->OC, r = L->r;
    float *A = lora_A(L, L->params, l), *Bw = lora_B(L, L->params, l);
    float *dA = lora_A(L, L->grads, l), *dB = lora_B(L, L->grads, l);
    float *h = L->h + (size_t)l * N * r, *dh = L->dh;
    CUBLAS_CHECK(cublasSgemm(m->cublas, CUBLAS_OP_N, CUBLAS_OP_N, r, N, OC,
                             &L->scale, Bw, r, dout, OC, &ZERO, dh, r));
    CUBLAS_CHECK(cublasSgemm(m->cublas, CUBLAS_OP_N, CUBLAS_OP_T, r, OC, N,
                             &L->scale, h, r, dout, OC, &ONE, dB, r));
    CUBLAS_CHECK(cublasSgemm(m->cublas, CUBLAS_OP_N, CUBLAS_OP_T, C, r, N,
                             &ONE, inp, C, dh, r, &ONE, dA, C));
    if (dinp != NULL) {
        CUBLAS_CHECK(cublasSgemm(m->cublas, CUBLAS_OP_N, CUBLAS_OP_N, C, N, r,
                                 &ONE, A, C, dh, r, &ONE, dinp, C));
    }
}

// ----------------------------------------------------------------------------
// alocação: um cudaMalloc por grupo, fatiado em tensores

static float *dev_alloc_carve(float ***ptrs, const size_t *sizes, int n, size_t *total_out) {
    size_t total = 0;
    for (int i = 0; i < n; i++) { total += sizes[i]; }
    float *mem;
    CUDA_CHECK(cudaMalloc(&mem, total * sizeof(float)));
    float *it = mem;
    for (int i = 0; i < n; i++) { *ptrs[i] = it; it += sizes[i]; }
    if (total_out) { *total_out = total; }
    return mem;
}

void gpt2c_init(GPT2Cuda *m, const char *checkpoint, int B, int T, int rank, float alpha,
                unsigned long long seed) {
    memset(m, 0, sizeof(*m));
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

    // pesos: mesmo layout contíguo da CPU -> um único memcpy
    CUDA_CHECK(cudaMalloc(&m->params_memory, m->host.num_parameters * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(m->params_memory, m->host.params_memory,
                          m->host.num_parameters * sizeof(float), cudaMemcpyHostToDevice));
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
    // os pesos ficam só na GPU daqui em diante
    free(m->host.params_memory);
    m->host.params_memory = NULL;

    // ativações
    {
        DevActs *a = &m->acts;
        float **p[] = { &a->encoded, &a->ln1, &a->ln1_mean, &a->ln1_rstd, &a->qkv, &a->atty,
                        &a->att, &a->residual2, &a->ln2, &a->ln2_mean, &a->ln2_rstd, &a->fch,
                        &a->fch_gelu, &a->residual3, &a->lnf, &a->lnf_mean, &a->lnf_rstd,
                        &a->logits, &a->probs, &a->losses, &a->proj, &a->preatt, &a->qkvr,
                        &a->vacc };
        size_t s[] = { N * C, L * N * C, L * N, L * N, L * N * 3 * C, L * N * C,
                       L * B * NH * T * T, L * N * C, L * N * C, L * N, L * N, L * N * 4 * C,
                       L * N * 4 * C, L * N * C, N * C, N, N,
                       N * Vp, N * Vp, N, N * C, B * NH * T * T, 3 * N * C,
                       N * C };
        m->acts_memory = dev_alloc_carve(p, s, (int)(sizeof(s) / sizeof(s[0])), NULL);
    }
    // gradientes de ativação (rascunho de uma camada)
    {
        DevGrads *g = &m->grads;
        float **p[] = { &g->dresidual, &g->dC, &g->d4C, &g->dqkv, &g->datt, &g->dqkvr, &g->dvacc };
        size_t s[] = { N * C, N * C, N * 4 * C, N * 3 * C, B * NH * T * T, 3 * N * C, N * C };
        m->grads_memory = dev_alloc_carve(p, s, (int)(sizeof(s) / sizeof(s[0])), NULL);
    }
    // LoRA
    {
        DevLoRA *dl = &m->lora;
        LoRAModel *hl = &m->host.lora;
        dl->n_layers = (int)L; dl->C = (int)C; dl->OC = (int)(3 * C); dl->r = rank;
        dl->scale = hl->layers[0].scale;
        dl->n_params = hl->n_params;
        dl->per_layer = (size_t)rank * C + (size_t)(3 * C) * rank;
        size_t P = dl->n_params;
        CUDA_CHECK(cudaMalloc(&dl->params, P * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dl->grads, P * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dl->m, P * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dl->v, P * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dl->h, L * N * rank * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dl->dh, N * rank * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dl->params, hl->params, P * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(dl->grads, 0, P * sizeof(float)));
        CUDA_CHECK(cudaMemset(dl->m, 0, P * sizeof(float)));
        CUDA_CHECK(cudaMemset(dl->v, 0, P * sizeof(float)));
    }
    CUDA_CHECK(cudaMalloc(&m->inputs, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&m->targets, N * sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&m->losses_host, N * sizeof(float)));

    CUBLAS_CHECK(cublasCreate(&m->cublas));
#ifdef USE_TF32
    // TF32 nos tensor cores (Ampere+): bem mais rápido, ~10 bits de mantissa nos gemms
    CUBLAS_CHECK(cublasSetMathMode(m->cublas, CUBLAS_TF32_TENSOR_OP_MATH));
#endif
}

void gpt2c_free(GPT2Cuda *m) {
    cublasDestroy(m->cublas);
    cudaFree(m->params_memory);
    cudaFree(m->acts_memory);
    cudaFree(m->grads_memory);
    cudaFree(m->lora.params); cudaFree(m->lora.grads);
    cudaFree(m->lora.m); cudaFree(m->lora.v);
    cudaFree(m->lora.h); cudaFree(m->lora.dh);
    cudaFree(m->inputs); cudaFree(m->targets);
    cudaFreeHost(m->losses_host);
    gpt2_free(&m->host);
}

// ----------------------------------------------------------------------------
// passo de treino

void gpt2c_sync(void) { CUDA_CHECK(cudaDeviceSynchronize()); }

void gpt2c_upload(GPT2Cuda *m, const int *inputs, const int *targets) {
    int N = m->B * m->T, V = m->config.vocab_size;
    for (int i = 0; i < N; i++) {
        assert(0 <= inputs[i] && inputs[i] < V);
        if (targets != NULL) { assert(0 <= targets[i] && targets[i] < V); }
    }
    CUDA_CHECK(cudaMemcpy(m->inputs, inputs, N * sizeof(int), cudaMemcpyHostToDevice));
    if (targets != NULL) {
        CUDA_CHECK(cudaMemcpy(m->targets, targets, N * sizeof(int), cudaMemcpyHostToDevice));
    }
    m->has_targets = targets != NULL;
}

void gpt2c_forward(GPT2Cuda *m) {
    int B = m->B, T = m->T, N = B * T;
    int C = m->config.channels, L = m->config.num_layers, NH = m->config.num_heads;
    int V = m->config.vocab_size, Vp = m->config.padded_vocab_size;
    size_t NC = (size_t)N * C;
    ParameterTensors p = m->params;
    DevActs a = m->acts;

    encoder_forward_kernel<<<ceil_div(NC, BLOCK), BLOCK>>>(a.encoded, m->inputs, p.wte, p.wpe, N, T, C);
    KERNEL_CHECK();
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
        matmul_forward(m, qkv, ln1, p.qkvw + (size_t)l * 3 * C * C, p.qkvb + (size_t)l * 3 * C, N, C, 3 * C);
        if (m->use_lora) { lora_forward_gpu(m, l, qkv, ln1); }
        attention_forward(m, atty, att, qkv);
        matmul_forward(m, a.proj, atty, p.attprojw + (size_t)l * C * C, p.attprojb + (size_t)l * C, N, C, C);
        residual_forward_kernel<<<ceil_div(NC, BLOCK), BLOCK>>>(residual2, residual, a.proj, NC);
        KERNEL_CHECK();
        layernorm_forward(ln2, ln2_mean, ln2_rstd, residual2, p.ln2w + (size_t)l * C, p.ln2b + (size_t)l * C, N, C);
        matmul_forward(m, fch, ln2, p.fcw + (size_t)l * 4 * C * C, p.fcb + (size_t)l * 4 * C, N, C, 4 * C);
        gelu_forward_kernel<<<ceil_div(4 * NC, BLOCK), BLOCK>>>(fch_gelu, fch, 4 * NC);
        KERNEL_CHECK();
        matmul_forward(m, a.proj, fch_gelu, p.fcprojw + (size_t)l * C * 4 * C, p.fcprojb + (size_t)l * C, N, 4 * C, C);
        residual_forward_kernel<<<ceil_div(NC, BLOCK), BLOCK>>>(residual3, residual2, a.proj, NC);
        KERNEL_CHECK();
    }
    const float *residual = a.residual3 + (size_t)(L - 1) * NC;
    layernorm_forward(a.lnf, a.lnf_mean, a.lnf_rstd, residual, p.lnfw, p.lnfb, N, C);
    matmul_forward(m, a.logits, a.lnf, p.wte, NULL, N, C, Vp);
    softmax_ce_kernel<<<N, 512>>>(a.probs, a.losses, a.logits,
                                  m->has_targets ? m->targets : NULL, V, Vp);
    KERNEL_CHECK();
}

float gpt2c_fetch_loss(GPT2Cuda *m) {
    if (!m->has_targets) { m->mean_loss = -1.0f; return m->mean_loss; }
    int N = m->B * m->T;
    CUDA_CHECK(cudaMemcpy(m->losses_host, m->acts.losses, N * sizeof(float), cudaMemcpyDeviceToHost));
    float s = 0.0f;
    for (int i = 0; i < N; i++) { s += m->losses_host[i]; }   // mesma ordem da serial
    m->mean_loss = s / N;
    return m->mean_loss;
}

void gpt2c_zero_grad(GPT2Cuda *m) {
    // só o LoRA acumula; os gradientes de ativação são sobrescritos camada a camada
    CUDA_CHECK(cudaMemsetAsync(m->lora.grads, 0, m->lora.n_params * sizeof(float)));
}

void gpt2c_backward(GPT2Cuda *m) {
    if (!m->has_targets) {
        fprintf(stderr, "Erro: backward precisa de um forward com targets\n");
        exit(1);
    }
    int B = m->B, T = m->T, N = B * T;
    int C = m->config.channels, L = m->config.num_layers, NH = m->config.num_heads;
    int V = m->config.vocab_size, Vp = m->config.padded_vocab_size;
    size_t NC = (size_t)N * C;
    ParameterTensors p = m->params;
    DevActs a = m->acts;
    DevGrads g = m->grads;

    CUDA_CHECK(cudaMemsetAsync(g.dresidual, 0, NC * sizeof(float)));
    // logits vira dlogits
    crossentropy_softmax_backward_kernel<<<ceil_div((size_t)N * Vp, BLOCK), BLOCK>>>(
        a.logits, a.probs, m->targets, 1.0f / N, N, V, Vp);
    KERNEL_CHECK();
    matmul_backward_input(m, g.dC, a.logits, p.wte, N, C, Vp);                    // dl_lnf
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
        matmul_backward_input(m, g.d4C, g.dresidual, p.fcprojw + (size_t)l * C * 4 * C, N, 4 * C, C);
        gelu_backward_inplace_kernel<<<ceil_div(4 * NC, BLOCK), BLOCK>>>(g.d4C, fch, 4 * NC);
        KERNEL_CHECK();
        matmul_backward_input(m, g.dC, g.d4C, p.fcw + (size_t)l * 4 * C * C, N, C, 4 * C);   // dl_ln2
        // dresidual vira d(residual2) = d(residual3) + ln2_backward
        layernorm_backward(g.dresidual, g.dC, residual2, p.ln2w + (size_t)l * C,
                           a.ln2_mean + (size_t)l * N, a.ln2_rstd + (size_t)l * N, N, C);
        matmul_backward_input(m, g.dC, g.dresidual, p.attprojw + (size_t)l * C * C, N, C, C); // dl_atty
        attention_backward(m, g.dqkv, g.dC, qkv, att);

        // congelado: na camada 0 o gradiente não precisa descer até ln1
        if (l > 0) { matmul_backward_input(m, g.dC, g.dqkv, p.qkvw + (size_t)l * 3 * C * C, N, C, 3 * C); }
        if (m->use_lora) { lora_backward_gpu(m, l, l > 0 ? g.dC : NULL, g.dqkv, ln1); }
        if (l > 0) {
            // dresidual vira d(residual3 da camada l-1)
            layernorm_backward(g.dresidual, g.dC, residual, p.ln1w + (size_t)l * C,
                               a.ln1_mean + (size_t)l * N, a.ln1_rstd + (size_t)l * N, N, C);
        }
    }
}

void gpt2c_adamw(GPT2Cuda *m, float lr, float beta1, float beta2, float eps,
                 float weight_decay, int t) {
    float bc1 = 1.0f - powf(beta1, (float)t);
    float bc2 = 1.0f - powf(beta2, (float)t);
    DevLoRA *L = &m->lora;
    adamw_kernel<<<ceil_div(L->n_params, BLOCK), BLOCK>>>(L->params, L->grads, L->m, L->v, L->n_params,
                                                          lr, beta1, beta2, eps, weight_decay, bc1, bc2);
    KERNEL_CHECK();
}

void gpt2c_probs_row(GPT2Cuda *m, int b, int t, float *host_row) {
    size_t Vp = m->config.padded_vocab_size;
    CUDA_CHECK(cudaMemcpy(host_row, m->acts.probs + ((size_t)b * m->T + t) * Vp,
                          Vp * sizeof(float), cudaMemcpyDeviceToHost));
}

void gpt2c_download_lora(GPT2Cuda *m) {
    CUDA_CHECK(cudaMemcpy(m->host.lora.params, m->lora.params, m->lora.n_params * sizeof(float),
                          cudaMemcpyDeviceToHost));
}
