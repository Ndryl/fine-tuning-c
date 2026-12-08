// gpt2_cuda.h — GPT-2 + LoRA (pesos congelados) inteiramente na GPU
//
// Mesma matemática de comum/gpt2_lora.c; o que muda é ONDE roda:
//  - pesos, ativações, gradientes de ativação e o LoRA (params/grads/m/v)
//    ficam na memória da GPU durante todo o treino; por passo só trafegam
//    inputs/targets (H2D, B*T ints cada) e as losses (D2H, B*T floats);
//  - matmuls (camadas lineares, LoRA, atenção) via cuBLAS; o resto
//    (layernorm, GeLU, softmax, cross-entropy, AdamW...) em kernels próprios;
//  - o carregamento do checkpoint e a inicialização do LoRA reaproveitam o
//    código da CPU (gpt2_build_from_checkpoint / lora_init), então o ponto de
//    partida é bit a bit o mesmo da versão serial;
//  - gradientes de ativação: em vez de um buffer por camada (como na serial),
//    só um conjunto de rascunho reutilizado em todas as camadas.
#ifndef GPT2_CUDA_H
#define GPT2_CUDA_H

#include <cublas_v2.h>
#include <cuda_runtime.h>

extern "C" {
#include "gpt2_lora.h"
#include "lora.h"
}

typedef struct {
    // ativações guardadas para o backward: (L, ...) por camada
    float *encoded;   // (B,T,C)
    float *ln1;       // (L,B,T,C)
    float *ln1_mean, *ln1_rstd;   // (L,B,T)
    float *qkv;       // (L,B,T,3C)
    float *atty;      // (L,B,T,C)
    float *att;       // (L,B,NH,T,T)
    float *residual2; // (L,B,T,C)
    float *ln2;       // (L,B,T,C)
    float *ln2_mean, *ln2_rstd;   // (L,B,T)
    float *fch;       // (L,B,T,4C)
    float *fch_gelu;  // (L,B,T,4C)
    float *residual3; // (L,B,T,C)
    float *lnf;       // (B,T,C)
    float *lnf_mean, *lnf_rstd;   // (B,T)
    float *logits;    // (B,T,Vp)  no backward vira dlogits (in-place)
    float *probs;     // (B,T,Vp)
    float *losses;    // (B,T)
    // rascunho (não precisa ser guardado por camada)
    float *proj;      // (B,T,C)   saída de attproj / fcproj antes do residual
    float *preatt;    // (B,NH,T,T)
    float *qkvr;      // 3*(B,NH,T,hs)  q, k, v permutados
    float *vacc;      // (B,NH,T,hs)
} DevActs;

typedef struct {
    float *dresidual; // (B,T,C)   gradiente do fluxo residual (acumulado in-place)
    float *dC;        // (B,T,C)   dl_lnf / dl_ln2 / dl_atty / dl_ln1
    float *d4C;       // (B,T,4C)  dl_fch_gelu -> dl_fch (in-place)
    float *dqkv;      // (B,T,3C)
    float *datt;      // (B,NH,T,T) datt -> dpreatt (in-place)
    float *dqkvr;     // 3*(B,NH,T,hs)
    float *dvacc;     // (B,NH,T,hs)
} DevGrads;

typedef struct {
    int n_layers, C, OC, r;
    float scale;
    size_t n_params, per_layer;
    float *params, *grads, *m, *v; // mesmo layout de LoRAModel (A_l, B_l, A_{l+1}, ...)
    float *h;                      // (L, N, r)
    float *dh;                     // (N, r)
} DevLoRA;

typedef struct {
    GPT2 host;          // config, pesos na CPU (usados só na carga) e o LoRAModel da CPU
    GPT2Config config;
    int B, T;
    ParameterTensors params;   // ponteiros para a GPU
    float *params_memory;
    DevActs acts;
    float *acts_memory;
    DevGrads grads;
    float *grads_memory;
    DevLoRA lora;
    int *inputs, *targets;     // GPU
    int has_targets;
    float *losses_host;        // (B,T) pinned
    int use_lora;
    float mean_loss;
    cublasHandle_t cublas;
} GPT2Cuda;

// carrega o checkpoint (CPU), cria o LoRA (CPU, mesma semente da serial)
// e sobe tudo para a GPU
void gpt2c_init(GPT2Cuda *m, const char *checkpoint, int B, int T, int rank, float alpha,
                unsigned long long seed);
void gpt2c_free(GPT2Cuda *m);

// H2D de inputs/targets (targets pode ser NULL)
void gpt2c_upload(GPT2Cuda *m, const int *inputs, const int *targets);
// forward assíncrono (não lê a loss de volta)
void gpt2c_forward(GPT2Cuda *m);
// D2H das losses e média na CPU (mesma ordem de soma da serial); sincroniza
float gpt2c_fetch_loss(GPT2Cuda *m);
void gpt2c_zero_grad(GPT2Cuda *m);
void gpt2c_backward(GPT2Cuda *m);
void gpt2c_adamw(GPT2Cuda *m, float lr, float beta1, float beta2, float eps,
                 float weight_decay, int t);
// copia a linha (b, t) de probs para host_row (Vp floats); sincroniza
void gpt2c_probs_row(GPT2Cuda *m, int b, int t, float *host_row);
// traz os parâmetros LoRA para m->host.lora (para lora_save)
void gpt2c_download_lora(GPT2Cuda *m);
void gpt2c_sync(void);

#endif
