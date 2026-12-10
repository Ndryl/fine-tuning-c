// gpt2_omp.h — GPT-2 + LoRA (pesos congelados) inteiramente na GPU, com OpenMP target
//
// Mesma organização da versão CUDA (cuda/gpt2_cuda.h), trocando CUDA por OpenMP:
//  - pesos, ativações, gradientes de ativação e o LoRA (params/grads/m/v)
//    ficam na memória da GPU durante todo o treino (omp_target_alloc); por passo
//    só trafegam inputs/targets (H2D, B*T ints cada) e as losses (D2H, B*T floats);
//  - cada camada é uma (ou poucas) região "target teams distribute parallel for";
//    as matmuls também são laços OpenMP (sem cuBLAS), então esta versão mede o
//    que o OpenMP sozinho consegue tirar da GPU;
//  - o carregamento do checkpoint e a inicialização do LoRA reaproveitam o
//    código da CPU (gpt2_build_from_checkpoint / lora_init), então o ponto de
//    partida é bit a bit o mesmo da versão serial;
//  - gradientes de ativação: em vez de um buffer por camada (como na serial),
//    só um conjunto de rascunho reutilizado em todas as camadas.
// As regiões target são síncronas (sem nowait): quando a função volta, a GPU terminou.
// Sem GPU (ou compilado sem offload) o OpenMP roda as mesmas regiões na CPU,
// o que permite testar a corretude numa máquina comum.
#ifndef GPT2_OMP_H
#define GPT2_OMP_H

#include <stddef.h>

#include "gpt2_lora.h"
#include "lora.h"

// todos os ponteiros abaixo são endereços da GPU (omp_target_alloc)
typedef struct {
    // ativações guardadas para o backward: (L, ...) por camada
    float *encoded;   // (B,T,C)
    float *ln1;       // (L,B,T,C)
    float *ln1_mean, *ln1_rstd;   // (L,B,T)
    float *qkv;       // (L,B,T,3C)
    float *atty;      // (L,B,T,C)
    float *att;       // (L,B,NH,T,T)  pré-atenção e softmax no mesmo buffer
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
    float *proj;      // (B,T,C)   rascunho: saída de attproj / fcproj antes do residual
} OmpActs;

typedef struct {
    float *dresidual; // (B,T,C)   gradiente do fluxo residual (acumulado in-place)
    float *dC;        // (B,T,C)   dl_lnf / dl_ln2 / dl_atty / dl_ln1
    float *d4C;       // (B,T,4C)  dl_fch_gelu -> dl_fch (in-place)
    float *dqkv;      // (B,T,3C)
    float *datt;      // (B,NH,T,T) datt -> dpreatt (in-place)
} OmpGrads;

typedef struct {
    int n_layers, C, OC, r;
    float scale;
    size_t n_params, per_layer;
    float *params, *grads, *m, *v; // mesmo layout de LoRAModel (A_l, B_l, A_{l+1}, ...)
    float *h;                      // (L, N, r)
    float *dh;                     // (N, r)
} OmpLoRA;

typedef struct {
    GPT2 host;          // config, pesos na CPU (usados só na carga) e o LoRAModel da CPU
    GPT2Config config;
    int B, T;
    int dev, host_dev;  // nº do dispositivo OpenMP (GPU) e do host
    ParameterTensors params;   // ponteiros para a GPU
    float *params_memory;
    OmpActs acts;
    float *acts_memory;
    OmpGrads grads;
    float *grads_memory;
    OmpLoRA lora;
    int *inputs, *targets;     // GPU
    int has_targets;
    float *losses_host;        // (B,T) na CPU
    int use_lora;
    float mean_loss;
} GPT2Omp;

// carrega o checkpoint (CPU), cria o LoRA (CPU, mesma semente da serial)
// e sobe tudo para o dispositivo padrão do OpenMP
void gpt2o_init(GPT2Omp *m, const char *checkpoint, int B, int T, int rank, float alpha,
                unsigned long long seed);
void gpt2o_free(GPT2Omp *m);

// H2D de inputs/targets (targets pode ser NULL)
void gpt2o_upload(GPT2Omp *m, const int *inputs, const int *targets);
void gpt2o_forward(GPT2Omp *m);
// D2H das losses e média na CPU (mesma ordem de soma da serial)
float gpt2o_fetch_loss(GPT2Omp *m);
void gpt2o_zero_grad(GPT2Omp *m);
void gpt2o_backward(GPT2Omp *m);
void gpt2o_adamw(GPT2Omp *m, float lr, float beta1, float beta2, float eps,
                 float weight_decay, int t);
// copia a linha (b, t) de probs para host_row (Vp floats)
void gpt2o_probs_row(GPT2Omp *m, int b, int t, float *host_row);
// traz os parâmetros LoRA para m->host.lora (para lora_save)
void gpt2o_download_lora(GPT2Omp *m);

#endif
