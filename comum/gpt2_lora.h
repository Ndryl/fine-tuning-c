// gpt2_lora.h — GPT-2 do llm.c (train_gpt2.c) com pesos CONGELADOS + LoRA na qkv
//
// Diferenças em relação ao train_gpt2.c original:
//  - não existem grads nem estado do AdamW para os pesos base (economiza ~3x a
//    memória dos pesos); o único otimizador é o lora_adamw, sobre model.lora;
//  - backward calcula só o gradiente das ENTRADAS das camadas
//    (matmul_backward_input_only / layernorm_backward_input_only), nunca dW/db;
//  - lora_forward logo após o matmul da qkv; lora_backward logo após o
//    backward de entrada da qkv, acumulando em dl_ln1;
//  - memória alocada uma vez em gpt2_alloc (fora do relógio), não "lazy".
// Sem -fopenmp é a versão sequencial; com -fopenmp os mesmos pragmas do llm.c
// viram a versão OpenMP.
#ifndef GPT2_LORA_H
#define GPT2_LORA_H

#include <stddef.h>
#include "lora.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int max_seq_len;       // 1024
    int vocab_size;        // 50257
    int padded_vocab_size; // 50304
    int num_layers;        // 12 / 24 / 36
    int num_heads;         // 12 / 16 / 20
    int channels;          // 768 / 1024 / 1280
} GPT2Config;

#define NUM_PARAMETER_TENSORS 16
typedef struct {
    float *wte;      // (Vp, C)
    float *wpe;      // (maxT, C)
    float *ln1w;     // (L, C)
    float *ln1b;     // (L, C)
    float *qkvw;     // (L, 3C, C)
    float *qkvb;     // (L, 3C)
    float *attprojw; // (L, C, C)
    float *attprojb; // (L, C)
    float *ln2w;     // (L, C)
    float *ln2b;     // (L, C)
    float *fcw;      // (L, 4C, C)
    float *fcb;      // (L, 4C)
    float *fcprojw;  // (L, C, 4C)
    float *fcprojb;  // (L, C)
    float *lnfw;     // (C)
    float *lnfb;     // (C)
} ParameterTensors;

#define NUM_ACTIVATION_TENSORS 23
typedef struct {
    float *encoded;   // (B, T, C)
    float *ln1;       // (L, B, T, C)
    float *ln1_mean;  // (L, B, T)
    float *ln1_rstd;  // (L, B, T)
    float *qkv;       // (L, B, T, 3C)
    float *atty;      // (L, B, T, C)
    float *preatt;    // (L, B, NH, T, T)
    float *att;       // (L, B, NH, T, T)
    float *attproj;   // (L, B, T, C)
    float *residual2; // (L, B, T, C)
    float *ln2;       // (L, B, T, C)
    float *ln2_mean;  // (L, B, T)
    float *ln2_rstd;  // (L, B, T)
    float *fch;       // (L, B, T, 4C)
    float *fch_gelu;  // (L, B, T, 4C)
    float *fcproj;    // (L, B, T, C)
    float *residual3; // (L, B, T, C)
    float *lnf;       // (B, T, C)
    float *lnf_mean;  // (B, T)
    float *lnf_rstd;  // (B, T)
    float *logits;    // (B, T, Vp)
    float *probs;     // (B, T, Vp)
    float *losses;    // (B, T)
} ActivationTensors;

typedef struct {
    GPT2Config config;
    // pesos base (congelados)
    ParameterTensors params;
    size_t param_sizes[NUM_PARAMETER_TENSORS];
    float *params_memory;
    size_t num_parameters;
    // ativações e seus gradientes
    ActivationTensors acts;
    ActivationTensors grads_acts;
    size_t act_sizes[NUM_ACTIVATION_TENSORS];
    float *acts_memory;
    float *grads_acts_memory;
    size_t num_activations;
    // LoRA na qkv de cada camada (único conjunto de parâmetros treináveis)
    LoRAModel lora;
    int use_lora;     // 0 = GPT-2 puro (teste de corretude 2)
    // estado do passo atual
    int batch_size;
    int seq_len;
    int *inputs;      // (B, T)
    int *targets;     // (B, T)
    float mean_loss;  // -1 se o forward foi sem targets
} GPT2;

// lê o checkpoint gerado por scripts/prepare_model.py
void gpt2_build_from_checkpoint(GPT2 *model, const char *checkpoint_path);
// aloca ativações, gradientes de ativações e o LoRA (rank r, alpha) para B x T
void gpt2_alloc(GPT2 *model, int B, int T, int lora_rank, float lora_alpha,
                unsigned long long seed);
// targets pode ser NULL (inferência). B e T têm que ser os de gpt2_alloc.
void gpt2_forward(GPT2 *model, const int *inputs, const int *targets, int B, int T);
// zera gradientes das ativações e do LoRA
void gpt2_zero_grad(GPT2 *model);
// backward completo até a qkv da camada 0; preenche model->lora.grads
void gpt2_backward(GPT2 *model);
void gpt2_free(GPT2 *model);

#ifdef __cplusplus
}
#endif

#endif
