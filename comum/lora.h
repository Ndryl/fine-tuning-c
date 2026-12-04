// lora.h — LoRA (Low-Rank Adaptation) para camadas lineares no estilo llm.c
//
// Camada base (congelada):  out[N, OC] = inp[N, C] · W[OC, C]^T + b
// Com LoRA:                 out += s · (inp · A^T) · B^T      com s = alpha / r
//   A: [r, C]   (inicializada pequena e aleatória)
//   B: [OC, r]  (inicializada com ZERO -> no passo 0 o modelo é idêntico ao original)
//
// Todos os parâmetros LoRA de todas as camadas ficam em UM buffer contíguo
// (params / grads / m / v). Assim a versão MPI sincroniza tudo com um único
// MPI_Allreduce(grads, n_params) e a versão GPU copia tudo com um único map/memcpy.
#ifndef LORA_H
#define LORA_H

#include <stddef.h>
#include <stdio.h>

typedef struct {
    int C, OC, r;
    float scale;      // alpha / r
    float *A, *B;     // ponteiros para dentro de LoRAModel.params
    float *dA, *dB;   // ponteiros para dentro de LoRAModel.grads
    float *h;         // [maxN, r] guarda inp·A^T do forward para usar no backward
} LoRALayer;

typedef struct {
    int n_layers;
    LoRALayer *layers;
    size_t n_params;       // total de floats em A e B de todas as camadas
    float *params, *grads; // buffers contíguos
    float *m, *v;          // momentos do AdamW
    float *dh;             // [maxN, r] rascunho do backward (compartilhado)
    int maxN, r;
} LoRAModel;

// cria n_layers adaptadores iguais (C -> OC), rank r, alpha; maxN = B*T máximo
void lora_init(LoRAModel *m, int n_layers, int C, int OC, int r, float alpha,
               int maxN, unsigned long long seed);
void lora_free(LoRAModel *m);

// out já contém a saída da camada base; soma a contribuição LoRA
void lora_forward(LoRALayer *L, float *out, const float *inp, int N);

// dout = gradiente da saída; ACUMULA em dinp, dA, dB (como o llm.c)
void lora_backward(LoRALayer *L, float *dinp, const float *dout, const float *inp,
                   float *dh, int N);

void lora_zero_grad(LoRAModel *m);
void lora_adamw(LoRAModel *m, float lr, float beta1, float beta2, float eps,
                float weight_decay, int t);

// salva/carrega só o adaptador (header + params)
int lora_save(const LoRAModel *m, const char *path);
int lora_load(LoRAModel *m, const char *path);

#endif
