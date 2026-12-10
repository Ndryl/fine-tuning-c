// serial/main.c — fine-tuning LoRA do GPT-2, versão sequencial (baseline)
//
// Este mesmo arquivo compilado com -fopenmp é a base da versão openmp/.
// Loop (igual nas 4 versões):
//   next_batch()                      fora do relógio
//   t0; forward; zero_grad; backward; t1
//   (allreduce só na mpi)             t2
//   lora_adamw                        t3
//   csv(step, t1-t0, t2-t1, t3-t2)    fora do relógio
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "comum.h"
#include "dataloader.h"
#include "gpt2_lora.h"
#include "lora.h"
#include "timer.h"
#include "tokenizer.h"   // llmc/: só para a demo de geração

#ifdef _OPENMP
#define VERSAO "openmp"
#else
#define VERSAO "serial"
#endif

static float val_loss(GPT2 *model, DataLoader *dl, int n) {
    float s = 0.0f;
    dataloader_reset(dl);
    for (int i = 0; i < n; i++) {
        dataloader_next_batch(dl);
        gpt2_forward(model, dl->inputs, dl->targets, dl->B, dl->T);
        s += model->mean_loss;
    }
    return s / n;
}

static uint32_t xorshift(uint64_t *s) {
    *s ^= *s >> 12; *s ^= *s << 25; *s ^= *s >> 27;
    return (uint32_t)((*s * 0x2545F4914F6CDD1Dull) >> 32);
}

// demo: amostra n tokens a partir de <|endoftext|> (recalcula tudo a cada token)
static void gerar(GPT2 *model, const char *tok_path, int n, int seed) {
    Tokenizer tok;
    tokenizer_init(&tok, tok_path);
    if (!tok.init_ok) { return; }
    int B = model->batch_size, T = model->seq_len, V = model->config.vocab_size;
    if (n > T - 1) {
        printf("(--gen %d limitado a T-1 = %d tokens)\n", n, T - 1);
        n = T - 1;
    }
    int *buf = (int *)malloc((size_t)B * T * sizeof(int));
    for (int i = 0; i < B * T; i++) { buf[i] = tok.eot_token; }
    uint64_t rng = (uint64_t)seed * 2654435761ull + 1;
    printf("---- amostra ----\n");
    for (int t = 1; t <= n; t++) {
        gpt2_forward(model, buf, NULL, B, T);
        const float *p = model->acts.probs + (size_t)(t - 1) * model->config.padded_vocab_size;
        float coin = (xorshift(&rng) >> 8) / 16777216.0f, cdf = 0.0f;
        int next = V - 1;
        for (int i = 0; i < V; i++) { cdf += p[i]; if (coin < cdf) { next = i; break; } }
        buf[t] = next;
        // bytes crus: os acentos do português vêm em tokens de 1 byte que o
        // safe_printf do llm.c descartaria
        fputs(tokenizer_decode(&tok, next), stdout);
        fflush(stdout);
    }
    printf("\n-----------------\n");
    free(buf);
    tokenizer_free(&tok);
}

int main(int argc, char **argv) {
    Config cfg;
    ler_config(argc, argv, &cfg);
    int nthreads = configurar_threads(&cfg);
    imprimir_config(&cfg, VERSAO);

    // ---------------- utilitário (fora do relógio): carregar, alocar, dados
    GPT2 model;
    gpt2_build_from_checkpoint(&model, cfg.model);
    gpt2_alloc(&model, cfg.B, cfg.T, cfg.rank, cfg.alpha, (unsigned long long)cfg.seed);
    model.use_lora = !cfg.no_lora;
    printf("GPT-2: L=%d NH=%d C=%d, %zu parâmetros congelados; LoRA: %zu treináveis; threads=%d\n",
           model.config.num_layers, model.config.num_heads, model.config.channels,
           model.num_parameters, model.lora.n_params, nthreads);

    DataLoader train;
    dataloader_init(&train, cfg.data, cfg.B, cfg.T, 0, 1);
    DataLoader val;
    if (cfg.val_batches > 0) {
        dataloader_init(&val, cfg.val, cfg.B, cfg.T, 0, 1);
        printf("val loss inicial: %.6f\n", val_loss(&model, &val, cfg.val_batches));
    }

    FILE *csv = NULL;
    if (cfg.csv) {
        csv = fopen(cfg.csv, "w");
        if (!csv) { fprintf(stderr, "Erro: não consegui criar %s\n", cfg.csv); return 1; }
        fprintf(csv, "step,loss,t_compute,t_comm,t_transfer,t_update\n");
    }

    // ---------------- treino
    double soma_compute = 0, soma_update = 0;
    for (int step = 0; step < cfg.steps; step++) {
        if (cfg.overfit) { dataloader_reset(&train); }
        dataloader_next_batch(&train);                          // fora do relógio

        double t0 = agora();
        gpt2_forward(&model, train.inputs, train.targets, cfg.B, cfg.T);
        if (!cfg.no_lora) {
            gpt2_zero_grad(&model);
            gpt2_backward(&model);
        }
        double t1 = agora();
        double t2 = t1;                                         // sem comunicação
        if (!cfg.no_lora) {
            lora_adamw(&model.lora, cfg.lr, 0.9f, 0.999f, 1e-8f, cfg.weight_decay, step + 1);
        }
        double t3 = agora();

        if (csv) {
            fprintf(csv, "%d,%.9g,%.9f,%.9f,%.9f,%.9f\n", step, model.mean_loss,
                    t1 - t0, t2 - t1, 0.0, t3 - t2);
        }
        if (step > 0) { soma_compute += t1 - t0; soma_update += t3 - t2; }   // passo 0 = aquecimento
        if (!cfg.quiet) {
            printf("step %3d: loss %.6f  (%.1f ms)\n", step, model.mean_loss, 1e3 * (t3 - t0));
        }
        // curva de validação (fora do relógio): "val step N: X" = depois de N+1 atualizações
        if (cfg.val_every > 0 && cfg.val_batches > 0 && (step + 1) % cfg.val_every == 0) {
            printf("val step %d: %.6f\n", step, val_loss(&model, &val, cfg.val_batches));
        }
    }

    // ---------------- resumo e utilitários finais (fora do relógio)
    if (cfg.steps > 1) {
        int n = cfg.steps - 1;
        double passo = (soma_compute + soma_update) / n;
        printf("[%s] média de %d passos (sem o 0): compute %.2f ms, update %.3f ms, "
               "total %.2f ms/passo, %.0f tokens/s\n", VERSAO, n, 1e3 * soma_compute / n,
               1e3 * soma_update / n, 1e3 * passo, cfg.B * cfg.T / passo);
    }
    if (csv) { fclose(csv); }
    if (cfg.val_batches > 0) {
        printf("val loss final: %.6f\n", val_loss(&model, &val, cfg.val_batches));
        dataloader_free(&val);
    }
    if (cfg.save) {
        if (lora_save(&model.lora, cfg.save) == 0) { printf("adaptador salvo em %s\n", cfg.save); }
        else { fprintf(stderr, "Erro ao salvar %s\n", cfg.save); }
    }
    if (cfg.gen > 0) { gerar(&model, cfg.tokenizer, cfg.gen, cfg.seed); }

    dataloader_free(&train);
    gpt2_free(&model);
    return 0;
}
