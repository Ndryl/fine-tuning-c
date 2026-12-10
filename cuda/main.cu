// cuda/main.cu — fine-tuning LoRA do GPT-2, versão GPU (CUDA + cuBLAS)
//
// Mesmo loop das outras versões; o modelo inteiro vive na GPU (ver gpt2_cuda.h).
//   next_batch()                                  fora do relógio
//   t0; H2D inputs/targets; t1                    -> t_transfer (parte 1)
//   forward; zero_grad; backward; sync; t2        -> t_compute
//   (sem comunicação)                             -> t_comm = 0
//   D2H losses; t3                                -> t_transfer (parte 2)
//   lora_adamw; sync; t4                          -> t_update
//   csv(step, loss, compute, comm, transfer, update)   fora do relógio
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "gpt2_cuda.h"

extern "C" {
#include "comum.h"
}
#include "dataloader.h"
#include "timer.h"
#include "tokenizer.h"   // llmc/: só para a demo de geração

#define VERSAO "cuda"

static float val_loss(GPT2Cuda *model, DataLoader *dl, int n) {
    float s = 0.0f;
    dataloader_reset(dl);
    for (int i = 0; i < n; i++) {
        dataloader_next_batch(dl);
        gpt2c_upload(model, dl->inputs, dl->targets);
        gpt2c_forward(model);
        s += gpt2c_fetch_loss(model);
    }
    return s / n;
}

static uint32_t xorshift(uint64_t *s) {
    *s ^= *s >> 12; *s ^= *s << 25; *s ^= *s >> 27;
    return (uint32_t)((*s * 0x2545F4914F6CDD1Dull) >> 32);
}

// demo: amostra n tokens a partir de <|endoftext|> (recalcula tudo a cada token)
static void gerar(GPT2Cuda *model, const char *tok_path, int n, int seed) {
    Tokenizer tok;
    tokenizer_init(&tok, tok_path);
    if (!tok.init_ok) { return; }
    int B = model->B, T = model->T, V = model->config.vocab_size;
    if (n > T - 1) {
        printf("(--gen %d limitado a T-1 = %d tokens)\n", n, T - 1);
        n = T - 1;
    }
    int *buf = (int *)malloc((size_t)B * T * sizeof(int));
    float *p = (float *)malloc((size_t)model->config.padded_vocab_size * sizeof(float));
    for (int i = 0; i < B * T; i++) { buf[i] = tok.eot_token; }
    uint64_t rng = (uint64_t)seed * 2654435761ull + 1;
    printf("---- amostra ----\n");
    for (int t = 1; t <= n; t++) {
        gpt2c_upload(model, buf, NULL);
        gpt2c_forward(model);
        gpt2c_probs_row(model, 0, t - 1, p);
        float coin = (xorshift(&rng) >> 8) / 16777216.0f, cdf = 0.0f;
        int next = V - 1;
        for (int i = 0; i < V; i++) { cdf += p[i]; if (coin < cdf) { next = i; break; } }
        buf[t] = next;
        fputs(tokenizer_decode(&tok, next), stdout);
        fflush(stdout);
    }
    printf("\n-----------------\n");
    free(p);
    free(buf);
    tokenizer_free(&tok);
}

int main(int argc, char **argv) {
    Config cfg;
    ler_config(argc, argv, &cfg);
    imprimir_config(&cfg, VERSAO);

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        fprintf(stderr, "[cuda] Nenhuma GPU disponível\n");
        return 1;
    }
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    // ---------------- utilitário (fora do relógio): carregar, alocar, subir para a GPU
    GPT2Cuda model;
    gpt2c_init(&model, cfg.model, cfg.B, cfg.T, cfg.rank, cfg.alpha, (unsigned long long)cfg.seed);
    model.use_lora = !cfg.no_lora;
#ifdef USE_TF32
    const char *modo_gemm = "TF32";
#else
    const char *modo_gemm = "FP32";
#endif
    printf("GPT-2: L=%d NH=%d C=%d, %zu parâmetros congelados; LoRA: %zu treináveis; GPU: %s (sm_%d%d), gemm %s\n",
           model.config.num_layers, model.config.num_heads, model.config.channels,
           model.host.num_parameters, model.lora.n_params, prop.name, prop.major, prop.minor,
           modo_gemm);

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
    double soma_compute = 0, soma_transfer = 0, soma_update = 0;
    for (int step = 0; step < cfg.steps; step++) {
        if (cfg.overfit) { dataloader_reset(&train); }
        dataloader_next_batch(&train);                          // fora do relógio

        double t0 = agora();
        gpt2c_upload(&model, train.inputs, train.targets);      // síncrono
        double t1 = agora();
        gpt2c_forward(&model);
        if (!cfg.no_lora) {
            gpt2c_zero_grad(&model);
            gpt2c_backward(&model);
        }
        gpt2c_sync();
        double t2 = agora();
        float loss = gpt2c_fetch_loss(&model);
        double t3 = agora();
        if (!cfg.no_lora) {
            gpt2c_adamw(&model, cfg.lr, 0.9f, 0.999f, 1e-8f, cfg.weight_decay, step + 1);
            gpt2c_sync();
        }
        double t4 = agora();

        double t_compute = t2 - t1, t_transfer = (t1 - t0) + (t3 - t2), t_update = t4 - t3;
        if (csv) {
            fprintf(csv, "%d,%.9g,%.9f,%.9f,%.9f,%.9f\n", step, loss,
                    t_compute, 0.0, t_transfer, t_update);
        }
        if (step > 0) {                                         // passo 0 = aquecimento
            soma_compute += t_compute; soma_transfer += t_transfer; soma_update += t_update;
        }
        if (!cfg.quiet) {
            printf("step %3d: loss %.6f  (%.1f ms)\n", step, loss, 1e3 * (t4 - t0));
        }
        // curva de validação (fora do relógio): "val step N: X" = depois de N+1 atualizações
        if (cfg.val_every > 0 && cfg.val_batches > 0 && (step + 1) % cfg.val_every == 0) {
            printf("val step %d: %.6f\n", step, val_loss(&model, &val, cfg.val_batches));
        }
    }

    // ---------------- resumo e utilitários finais (fora do relógio)
    if (cfg.steps > 1) {
        int n = cfg.steps - 1;
        double passo = (soma_compute + soma_transfer + soma_update) / n;
        printf("[%s] média de %d passos (sem o 0): compute %.2f ms, transfer %.3f ms, "
               "update %.3f ms, total %.2f ms/passo, %.0f tokens/s\n", VERSAO, n,
               1e3 * soma_compute / n, 1e3 * soma_transfer / n, 1e3 * soma_update / n,
               1e3 * passo, cfg.B * cfg.T / passo);
    }
    if (csv) { fclose(csv); }
    if (cfg.val_batches > 0) {
        printf("val loss final: %.6f\n", val_loss(&model, &val, cfg.val_batches));
        dataloader_free(&val);
    }
    if (cfg.save) {
        gpt2c_download_lora(&model);
        if (lora_save(&model.host.lora, cfg.save) == 0) { printf("adaptador salvo em %s\n", cfg.save); }
        else { fprintf(stderr, "Erro ao salvar %s\n", cfg.save); }
    }
    if (cfg.gen > 0) { gerar(&model, cfg.tokenizer, cfg.gen, cfg.seed); }

    dataloader_free(&train);
    gpt2c_free(&model);
    return 0;
}
