// mpi/main.c — fine-tuning LoRA do GPT-2, versão híbrida MPI + OpenMP
//
// Paralelismo de dados: cada rank tem uma cópia inteira do modelo e processa
// B linhas do batch global (nprocs*B linhas, ver comum/dataloader.h). Dentro
// do rank, os kernels rodam com OpenMP (os mesmos pragmas da versão openmp/).
// Todos os ranks começam com o mesmo LoRA (mesma seed) e aplicam o mesmo
// gradiente médio, então os parâmetros continuam idênticos sem outra comunicação.
//
// Loop (igual nas 4 versões):
//   next_batch()                      fora do relógio
//   t0; forward; zero_grad; backward; t1
//   allreduce dos grads do LoRA       t2
//   lora_adamw                        t3
//   csv(step, t1-t0, t2-t1, t3-t2)    fora do relógio (só o rank 0 grava)
//
// --B é o batch POR RANK: com P ranks o batch global é P*B. Para comparar com a
// serial de batch B_s (escalabilidade forte) use --B B_s/P.
#include <mpi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "comum.h"
#include "dataloader.h"
#include "gpt2_lora.h"
#include "lora.h"
#include "timer.h"
#include "tokenizer.h"   // llmc/: só para a demo de geração

#define VERSAO "mpi"

static int rank = 0, nprocs = 1;

// média da loss de validação sobre os batches globais (cada rank avalia sua fatia)
static float val_loss(GPT2 *model, DataLoader *dl, int n) {
    float s = 0.0f;
    dataloader_reset(dl);
    for (int i = 0; i < n; i++) {
        dataloader_next_batch(dl);
        gpt2_forward(model, dl->inputs, dl->targets, dl->B, dl->T);
        s += model->mean_loss;
    }
    MPI_Allreduce(MPI_IN_PLACE, &s, 1, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
    return s / (n * nprocs);
}

static uint32_t xorshift(uint64_t *s) {
    *s ^= *s >> 12; *s ^= *s << 25; *s ^= *s >> 27;
    return (uint32_t)((*s * 0x2545F4914F6CDD1Dull) >> 32);
}

// demo (só no rank 0): amostra n tokens a partir de <|endoftext|>; igual à serial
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
        fputs(tokenizer_decode(&tok, next), stdout);
        fflush(stdout);
    }
    printf("\n-----------------\n");
    free(buf);
    tokenizer_free(&tok);
}

int main(int argc, char **argv) {
    // FUNNELED: só a thread principal chama MPI (fora das regiões paralelas)
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    if (provided < MPI_THREAD_FUNNELED) {
        if (rank == 0) { fprintf(stderr, "Erro: MPI sem suporte a MPI_THREAD_FUNNELED\n"); }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    Config cfg;
    ler_config(argc, argv, &cfg);
    int nthreads = configurar_threads(&cfg);
    if (rank == 0) {
        imprimir_config(&cfg, VERSAO);
        printf("MPI: %d ranks x %d threads, batch global = %d x %d\n",
               nprocs, nthreads, nprocs * cfg.B, cfg.T);
    }

    // ---------------- utilitário (fora do relógio): carregar, alocar, dados
    GPT2 model;
    gpt2_build_from_checkpoint(&model, cfg.model);
    gpt2_alloc(&model, cfg.B, cfg.T, cfg.rank, cfg.alpha, (unsigned long long)cfg.seed);
    model.use_lora = !cfg.no_lora;
    if (rank == 0) {
        printf("GPT-2: L=%d NH=%d C=%d, %zu parâmetros congelados; LoRA: %zu treináveis\n",
               model.config.num_layers, model.config.num_heads, model.config.channels,
               model.num_parameters, model.lora.n_params);
    }

    DataLoader train;
    dataloader_init(&train, cfg.data, cfg.B, cfg.T, rank, nprocs);
    DataLoader val;
    if (cfg.val_batches > 0) {
        dataloader_init(&val, cfg.val, cfg.B, cfg.T, rank, nprocs);
        float vl = val_loss(&model, &val, cfg.val_batches);
        if (rank == 0) { printf("val loss inicial: %.6f\n", vl); }
    }

    FILE *csv = NULL;
    if (cfg.csv && rank == 0) {
        csv = fopen(cfg.csv, "w");
        if (!csv) {
            fprintf(stderr, "Erro: não consegui criar %s\n", cfg.csv);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        fprintf(csv, "step,loss,t_compute,t_comm,t_transfer,t_update\n");
    }

    // ---------------- treino
    float *grads = model.lora.grads;
    int n_grads = (int)model.lora.n_params;
    float inv_nprocs = 1.0f / nprocs;
    double soma_compute = 0, soma_comm = 0, soma_update = 0;
    double soma_compute_med = 0, soma_comm_min = 0;   // desbalanceamento e comunicação pura
    MPI_Barrier(MPI_COMM_WORLD);   // todos começam juntos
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
        if (!cfg.no_lora) {
            // soma dos gradientes de todos os ranks (um único buffer contíguo,
            // ver lora.h) e média: cada rank fez dloss = 1/(B*T) da sua fatia
            MPI_Allreduce(MPI_IN_PLACE, grads, n_grads, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
            #pragma omp parallel for
            for (int i = 0; i < n_grads; i++) { grads[i] *= inv_nprocs; }
        }
        double t2 = agora();
        if (!cfg.no_lora) {
            lora_adamw(&model.lora, cfg.lr, 0.9f, 0.999f, 1e-8f, cfg.weight_decay, step + 1);
        }
        double t3 = agora();

        // relatório (fora do relógio): loss global = média das fatias e, por
        // fase, o tempo do rank mais lento (é ele que define o passo)
        float loss = model.mean_loss;
        MPI_Allreduce(MPI_IN_PLACE, &loss, 1, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        loss *= inv_nprocs;
        double t[3] = {t1 - t0, t2 - t1, t3 - t2};
        // média do compute entre ranks (desbalanceamento = 1 - média/máx) e o
        // menor t_comm: o rank mais lento quase não espera no allreduce, então o
        // mínimo é a comunicação "pura"; o máximo inclui a espera pelo mais lento
        double c_soma = t[0], m_min = t[1];
        MPI_Allreduce(MPI_IN_PLACE, &c_soma, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &m_min, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, t, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

        if (csv) {
            fprintf(csv, "%d,%.9g,%.9f,%.9f,%.9f,%.9f\n", step, loss, t[0], t[1], 0.0, t[2]);
        }
        if (step > 0) {                                         // passo 0 = aquecimento
            soma_compute += t[0]; soma_comm += t[1]; soma_update += t[2];
            soma_compute_med += c_soma / nprocs; soma_comm_min += m_min;
        }
        if (!cfg.quiet && rank == 0) {
            printf("step %3d: loss %.6f  (%.1f ms)\n", step, loss, 1e3 * (t[0] + t[1] + t[2]));
        }
        // curva de validação (fora do relógio; todos os ranks participam)
        if (cfg.val_every > 0 && cfg.val_batches > 0 && (step + 1) % cfg.val_every == 0) {
            float vl = val_loss(&model, &val, cfg.val_batches);
            if (rank == 0) { printf("val step %d: %.6f\n", step, vl); }
        }
    }

    // ---------------- resumo e utilitários finais (fora do relógio)
    if (cfg.steps > 1 && rank == 0) {
        int n = cfg.steps - 1;
        double passo = (soma_compute + soma_comm + soma_update) / n;
        printf("[%s] média de %d passos (sem o 0): compute %.2f ms, comm %.3f ms, update %.3f ms, "
               "total %.2f ms/passo, %.0f tokens/s\n", VERSAO, n, 1e3 * soma_compute / n,
               1e3 * soma_comm / n, 1e3 * soma_update / n, 1e3 * passo,
               (double)nprocs * cfg.B * cfg.T / passo);
        printf("[%s] desbalanceamento: compute máx %.2f ms, média %.2f ms (%.2f%%); "
               "comm mín (pura) %.3f ms, máx %.3f ms\n", VERSAO, 1e3 * soma_compute / n,
               1e3 * soma_compute_med / n, 100.0 * (1.0 - soma_compute_med / soma_compute),
               1e3 * soma_comm_min / n, 1e3 * soma_comm / n);
    }
    if (csv) { fclose(csv); }
    if (cfg.val_batches > 0) {
        float vl = val_loss(&model, &val, cfg.val_batches);
        if (rank == 0) { printf("val loss final: %.6f\n", vl); }
        dataloader_free(&val);
    }
    if (rank == 0) {
        if (cfg.save) {
            if (lora_save(&model.lora, cfg.save) == 0) { printf("adaptador salvo em %s\n", cfg.save); }
            else { fprintf(stderr, "Erro ao salvar %s\n", cfg.save); }
        }
        if (cfg.gen > 0) { gerar(&model, cfg.tokenizer, cfg.gen, cfg.seed); }
    }

    dataloader_free(&train);
    gpt2_free(&model);
    MPI_Finalize();
    return 0;
}
