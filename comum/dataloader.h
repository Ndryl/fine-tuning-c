// dataloader.h — lê o .bin de tokens (formato llm.c) e entrega batches (B, T)
//
// Formato: int32 header[256] = {20240520, 1, n_tokens, ...} + uint16 tokens[n_tokens]
//
// Divisão entre processos (versão MPI): o batch GLOBAL tem nprocs*B linhas
// consecutivas de T tokens; o rank r pega as linhas [r*B, (r+1)*B), ou seja,
// começa no offset pos + rank*B*T. Com nprocs = 1 (serial/openmp/gpu) é o
// mesmo batch. Assim serial com B=4 e MPI com 2 ranks de B=2 veem exatamente
// os mesmos tokens a cada passo (necessário para o teste de consistência).
// A ordem é determinística (sem embaralhar).
#ifndef DATALOADER_H
#define DATALOADER_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    uint16_t *tokens;
    size_t n_tokens;
    int B, T, rank, nprocs;
    size_t pos;      // início do batch global atual
    int *inputs;     // (B, T)
    int *targets;    // (B, T)
} DataLoader;

static inline void dataloader_init(DataLoader *dl, const char *path, int B, int T,
                                   int rank, int nprocs) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Erro: não consegui abrir '%s'\n", path); exit(1); }
    int header[256];
    if (fread(header, sizeof(int), 256, f) != 256 || header[0] != 20240520 || header[1] != 1) {
        fprintf(stderr, "Erro: header inválido em '%s' (rode scripts/prepare_data.py)\n", path);
        exit(1);
    }
    dl->n_tokens = (size_t)(unsigned)header[2];
    dl->tokens = (uint16_t *)malloc(dl->n_tokens * sizeof(uint16_t));
    if (!dl->tokens || fread(dl->tokens, sizeof(uint16_t), dl->n_tokens, f) != dl->n_tokens) {
        fprintf(stderr, "Erro: leitura dos tokens de '%s'\n", path);
        exit(1);
    }
    fclose(f);
    dl->B = B; dl->T = T; dl->rank = rank; dl->nprocs = nprocs;
    if ((size_t)nprocs * B * T + 1 > dl->n_tokens) {
        fprintf(stderr, "Erro: '%s' tem %zu tokens, menos que um batch global\n", path, dl->n_tokens);
        exit(1);
    }
    dl->pos = 0;
    dl->inputs = (int *)malloc((size_t)B * T * sizeof(int));
    dl->targets = (int *)malloc((size_t)B * T * sizeof(int));
}

static inline void dataloader_reset(DataLoader *dl) { dl->pos = 0; }

// nº de batches globais distintos antes de voltar ao início
static inline size_t dataloader_num_batches(const DataLoader *dl) {
    return (dl->n_tokens - 1) / ((size_t)dl->nprocs * dl->B * dl->T);
}

static inline void dataloader_next_batch(DataLoader *dl) {
    size_t global = (size_t)dl->nprocs * dl->B * dl->T;
    if (dl->pos + global + 1 > dl->n_tokens) { dl->pos = 0; }   // fim do arquivo: recomeça
    const uint16_t *src = dl->tokens + dl->pos + (size_t)dl->rank * dl->B * dl->T;
    for (size_t i = 0; i < (size_t)dl->B * dl->T; i++) {
        dl->inputs[i] = src[i];
        dl->targets[i] = src[i + 1];
    }
    dl->pos += global;
}

static inline void dataloader_free(DataLoader *dl) {
    free(dl->tokens);
    free(dl->inputs);
    free(dl->targets);
}

#endif
