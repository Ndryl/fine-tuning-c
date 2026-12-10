#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "comum.h"

void ler_args(int argc, char **argv, int *n, int *iter, int *seed) {
    *n    = (argc > 1) ? atoi(argv[1]) : 256;
    *iter = (argc > 2) ? atoi(argv[2]) : 10;
    *seed = (argc > 3) ? atoi(argv[3]) : 15;
}

static void uso(const char *prog) {
    printf("Uso: %s [opções]\n"
           "  --model PATH        checkpoint GPT-2   (models/gpt2_124M.bin)\n"
           "  --data PATH         treino             (data/machado_train.bin)\n"
           "  --val PATH          validação          (data/machado_val.bin)\n"
           "  --tokenizer PATH    tokenizer          (models/gpt2_tokenizer.bin)\n"
           "  --B N --T N         batch e sequência  (4, 64)\n"
           "  --steps N           passos de treino   (20)\n"
           "  --lr X --wd X       AdamW              (1e-3, 0)\n"
           "  --rank N --alpha X  LoRA               (8, 16)\n"
           "  --seed N            semente do LoRA    (1337)\n"
           "  --threads N         threads OpenMP     (0 = OMP_NUM_THREADS)\n"
           "  --csv PATH          tempos por passo   (não grava)\n"
           "  --save PATH         salva o adaptador  (não salva)\n"
           "  --val_batches N     avalia val loss antes/depois (0)\n"
           "  --val_every N       val loss a cada N passos (0; exige --val_batches)\n"
           "  --gen N             gera N tokens no fim (0)\n"
           "  --overfit           repete sempre o 1º batch\n"
           "  --no-lora           GPT-2 puro, só forward\n"
           "  --quiet             não imprime cada passo\n", prog);
}

void ler_config(int argc, char **argv, Config *c) {
    c->model = "models/gpt2_124M.bin";
    c->data = "data/machado_train.bin";
    c->val = "data/machado_val.bin";
    c->tokenizer = "models/gpt2_tokenizer.bin";
    c->csv = NULL;
    c->save = NULL;
    c->B = 4; c->T = 64; c->steps = 20;
    c->lr = 1e-3f; c->weight_decay = 0.0f;
    c->rank = 8; c->alpha = 16.0f;
    c->seed = 1337; c->threads = 0;
    c->val_batches = 0; c->val_every = 0; c->gen = 0;
    c->overfit = 0; c->no_lora = 0; c->quiet = 0;

    for (int i = 1; i < argc; i++) {
        const char *k = argv[i];
        // flags sem valor
        if (!strcmp(k, "--overfit")) { c->overfit = 1; continue; }
        if (!strcmp(k, "--no-lora")) { c->no_lora = 1; continue; }
        if (!strcmp(k, "--quiet"))   { c->quiet = 1; continue; }
        if (!strcmp(k, "--help") || !strcmp(k, "-h")) { uso(argv[0]); exit(0); }
        if (i + 1 >= argc) { fprintf(stderr, "Erro: falta valor para %s\n", k); uso(argv[0]); exit(1); }
        const char *v = argv[++i];
        if      (!strcmp(k, "--model"))       c->model = v;
        else if (!strcmp(k, "--data"))        c->data = v;
        else if (!strcmp(k, "--val"))         c->val = v;
        else if (!strcmp(k, "--tokenizer"))   c->tokenizer = v;
        else if (!strcmp(k, "--csv"))         c->csv = v;
        else if (!strcmp(k, "--save"))        c->save = v;
        else if (!strcmp(k, "--B"))           c->B = atoi(v);
        else if (!strcmp(k, "--T"))           c->T = atoi(v);
        else if (!strcmp(k, "--steps"))       c->steps = atoi(v);
        else if (!strcmp(k, "--lr"))          c->lr = (float)atof(v);
        else if (!strcmp(k, "--wd"))          c->weight_decay = (float)atof(v);
        else if (!strcmp(k, "--rank"))        c->rank = atoi(v);
        else if (!strcmp(k, "--alpha"))       c->alpha = (float)atof(v);
        else if (!strcmp(k, "--seed"))        c->seed = atoi(v);
        else if (!strcmp(k, "--threads"))     c->threads = atoi(v);
        else if (!strcmp(k, "--val_batches")) c->val_batches = atoi(v);
        else if (!strcmp(k, "--val_every"))   c->val_every = atoi(v);
        else if (!strcmp(k, "--gen"))         c->gen = atoi(v);
        else { fprintf(stderr, "Erro: opção desconhecida %s\n", k); uso(argv[0]); exit(1); }
    }
    if (c->B <= 0 || c->T <= 0 || c->steps < 0 || c->rank <= 0) {
        fprintf(stderr, "Erro: B, T e rank precisam ser > 0 e steps >= 0\n");
        exit(1);
    }
}

void imprimir_config(const Config *c, const char *versao) {
    printf("[%s] model=%s data=%s B=%d T=%d steps=%d lr=%g wd=%g rank=%d alpha=%g seed=%d%s%s\n",
           versao, c->model, c->data, c->B, c->T, c->steps, c->lr, c->weight_decay,
           c->rank, c->alpha, c->seed, c->overfit ? " OVERFIT" : "", c->no_lora ? " NO-LORA" : "");
}

int configurar_threads(const Config *c) {
#ifdef _OPENMP
    if (c->threads > 0) { omp_set_num_threads(c->threads); }
    return omp_get_max_threads();
#else
    (void)c;
    return 1;
#endif
}
