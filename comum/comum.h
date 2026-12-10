#ifndef COMUM_H
#define COMUM_H

#ifdef __cplusplus
extern "C" {
#endif

//Lê os argumentos N ITER SEED (com valores padrao se ausentes).
void ler_args(int argc, char **argv, int *n, int *iter, int *seed);

// Configuração do treino, igual nas 4 versões. Ver ler_config / --help.
typedef struct {
    const char *model;      // --model   checkpoint do GPT-2 (.bin)
    const char *data;       // --data    tokens de treino (.bin)
    const char *val;        // --val     tokens de validação (.bin)
    const char *tokenizer;  // --tokenizer
    const char *csv;        // --csv     arquivo de saída com os tempos por passo (NULL = não grava)
    const char *save;       // --save    salva o adaptador LoRA no fim (NULL = não salva)
    int B, T, steps;        // --B --T --steps
    float lr;               // --lr
    float weight_decay;     // --wd
    int rank;               // --rank    rank r do LoRA
    float alpha;            // --alpha   s = alpha / r
    int seed;               // --seed
    int threads;            // --threads 0 = usa OMP_NUM_THREADS
    int val_batches;        // --val_batches  0 = não avalia
    int val_every;          // --val_every N  val loss a cada N passos (fora do relógio; 0 = só início/fim)
    int gen;                // --gen     tokens gerados no fim (demo, fora do relógio)
    int overfit;            // --overfit  repete sempre o 1º batch (teste de corretude 3)
    int no_lora;            // --no-lora  GPT-2 puro, sem treino (teste de corretude 2)
    int quiet;              // --quiet    não imprime cada passo
} Config;

// Preenche cfg com os padrões (config "tiny") e lê --chave valor de argv.
// Termina o programa em caso de argumento inválido ou --help.
void ler_config(int argc, char **argv, Config *cfg);
void imprimir_config(const Config *cfg, const char *versao);
// Aplica cfg->threads (se > 0) e devolve o nº de threads OpenMP em uso (1 sem OpenMP)
int configurar_threads(const Config *cfg);

#ifdef __cplusplus
}
#endif

#endif
