#ifndef COMUM_H
#define COMUM_H

#ifdef __cplusplus
extern "C" {
#endif

//Lê os argumentos N ITER SEED (com valores padrao se ausentes).
void ler_args(int argc, char **argv, int *n, int *iter, int *seed);

#ifdef __cplusplus
}
#endif

#endif
