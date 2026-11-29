#include <stdlib.h>
#include "comum.h"

void ler_args(int argc, char **argv, int *n, int *iter, int *seed) {
    *n    = (argc > 1) ? atoi(argv[1]) : 256;
    *iter = (argc > 2) ? atoi(argv[2]) : 10;
    *seed = (argc > 3) ? atoi(argv[3]) : 15;
}
