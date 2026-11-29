#include <stdio.h>
#include <omp.h>
#include "comum.h"

int main(int argc, char **argv) {
    int n, iter, seed;
    ler_args(argc, argv, &n, &iter, &seed);

    #pragma omp parallel
    {
        printf("[omp] Hello World da thread %d de %d (n=%d iter=%d seed=%d)\n",
               omp_get_thread_num(), omp_get_num_threads(), n, iter, seed);
    }
    return 0;
}
