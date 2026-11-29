#include <stdio.h>
#include "comum.h"

__global__ void hello_kernel(void) {
    printf("[cuda] Hello World do bloco %d, thread %d\n", blockIdx.x, threadIdx.x);
}

int main(int argc, char **argv) {
    int n, iter, seed;
    ler_args(argc, argv, &n, &iter, &seed);

    int ndev = 0;
    cudaError_t err = cudaGetDeviceCount(&ndev);
    if (err != cudaSuccess || ndev == 0) {
        fprintf(stderr, "[cuda] Nenhuma GPU disponivel: %s\n", cudaGetErrorString(err));
        return 1;
    }

    printf("[cuda] %d GPU(s) encontrada(s) (n=%d iter=%d seed=%d)\n", ndev, n, iter, seed);
    hello_kernel<<<2, 4>>>();

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "[cuda] Erro no kernel: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
