#include <stdio.h>
#include <mpi.h>
#include <omp.h>
#include "comum.h"

int main(int argc, char **argv) {
    int provided, rank, size, len;
    char host[MPI_MAX_PROCESSOR_NAME];

    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Get_processor_name(host, &len);

    int n, iter, seed;
    ler_args(argc, argv, &n, &iter, &seed);

    #pragma omp parallel
    {
        printf("[mpi+omp] Hello World do rank %d/%d, thread %d/%d em %s (n=%d iter=%d seed=%d)\n",
               rank, size, omp_get_thread_num(), omp_get_num_threads(), host, n, iter, seed);
    }

    MPI_Finalize();
    return 0;
}
