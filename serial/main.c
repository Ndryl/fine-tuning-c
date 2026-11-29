#include <stdio.h>
#include "comum.h"

int main(int argc, char **argv) {
    int n, iter, seed;
    ler_args(argc, argv, &n, &iter, &seed);

    printf("[serial] Hello World! (n=%d iter=%d seed=%d)\n", n, iter, seed);
    return 0;
}
