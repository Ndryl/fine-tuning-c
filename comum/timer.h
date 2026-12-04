// timer.h — relógio de parede monotônico, em segundos
#ifndef TIMER_H
#define TIMER_H

#include <time.h>

static inline double agora(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

#endif
