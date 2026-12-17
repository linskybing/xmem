// membw: background host-memory bandwidth load for the vsearch memory-pressure experiment (opt/xmem-opt-notes.md).
// Each of THREADS threads copies back and forth between two private buffers of MB MiB (large memcpys stream to and
// from DRAM, far past the CPU caches), until SECONDS pass or SIGTERM / SIGINT. Every second it prints the DRAM traffic
// it made (bytes read + written, a lower bound: write-allocate reads are not counted) to stderr; at the end the mean
// to stdout. It touches only its own memory: no files, no devices, no GPU.
//   membw THREADS SECONDS [MB=256]      (SECONDS 0: until SIGTERM / SIGINT)
// Pin it with taskset to cores the measured program does not use, so it competes for memory bandwidth only.
//   build: gcc -O2 -pthread -o membw membw.c
#define _GNU_SOURCE
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static atomic_int stop;
static atomic_ullong bytes;
static size_t len;

static void on_signal(int s)
{
    (void)s;
    atomic_store(&stop, 1);
}

static void* work(void* arg)
{
    (void)arg;
    char* a = aligned_alloc(4096, len);
    char* b = aligned_alloc(4096, len);
    if (!a || !b) {
        fprintf(stderr, "membw: out of memory\n");
        exit(1);
    }
    memset(a, 1, len);
    memset(b, 2, len);
    while (!atomic_load_explicit(&stop, memory_order_relaxed)) {
        memcpy(b, a, len);
        memcpy(a, b, len);
        atomic_fetch_add_explicit(&bytes, 4ull * len, memory_order_relaxed);  // two copies, each len read + len written
    }
    free(a);
    free(b);
    return NULL;
}

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

int main(int argc, char** argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: membw THREADS SECONDS [MB=256]\n");
        return 2;
    }
    const int threads = atoi(argv[1]);
    const double secs = atof(argv[2]);
    const long mb = argc > 3 ? atol(argv[3]) : 256;
    if (threads < 1 || threads > 256 || secs < 0 || mb < 1 || mb > 4096) {
        fprintf(stderr, "membw: THREADS 1-256, SECONDS >= 0, MB 1-4096\n");
        return 2;
    }
    len = (size_t)mb << 20;
    signal(SIGTERM, on_signal);
    signal(SIGINT, on_signal);
    pthread_t* th = calloc((size_t)threads, sizeof *th);
    if (!th) return 1;
    for (int i = 0; i < threads; i++)
        if (pthread_create(&th[i], NULL, work, NULL)) {
            fprintf(stderr, "membw: pthread_create failed\n");
            return 1;
        }
    const double t0 = now();
    double last = t0;
    unsigned long long prev = 0;
    while (!atomic_load(&stop) && (secs == 0 || now() - t0 < secs)) {
        sleep(1);
        const double t = now();
        const unsigned long long b = atomic_load(&bytes);
        fprintf(stderr, "membw: %.1f GB/s\n", (double)(b - prev) / (t - last) / 1e9);
        prev = b;
        last = t;
    }
    atomic_store(&stop, 1);
    for (int i = 0; i < threads; i++) pthread_join(th[i], NULL);
    const double t = now();
    printf("membw threads=%d mb=%ld seconds=%.1f mean_GBps=%.2f\n", threads, mb, t - t0,
           (double)atomic_load(&bytes) / (t - t0) / 1e9);
    free(th);
    return 0;
}
