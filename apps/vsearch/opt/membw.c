// membw: background host-memory bandwidth load for the vsearch memory-pressure experiment (opt/xmem-opt-notes.md).
// Each of THREADS threads copies back and forth between two private buffers of MB MiB (large memcpys stream to and
// from DRAM, far past the CPU caches). Timing starts once every thread has filled its buffers. Every INTERVAL_MS it
// prints one sample to stderr, "membw t=<wall-clock epoch s> GBps=<rate>", so the samples can be aligned with another
// program's measurement window; at the end it prints the mean to stdout. The rate is the logical memcpy throughput
// (bytes read + written by the copies; write-allocate reads and cache effects are not counted), not a DRAM counter.
// It touches only its own memory: no files, no devices, no GPU. Stops after SECONDS (0: never) or at SIGTERM / SIGINT.
//   membw THREADS SECONDS [MB=256] [INTERVAL_MS=100]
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

static atomic_int stop, ready, go;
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
    atomic_fetch_add(&ready, 1);
    while (!atomic_load(&go) && !atomic_load(&stop)) {
        const struct timespec d = {0, 1000000};
        nanosleep(&d, NULL);
    }
    // Copied in 4 MiB chunks, counted per chunk: a 100 ms sample sees the bytes as they move, not whole 256 MiB copies.
    const size_t chunk = len < (4u << 20) ? len : (4u << 20);
    while (!atomic_load_explicit(&stop, memory_order_relaxed)) {
        for (size_t o = 0; o < len && !atomic_load_explicit(&stop, memory_order_relaxed); o += chunk) {
            const size_t n = len - o < chunk ? len - o : chunk;
            memcpy(b + o, a + o, n);
            atomic_fetch_add_explicit(&bytes, 2ull * n, memory_order_relaxed);  // n read + n written
        }
        for (size_t o = 0; o < len && !atomic_load_explicit(&stop, memory_order_relaxed); o += chunk) {
            const size_t n = len - o < chunk ? len - o : chunk;
            memcpy(a + o, b + o, n);
            atomic_fetch_add_explicit(&bytes, 2ull * n, memory_order_relaxed);
        }
    }
    free(a);
    free(b);
    return NULL;
}

static double clock_s(clockid_t c)
{
    struct timespec t;
    clock_gettime(c, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

int main(int argc, char** argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: membw THREADS SECONDS [MB=256] [INTERVAL_MS=100]\n");
        return 2;
    }
    const int threads = atoi(argv[1]);
    const double secs = atof(argv[2]);
    const long mb = argc > 3 ? atol(argv[3]) : 256, ms = argc > 4 ? atol(argv[4]) : 100;
    if (threads < 1 || threads > 256 || secs < 0 || mb < 1 || mb > 4096 || ms < 10 || ms > 10000) {
        fprintf(stderr, "membw: THREADS 1-256, SECONDS >= 0, MB 1-4096, INTERVAL_MS 10-10000\n");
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
    while (atomic_load(&ready) < threads && !atomic_load(&stop)) {  // the buffers are filled before timing starts
        const struct timespec d = {0, 1000000};
        nanosleep(&d, NULL);
    }
    const double t0 = clock_s(CLOCK_MONOTONIC);
    atomic_store(&bytes, 0);
    atomic_store(&go, 1);
    fprintf(stderr, "membw start t=%.3f threads=%d mb=%ld interval_ms=%ld\n", clock_s(CLOCK_REALTIME), threads, mb, ms);
    const struct timespec step = {ms / 1000, (ms % 1000) * 1000000L};
    double last = t0;
    unsigned long long prev = 0;
    while (!atomic_load(&stop) && (secs == 0 || clock_s(CLOCK_MONOTONIC) - t0 < secs)) {
        nanosleep(&step, NULL);
        const double t = clock_s(CLOCK_MONOTONIC);
        const unsigned long long b = atomic_load(&bytes);
        fprintf(stderr, "membw t=%.3f GBps=%.2f\n", clock_s(CLOCK_REALTIME), (double)(b - prev) / (t - last) / 1e9);
        prev = b;
        last = t;
    }
    atomic_store(&stop, 1);
    const double t = clock_s(CLOCK_MONOTONIC);
    const unsigned long long total = atomic_load(&bytes);
    for (int i = 0; i < threads; i++) pthread_join(th[i], NULL);
    printf("membw threads=%d mb=%ld seconds=%.2f mean_GBps=%.2f\n", threads, mb, t - t0, (double)total / (t - t0) / 1e9);
    free(th);
    return 0;
}
