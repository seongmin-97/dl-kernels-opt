#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/sysctl.h>
#include <time.h>

#include <omp.h>

#include "Utils.h"

void generate_random_data(float* arr, size_t size)
{
    for (size_t i = 0; i < size; i++)
    {
        float randomValue = -1.0f + ((float)rand() / (float)RAND_MAX) * 2.0f;
        arr[i] = randomValue;
    }
}

void generate_random_int_data(float* arr, size_t size)
{
    // |a*b| <= 4, so every partial sum is an integer below 4K and exactly representable in float
    for (size_t i = 0; i < size; i++)
        arr[i] = (float)(rand() % 5 - 2);
}

int compare_exact(const float* input1, const float* input2, size_t size)
{
    // no rounding happens with integer inputs, so any difference is a kernel bug
    // (value compare, not memcmp: +0.0 == -0.0, and NaN fails)
    for (size_t i = 0; i < size; i++)
        if (input1[i] != input2[i])
            return 0;
    return 1;
}

int allclose(const float* out, const float* ref, size_t size, double rtol, double atol)
{
    // same rule as numpy.allclose(out, ref): |out - ref| <= atol + rtol * |ref| for every element
    // (atol covers elements that cancel to near zero, where a pure relative check breaks)
    for (size_t i = 0; i < size; i++)
    {
        double diff = fabs((double)out[i] - (double)ref[i]);
        // written as !(<=) so NaN fails, like numpy's default equal_nan=False
        if (!(diff <= atol + rtol * fabs((double)ref[i])))
            return 0;
    }
    return 1;
}

// ---- OpenMP core trace ----
// pthread_cpu_number_np() returns the core the calling thread is on right now (macOS 11+).
// Each mark adds 1 to count[thread][core]. One 64-byte row per thread avoids false sharing.
// A thread can migrate between cores, so the "main core" of a thread is the one it was seen on most.

#define TRACE_MAX_THREADS 64
#define TRACE_MAX_CORES   16

typedef struct
{
    uint32_t count[TRACE_MAX_CORES];    // 16 * 4 B = 64 B = one cache line
} CoreCount;

static CoreCount g_coreCount[TRACE_MAX_THREADS] __attribute__((aligned(64)));
static int g_team = 0;

void core_trace_reset(void)
{
    for (int t = 0; t < TRACE_MAX_THREADS; t++)
        for (int c = 0; c < TRACE_MAX_CORES; c++)
            g_coreCount[t].count[c] = 0;
    g_team = 0;
}

void core_trace_mark(void)
{
    int t = omp_get_thread_num();
    size_t cpu = 0;
    if (t >= TRACE_MAX_THREADS || pthread_cpu_number_np(&cpu) != 0 || cpu >= TRACE_MAX_CORES)
        return;

    g_coreCount[t].count[cpu]++;
    if (t == 0)
        g_team = omp_get_num_threads();
}

void core_trace_print(const char* label, double wallSec, double cpuSec)
{
    // E-cores are numbered first on this Mac (observed: background-QoS threads run on cpu 0..5)
    int eCores = 0;
    size_t len = sizeof(eCores);
    if (sysctlbyname("hw.perflevel1.logicalcpu", &eCores, &len, NULL, 0) != 0)
        eCores = 0;

    int migrated = 0;
    uint32_t seen = 0;          // bitmask of every core a thread was seen on
    for (int t = 0; t < TRACE_MAX_THREADS; t++)
    {
        int cores = 0;
        for (int c = 0; c < TRACE_MAX_CORES; c++)
            if (g_coreCount[t].count[c])
            {
                cores++;
                seen |= 1u << c;
            }
        if (cores > 1)
            migrated++;
    }

    // CPU time of all threads / wall time = how many cores were busy on average
    printf("Cores %-8s: team %d, busy cores %.1f (cpu %.3f s / wall %.3f s), migrated threads %d, seen on P [",
           label, g_team, cpuSec / wallSec, cpuSec, wallSec, migrated);
    for (int c = eCores; c < TRACE_MAX_CORES; c++)
        if (seen & (1u << c)) printf(" %d", c);
    printf(" ] E [");
    for (int c = 0; c < eCores; c++)
        if (seen & (1u << c)) printf(" %d", c);
    printf(" ]\n");
}
