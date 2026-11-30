#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "Bench.h"
#include "Matrix.h"
#include "gpu_matmul.h"

// Experiment settings only. The measuring / checking / printing lives in Bench.c.

// ---- kernels ----

static int matmul_tiling_16(const float* A, const float*B, float* C, size_t M, size_t N, size_t K)
{
    return matmul_tiling(A, B, C, M, N, K, 160);
}

DEFINE_RUN(naive,         matmul_naive)
DEFINE_RUN(ikj,           matmul_ikj)
DEFINE_RUN(tiling_16,     matmul_tiling_16)
DEFINE_RUN(neon_4x16,     matmul_neon_4x16)
DEFINE_RUN(packed,        matmul_packed)
DEFINE_RUN(ikj_omp,       mamul_ikj_omp)
DEFINE_RUN(neon_4x16_omp, matmul_neon_4x16_omp)
DEFINE_RUN(packed_omp,    matmul_packed_omp)

// GPU: gpu_matmul returns the GPU execution time (buffer creation and copies excluded),
// or a negative value when the kernel does not support the shape (reported as skipped)
#define DEFINE_GPU_RUN(name, kind)                                              \
    static void run_gpu_##name(void* arg)                                       \
    {                                                                           \
        MatmulArgs* a = (MatmulArgs*)arg;                                       \
        a->time = gpu_matmul(kind, a->A, a->B, a->C, a->M, a->N, a->K);         \
    }

DEFINE_GPU_RUN(naive,     GPU_NAIVE)
DEFINE_GPU_RUN(tiled,     GPU_TILED)
DEFINE_GPU_RUN(regtile,   GPU_REGTILE)
DEFINE_GPU_RUN(simdgroup, GPU_SIMDGROUP)
DEFINE_GPU_RUN(mps,       GPU_MPS)

// kernels/gpu/kernels.metal is read at run time: run the program from the project root
static int gpu_setup(void)
{
    return gpu_init("kernels/gpu/kernels.metal");
}

// NEON / Packed (4x16 kernel) assume M % 4 == 0, N % 16 == 0
static const Kernel serialKernels[] = {
    { "Navie",  "Naive",     run_naive,     1, 0 },    // reference
    { "IKJ",    "IKJ",       run_ikj,       0, 0 },
    { "Tiling", "Tiling",    run_tiling_16, 0, 0 },
    { "NEON",   "NEON 4x16", run_neon_4x16, 0, 0 },
    { "Packed", "Packed",    run_packed,    0, 0 },
};

// reference: single-thread ikj via refRun (naive is too slow for the large sizes)
static const Kernel ompKernels[] = {
    { "IKJ",    "IKJ",       run_ikj_omp,       0, 0 },
    { "NEON",   "NEON 4x16", run_neon_4x16_omp, 0, 0 },
    { "Packed", "Packed",    run_packed_omp,    0, 0 },
};

// reference: single-thread ikj via refRun. selfTimed = 1: GPU time, not the wall time of the call
// SIMDgrp assumes M, N % 64 == 0 and K % 8 == 0 (skipped otherwise)
static const Kernel gpuKernels[] = {
    { "Naive",   "Naive",     run_gpu_naive,     0, 1 },
    { "Tiled",   "Tiled",     run_gpu_tiled,     0, 1 },
    { "RegTile", "RegTile",   run_gpu_regtile,   0, 1 },
    { "SIMDgrp", "SIMDgroup", run_gpu_simdgroup, 0, 1 },
    { "MPS",     "MPS",       run_gpu_mps,       0, 1 },
};

// ---- shapes (M, N, K): A = M x K, B = K x N ----

static const Shape serialShapes[] = {    // sizes from result/SIMDResult.txt
    { 160, 160, 160 }, { 1600, 1600, 1600 }, { 1600, 1600, 6400 }, { 3200, 1600, 12000 },
    { 6400, 1600, 1600 }, { 12000, 1600, 3200 }, { 12000, 800, 3200 },
};
static const Shape ompShapes[]   = { { 1600, 1600, 1600 }, { 6400, 1600, 1600 }, { 12000, 800, 3200 } };
static const Shape schedShapes[] = { { 1600, 1600, 1600 }, { 6400, 1600, 1600 } };
static const Shape gpuShapes[]   = {     // 1000: not a multiple of the 16x16 threadgroup (boundary check)
    { 160, 160, 160 }, { 1000, 1000, 1000 }, { 1600, 1600, 1600 }, { 2048, 2048, 2048 },
    { 6400, 1600, 1600 }, { 12000, 800, 3200 },
};

// ---- OpenMP settings to sweep ----

static const int ompThreadCounts[] = { 1, 2, 4, 6, 8, 10 };

static const Schedule ompSchedules[] = {
    { omp_sched_static, 0 }, { omp_sched_static, 16 },
    { omp_sched_dynamic, 1 }, { omp_sched_dynamic, 4 }, { omp_sched_dynamic, 16 }, { omp_sched_dynamic, 64 },
    { omp_sched_guided, 0 },
};

// what one loop iteration is in each OpenMP kernel, so the chunk size can be read in rows
static void print_iterations(const Shape* s)
{
    printf("Iterations    : IKJ %zu (1 row each), NEON %zu (4 rows each), Packed %zu per pc block (%d rows each)\n",
           s->M, s->M / 4, (s->M + 127) / 128, 128);
}

// ---- experiments ----

static const Experiment experiments[] = {
    {
        .mode = "serial", .inAll = 1,
        .banner = "--------------------------------", .title = "",
        .shapes = serialShapes, .nShapes = ARRAY_SIZE(serialShapes),
        .kernels = serialKernels, .nKernels = ARRAY_SIZE(serialKernels),
        .repeat = 1,
        .sweep = SWEEP_NONE,
    },
    {
        .mode = "omp", .inAll = 1,
        .banner = "================================", .title = "OpenMP ",
        .shapes = ompShapes, .nShapes = ARRAY_SIZE(ompShapes),
        .kernels = ompKernels, .nKernels = ARRAY_SIZE(ompKernels), .refRun = run_ikj,
        .repeat = 1, .traceCores = 1,
        .sweep = SWEEP_THREADS, .threadCounts = ompThreadCounts, .nThreadCounts = ARRAY_SIZE(ompThreadCounts),
    },
    {
        .mode = "sched", .inAll = 0,       // slow, run on demand only
        .banner = "================================", .title = "OpenMP schedule ",
        .shapes = schedShapes, .nShapes = ARRAY_SIZE(schedShapes),
        .kernels = ompKernels, .nKernels = ARRAY_SIZE(ompKernels), .refRun = run_ikj,
        .repeat = 3,                        // differences between schedules are small, keep the best of 3
        .sweep = SWEEP_SCHEDULES, .schedules = ompSchedules, .nSchedules = ARRAY_SIZE(ompSchedules),
        .threads = 0,                       // all cores (4 P + 6 E): where load balancing matters
        .printInfo = print_iterations,
    },
    {
        .mode = "gpu", .inAll = 0,          // run on demand only for now
        .banner = "================================", .title = "GPU ",
        .shapes = gpuShapes, .nShapes = ARRAY_SIZE(gpuShapes),
        .kernels = gpuKernels, .nKernels = ARRAY_SIZE(gpuKernels), .refRun = run_ikj,
        .repeat = 3,                        // the first call also pays one-time GPU setup, keep the best
        .sweep = SWEEP_NONE,
        .setup = gpu_setup,
    },
};

// Usage: ./build/matmul [serial | omp | sched | gpu | all]   (default: all = serial + omp)
int main(int argc, char** argv)
{
    srand((unsigned int)time(NULL));

    const char* mode = argc > 1 ? argv[1] : "all";
    for (size_t i = 0; i < ARRAY_SIZE(experiments); i++)
    {
        const Experiment* e = &experiments[i];
        if (strcmp(mode, e->mode) == 0 || (strcmp(mode, "all") == 0 && e->inAll))
            bench_experiment(e);
    }
    return 0;
}
