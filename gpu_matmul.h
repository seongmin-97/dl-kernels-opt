#pragma once
#include <stddef.h>

typedef enum
{
    GPU_NAIVE,
    GPU_TILED,
    GPU_REGTILE,
    GPU_SIMDGROUP,
    GPU_MPS
} GpuKernel;

int gpu_init(const char* mnetalSourcePath);
double gpu_matmul(GpuKernel kind, const float* A, const float* B, float* C, size_t M, size_t N, size_t K);