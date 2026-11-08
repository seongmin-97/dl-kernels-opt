#pragma once
#include <stddef.h>

int matmul_naive(const float* A, const float* B, float* C, size_t N, size_t M, size_t K);
int matmul_ikj(const float* A, const float* B, float* C, size_t N, size_t M, size_t K);
int matmul_tiling(const float* A, const float* B, float* C, size_t N, size_t M, size_t K, size_t tileSize);