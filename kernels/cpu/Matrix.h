#pragma once
#include <stddef.h>

int matmul_naive(const float* A, const float* B, float* C, size_t M, size_t N, size_t K);
int matmul_ikj(const float* A, const float* B, float* C, size_t M, size_t N, size_t K);
int matmul_tiling(const float* A, const float* B, float* C, size_t M, size_t N, size_t K, size_t tileSize);
void matmul_neon_4x16(const float* A, const float* B, float* C, size_t M, size_t N, size_t K);
void matmul_packed(const float* A, const float* B, float* C, size_t M, size_t N, size_t K);
int mamul_ikj_omp(const float* A, const float* B, float* C, size_t M, size_t N, size_t K);
void matmul_packed_omp(const float* A, const float* B, float* C, size_t M, size_t N, size_t K);
void matmul_neon_4x16_omp(const float* A, const float* B, float* C, size_t M, size_t N, size_t K);
