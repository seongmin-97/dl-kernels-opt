#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "Matrix.h"
#include "Utils.h"

typedef void (*Func)(void* arg);

double measure_time(Func func, void* arg)
{
    struct timespec start, end;
    timespec_get(&start, TIME_UTC);
    func(arg);
    timespec_get(&end, TIME_UTC);
    return (double)(end.tv_sec - start.tv_sec) + (double)(end.tv_nsec - start.tv_nsec) * 1e-9;
}

static int matmul_tiling_16(const float* A, const float*B, float* C, size_t M, size_t N, size_t K)
{
    return matmul_tiling(A, B, C, M, N, K, 160);
}

typedef struct
{
    float* A; float* B; float* C;
    size_t M; size_t N; size_t K;
} MatmulArgs;

static void run_naive(void* arg)
{
    MatmulArgs* a = (MatmulArgs*)arg;
    matmul_naive(a->A, a->B, a->C, a->M, a->N, a->K);
}

static void run_ikj(void* arg)
{
    MatmulArgs* a = (MatmulArgs*)arg;
    matmul_ikj(a->A, a->B, a->C, a->M, a->N, a->K);
}

static void run_tiling_16(void* arg)
{
    MatmulArgs* a = (MatmulArgs*)arg;
    matmul_tiling_16(a->A, a->B, a->C, a->M, a->N, a->K);
}

static void run_neon_4x16(void* arg)
{
    MatmulArgs* a = (MatmulArgs*)arg;
    matmul_neon_4x16(a->A, a->B, a->C, a->M, a->N, a->K);
}

static void run_packed(void* arg)
{
    MatmulArgs* a = (MatmulArgs*)arg;
    matmul_packed(a->A, a->B, a->C, a->M, a->N, a->K);
}

void batch_matmul_microbenchmark(size_t M, size_t N, size_t K)
{
    float* A = (float*)calloc(M * K, sizeof(float));
    float* B = (float*)calloc(K * N, sizeof(float));
    
    float* C1 = (float*)calloc(M * N, sizeof(float));
    float* C2 = (float*)calloc(M * N, sizeof(float));
    float* C3 = (float*)calloc(M * N, sizeof(float));
    float* C4 = (float*)calloc(M * N, sizeof(float));
    float* C5 = (float*)calloc(M * N, sizeof(float));

    MatmulArgs naive  = { A, B, C1, M, N, K };
    MatmulArgs ikj    = { A, B, C2, M, N, K };
    MatmulArgs tiling = { A, B, C3, M, N, K };
    MatmulArgs neon   = { A, B, C4, M, N, K };  // 4x16 kernel: M % 4 == 0, N % 16 == 0
    MatmulArgs packed = { A, B, C5, M, N, K };  // same 4x16 kernel + packing: M % 4 == 0, N % 16 == 0

    printf("--------------------------------\n");
    printf("Input 1 = %zux%zu, Input 2 = %zux%zu, Output = %zux%zu\n", M, K, K, N, M, N);

    generate_random_data(A, M * K);
    generate_random_data(B, K * N);

    double naiveTime = measure_time(run_naive, &naive);
    double ikjTime = measure_time(run_ikj, &ikj);
    double tilingTime = measure_time(run_tiling_16, &tiling);
    double neonTime = measure_time(run_neon_4x16, &neon);
    double packedTime = measure_time(run_packed, &packed);

    // float summation error grows with K, so the tolerance scales with K
    const double tol = (double)K * FLT_EPSILON;
    int closeIkj = allclose(C2, C1, M * N, tol, tol);
    int closeTiling = allclose(C3, C1, M * N, tol, tol);
    int closeNeon = allclose(C4, C1, M * N, tol, tol);
    int closePacked = allclose(C5, C1, M * N, tol, tol);
    printf("Precision     : IKJ %s, Tiling %s, NEON 4x16 %s, Packed %s (rtol = atol = %.2e)\n",
           closeIkj ? "OK" : "FAIL", closeTiling ? "OK" : "FAIL", closeNeon ? "OK" : "FAIL",
           closePacked ? "OK" : "FAIL", tol);

    // matmul does M*N*K multiply-adds = 2*M*N*K flops
    const double gflop = 2.0 * (double)M * (double)N * (double)K * 1e-9;
    printf("Matmul Navie  : %lf seconds, %8.2lf GFLOPS\n", naiveTime, gflop / naiveTime);
    printf("Matmul IKJ    : %lf seconds, %8.2lf GFLOPS\n", ikjTime, gflop / ikjTime);
    printf("Matmul Tiling : %lf seconds, %8.2lf GFLOPS\n", tilingTime, gflop / tilingTime);
    printf("Matmul NEON   : %lf seconds, %8.2lf GFLOPS\n", neonTime, gflop / neonTime);
    printf("Matmul Packed : %lf seconds, %8.2lf GFLOPS\n", packedTime, gflop / packedTime);

    free(A);
    free(B);
    free(C1);
    free(C2);
    free(C3);
    free(C4);
    free(C5);
}

int main()
{
    srand((unsigned int)time(NULL));

    // (M, N, K): A = M x K, B = K x N  -- sizes from result/SIMDResult.txt
    batch_matmul_microbenchmark(160, 160, 160);
    batch_matmul_microbenchmark(1600, 1600, 1600);
    batch_matmul_microbenchmark(1600, 1600, 6400);
    batch_matmul_microbenchmark(3200, 1600, 12000);
    batch_matmul_microbenchmark(6400, 1600, 1600);
    batch_matmul_microbenchmark(12000, 1600, 3200);
    batch_matmul_microbenchmark(12000, 800, 3200);
    return 0;
}