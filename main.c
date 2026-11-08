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

static int matmul_tiling_16(const float* A, const float*B, float* C, size_t N, size_t M, size_t K)
{
    return matmul_tiling(A, B, C, N, M, K, 160);
}

typedef struct
{
    float* A; float* B; float* C;
    size_t N; size_t M; size_t K;
} MatmulArgs;

static void run_naive(void* arg)
{
    MatmulArgs* a = (MatmulArgs*)arg;
    matmul_naive(a->A, a->B, a->C, a->N, a->M, a->K);
}

static void run_ikj(void* arg)
{
    MatmulArgs* a = (MatmulArgs*)arg;
    matmul_ikj(a->A, a->B, a->C, a->N, a->M, a->K);
}

static void run_tiling_16(void* arg)
{
    MatmulArgs* a = (MatmulArgs*)arg;
    matmul_tiling_16(a->A, a->B, a->C, a->N, a->M, a->K);
}

void batch_matmul_microbenchmark(size_t N, size_t M, size_t K)
{
    float* A = (float*)calloc(N * K, sizeof(float));
    float* B = (float*)calloc(K * M, sizeof(float));
    
    float* C1 = (float*)calloc(N * M, sizeof(float));
    float* C2 = (float*)calloc(N * M, sizeof(float));
    float* C3 = (float*)calloc(N * M, sizeof(float));

    MatmulArgs naive  = { A, B, C1, N, M, K };
    MatmulArgs ikj    = { A, B, C2, N, M, K };
    MatmulArgs tiling = { A, B, C3, N, M, K };

    printf("--------------------------------\n");
    printf("Input 1 = %zux%zu, Input 2 = %zux%zu, Output = %zux%zu\n", N, K, K, M, N, M);

    // 1) correctness : integer inputs -> no rounding, results must match exactly
    generate_random_int_data(A, N * K);
    generate_random_int_data(B, K * M);

    run_naive(&naive);
    run_ikj(&ikj);
    run_tiling_16(&tiling);

    int exactIkj = compare_exact(C1, C2, N * M);
    int exactTiling = compare_exact(C1, C3, N * M);
    printf("Exact check   : IKJ %s, Tiling %s\n", exactIkj ? "OK" : "FAIL", exactTiling ? "OK" : "FAIL");

    // 2) timing + precision : random float inputs, naive as reference
    generate_random_data(A, N * K);
    generate_random_data(B, K * M);

    double naiveTime = measure_time(run_naive, &naive);
    double ikjTime = measure_time(run_ikj, &ikj);
    double tilingTime = measure_time(run_tiling_16, &tiling);

    // float summation error grows with K, so the tolerance scales with K
    const double tol = (double)K * FLT_EPSILON;
    double errIkj = max_rel_error(C1, C2, N * M);
    double errTiling = max_rel_error(C1, C3, N * M);
    printf("Precision     : IKJ %.2e %s, Tiling %.2e %s (tol %.2e)\n",
           errIkj, errIkj <= tol ? "OK" : "FAIL", errTiling, errTiling <= tol ? "OK" : "FAIL", tol);

    // matmul does N*M*K multiply-adds = 2*N*M*K flops
    const double gflop = 2.0 * (double)N * (double)M * (double)K * 1e-9;
    printf("Matmul Navie  : %lf seconds, %8.2lf GFLOPS\n", naiveTime, gflop / naiveTime);
    printf("Matmul IKJ    : %lf seconds, %8.2lf GFLOPS\n", ikjTime, gflop / ikjTime);
    printf("Matmul Tiling : %lf seconds, %8.2lf GFLOPS\n", tilingTime, gflop / tilingTime);


    free(A);
    free(B);
    free(C1);
    free(C2);
    free(C3);
}

int main()
{
    srand((unsigned int)time(NULL));

    batch_matmul_microbenchmark(160, 160, 160);
    batch_matmul_microbenchmark(1600, 1600, 1600);
    batch_matmul_microbenchmark(1600, 1600, 6400);
    batch_matmul_microbenchmark(3200, 1600, 12000);
    
    return 0;
}