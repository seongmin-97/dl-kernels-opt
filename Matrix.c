#include <string.h>
#include <stdlib.h>

#include "Matrix.h"

int matmul_naive(const float* A, const float* B, float* C, size_t N, size_t M, size_t K)
{
    // A.shape = N x K, B.shape = K x M
    // C.shape = N x M
    memset(C, 0, sizeof(float) * N * M);
    
    for (int r = 0; r < N; r++)
        for (int c = 0; c < M ; c++)
            for (int k = 0; k < K; k++)
                C[r * M + c] += A[r * K + k] * B[k * M + c];

    return 1;
}

int matmul_ikj(const float* A, const float* B, float* C, size_t N, size_t M, size_t K)
{
    // A.shape = N x K, B.shape = K x M
    // C.shape = N x M
    memset(C, 0, sizeof(float) * N * M);

    for (int r = 0; r < N; r++)
        for (int k = 0; k < K; k++)
            for (int c = 0; c < M ; c++)
                C[r * M + c] += A[r * K + k] * B[k * M + c];

    return 1;
}

int matmul_tiling(const float* A, const float* B, float* C, size_t N, size_t M, size_t K, size_t tileSize)
{
    // A.shape = N x K, B.shape = K x M
    // C.shape = N x M
    memset(C, 0, sizeof(float) * N * M);

    float* blockA = (float*)calloc(tileSize * tileSize, sizeof(float));
    float* blockB = (float*)calloc(tileSize * tileSize, sizeof(float));
    float* blockC = (float*)calloc(tileSize * tileSize, sizeof(float));

    if (!blockA || !blockB || !blockC)
    {
        free(blockA); free(blockB); free(blockC);
        return 0;
    }

    for (int bR = 0; bR < N; bR += tileSize)
        for (int bC = 0; bC < M; bC += tileSize)
            for (int bK = 0; bK < K; bK += tileSize)
            {
                // share memory
                for (int tR = 0; tR < tileSize; tR++)
                    for (int tC = 0; tC < tileSize; tC++)
                    {
                        blockA[tR * tileSize + tC] = A[(bR + tR) * K + bK + tC];
                        blockB[tR * tileSize + tC] = B[(bK + tR) * M + bC + tC];
                    }

                // matmul (ikj)
                for (int r = 0; r < tileSize; r++)
                    for (int k = 0; k < tileSize; k++)
                        for (int c = 0; c < tileSize; c++)
                            blockC[r * tileSize + c] += blockA[r * tileSize + k] * blockB[k * tileSize + c];
            
                
                for (int tR = 0; tR < tileSize; tR++)
                    for (int tC = 0; tC < tileSize; tC++)
                        C[(bR + tR) * M + bC + tC] += blockC[tR * tileSize + tC];

                memset(blockC, 0, sizeof(float) * tileSize * tileSize);
            }

    free(blockA);
    free(blockB);
    free(blockC);

    return 1;
}