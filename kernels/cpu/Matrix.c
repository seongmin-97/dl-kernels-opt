#include <string.h>
#include <stdlib.h>

#include <arm_neon.h>
#include <omp.h>

#include "Matrix.h"
#include "Utils.h"

#define MR 4        // micro-kernel row                                         (M_Register)
#define NR 16       // micro-kernel col                                         (N_Register)
#define MC 128      // A block row : MC * KC * 4B = 128KB                       (M_Cache)
#define KC 256      // K-direction block : B piece KC * NR * 4B = 16KB (L1)     (K_Cache)
#define NC 1024     // B block col : KC * NC * 4B = 1MB (L2)                    (N_Cache)

int matmul_naive(const float* A, const float* B, float* C, size_t M, size_t N, size_t K)
{
    // A.shape = M x K, B.shape = K x N
    // C.shape = M x N
    memset(C, 0, sizeof(float) * M * N);
    
    for (int r = 0; r < M; r++)
        for (int c = 0; c < N ; c++)
            for (int k = 0; k < K; k++)
                C[r * N + c] += A[r * K + k] * B[k * N + c];

    return 1;
}

int matmul_ikj(const float* A, const float* B, float* C, size_t M, size_t N, size_t K)
{
    // A.shape = M x K, B.shape = K x N
    // C.shape = M x N
    memset(C, 0, sizeof(float) * M * N);

    for (int r = 0; r < M; r++)
        for (int k = 0; k < K; k++)
            for (int c = 0; c < N ; c++)
                C[r * N + c] += A[r * K + k] * B[k * N + c];

    return 1;
}

int matmul_tiling(const float* A, const float* B, float* C, size_t M, size_t N, size_t K, size_t tileSize)
{
    // A.shape = M x K, B.shape = K x N
    // C.shape = M x N
    memset(C, 0, sizeof(float) * M * N);

    float* blockA = (float*)calloc(tileSize * tileSize, sizeof(float));
    float* blockB = (float*)calloc(tileSize * tileSize, sizeof(float));
    float* blockC = (float*)calloc(tileSize * tileSize, sizeof(float));

    if (!blockA || !blockB || !blockC)
    {
        free(blockA); free(blockB); free(blockC);
        return 0;
    }

    for (int bR = 0; bR < M; bR += tileSize)
        for (int bC = 0; bC < N; bC += tileSize)
            for (int bK = 0; bK < K; bK += tileSize)
            {
                // share memory
                for (int tR = 0; tR < tileSize; tR++)
                    for (int tC = 0; tC < tileSize; tC++)
                    {
                        blockA[tR * tileSize + tC] = A[(bR + tR) * K + bK + tC];
                        blockB[tR * tileSize + tC] = B[(bK + tR) * N + bC + tC];
                    }

                matmul_ikj(blockA, blockB, blockC, tileSize, tileSize, tileSize);
                
                for (int tR = 0; tR < tileSize; tR++)
                    for (int tC = 0; tC < tileSize; tC++)
                        C[(bR + tR) * N + bC + tC] += blockC[tR * tileSize + tC];

                memset(blockC, 0, sizeof(float) * tileSize * tileSize);
            }

    free(blockA);
    free(blockB);
    free(blockC);

    return 1;
}

static void kernel_4x16(const float* A, const float* B, float* C, size_t N, size_t K, size_t r, size_t c)
{
    float32x4_t acc[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            acc[i][j] = vdupq_n_f32(0.0f);

    for (size_t k = 0; k < K; k++)
    {
        const float* b = &B[k * N + c];
        float32x4_t b0 = vld1q_f32(b);
        float32x4_t b1 = vld1q_f32(b + 4);
        float32x4_t b2 = vld1q_f32(b + 8);
        float32x4_t b3 = vld1q_f32(b + 12);

        float aCol[4] = { A[(r + 0) * K + k], A[(r + 1) * K + k],
                          A[(r + 2) * K + k], A[(r + 3) * K + k]};

        float32x4_t av = vld1q_f32(aCol);

        acc[0][0] = vfmaq_laneq_f32(acc[0][0], b0, av, 0);
        acc[0][1] = vfmaq_laneq_f32(acc[0][1], b1, av, 0);
        acc[0][2] = vfmaq_laneq_f32(acc[0][2], b2, av, 0);
        acc[0][3] = vfmaq_laneq_f32(acc[0][3], b3, av, 0);
        acc[1][0] = vfmaq_laneq_f32(acc[1][0], b0, av, 1);
        acc[1][1] = vfmaq_laneq_f32(acc[1][1], b1, av, 1);
        acc[1][2] = vfmaq_laneq_f32(acc[1][2], b2, av, 1);
        acc[1][3] = vfmaq_laneq_f32(acc[1][3], b3, av, 1);
        acc[2][0] = vfmaq_laneq_f32(acc[2][0], b0, av, 2);
        acc[2][1] = vfmaq_laneq_f32(acc[2][1], b1, av, 2);
        acc[2][2] = vfmaq_laneq_f32(acc[2][2], b2, av, 2);
        acc[2][3] = vfmaq_laneq_f32(acc[2][3], b3, av, 2);
        acc[3][0] = vfmaq_laneq_f32(acc[3][0], b0, av, 3);
        acc[3][1] = vfmaq_laneq_f32(acc[3][1], b1, av, 3);
        acc[3][2] = vfmaq_laneq_f32(acc[3][2], b2, av, 3);
        acc[3][3] = vfmaq_laneq_f32(acc[3][3], b3, av, 3);
    }

        // k 루프가 끝난 뒤 C에 한 번만 스토어 (K 전체를 다 더했으므로 += 가 아니라 =)
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            vst1q_f32(&C[(r + i) * N + c + j * 4], acc[i][j]);
}

void matmul_neon_4x16(const float* A, const float* B, float* C, size_t M, size_t N, size_t K)
{
    // 블록마다 C를 통째로 덮어쓰므로 memset이 필요 없다
    for (size_t r = 0; r < M; r += 4)
        for (size_t c = 0; c < N; c += 16)
            kernel_4x16(A, B, C, N, K, r, c);
}

static size_t min_sz(size_t a, size_t b)
{
    return a < b ? a : b;
}

// ic : m-direction start loc
// pc : k-direction start loc
// mc : m_cache size
// kc : k_cache size
static void pack_A(const float* A, float* packA, size_t K, size_t ic, size_t pc, size_t mc, size_t kc)
{
    for (size_t ir = 0; ir < mc; ir += MR)
        for (size_t k = 0; k < kc; k++)
            for (size_t i = 0; i < MR; i++)
                *packA++ = A[(ic + ir + i) * K + pc + k];
}

// pc : k-direction start loc
// jc : n-direction start loc
// kc : k_cache size
// nc : n_cache size
static void pack_B(const float* B, float* packB, size_t N, size_t pc, size_t jc, size_t kc, size_t nc)
{
    for (size_t jr = 0; jr < nc; jr += NR)
        for (size_t k = 0; k < kc; k++)
            for (size_t j = 0; j < NR; j++)
                *packB++ = B[(pc + k) * N + jc + jr + j];
}

static void kernel_4x16_packed(const float* a, const float* b, float* C, size_t N, size_t kc)
{
    float32x4_t acc[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            acc[i][j] = vdupq_n_f32(0.0f);

    for (size_t k = 0; k < kc; k++)
    {
        float32x4_t b0 = vld1q_f32(b);
        float32x4_t b1 = vld1q_f32(b + 4);
        float32x4_t b2 = vld1q_f32(b + 8);
        float32x4_t b3 = vld1q_f32(b + 12);
        float32x4_t av = vld1q_f32(a);

        acc[0][0] = vfmaq_laneq_f32(acc[0][0], b0, av, 0);
        acc[0][1] = vfmaq_laneq_f32(acc[0][1], b1, av, 0);
        acc[0][2] = vfmaq_laneq_f32(acc[0][2], b2, av, 0);
        acc[0][3] = vfmaq_laneq_f32(acc[0][3], b3, av, 0);
        acc[1][0] = vfmaq_laneq_f32(acc[1][0], b0, av, 1);
        acc[1][1] = vfmaq_laneq_f32(acc[1][1], b1, av, 1);
        acc[1][2] = vfmaq_laneq_f32(acc[1][2], b2, av, 1);
        acc[1][3] = vfmaq_laneq_f32(acc[1][3], b3, av, 1);
        acc[2][0] = vfmaq_laneq_f32(acc[2][0], b0, av, 2);
        acc[2][1] = vfmaq_laneq_f32(acc[2][1], b1, av, 2);
        acc[2][2] = vfmaq_laneq_f32(acc[2][2], b2, av, 2);
        acc[2][3] = vfmaq_laneq_f32(acc[2][3], b3, av, 2);
        acc[3][0] = vfmaq_laneq_f32(acc[3][0], b0, av, 3);
        acc[3][1] = vfmaq_laneq_f32(acc[3][1], b1, av, 3);
        acc[3][2] = vfmaq_laneq_f32(acc[3][2], b2, av, 3);
        acc[3][3] = vfmaq_laneq_f32(acc[3][3], b3, av, 3);

        a += MR;
        b += NR;
    }

    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
        {
            float* p = &C[i * N + j * 4];
            vst1q_f32(p, vaddq_f32(vld1q_f32(p), acc[i][j]));
        }
}

void matmul_packed(const float* A, const float* B, float* C, size_t M, size_t N, size_t K)
{
    float* packA = (float*)malloc(sizeof(float) * MC * KC);
    float* packB = (float*)malloc(sizeof(float) * KC * NC);

    memset(C, 0, sizeof(float) * M * N);

    for (size_t jc = 0; jc < N; jc += NC)
    {
        size_t nc = min_sz(NC, N - jc);
        for (size_t pc = 0; pc < K; pc += KC)
        {
            size_t kc = min_sz(KC, K - pc);
            pack_B(B, packB, N, pc, jc, kc, nc);
            
            for (size_t ic = 0; ic < M; ic += MC)
            {
                size_t mc = min_sz(MC, M - ic);
                pack_A(A, packA, K, ic, pc, mc, kc); // 이 A 블록은 아래 jr 루프 전체에서 재사용

                for (size_t jr = 0; jr < nc; jr += NR)
                    for (size_t ir = 0; ir < mc; ir += MR)
                        kernel_4x16_packed(&packA[ir * kc], &packB[jr * kc], &C[(ic + ir) * N + jc + jr], N, kc);
            }
        }
    }

    free(packA);
    free(packB);
}

int mamul_ikj_omp(const float* A, const float* B, float* C, size_t M, size_t N, size_t K)
{
    // A.shape = M x K, B.shape = K x N
    // C.shape = M x N
    memset(C, 0, sizeof(float) * M * N);

    #pragma omp parallel for schedule(runtime)
    for (int r = 0; r < M; r++)
    {
        core_trace_mark();  // record which core this thread is on (output only)
        for (int k = 0; k < K; k++)
            for (int c = 0; c < N ; c++)
                C[r * N + c] += A[r * K + k] * B[k * N + c];
    }

    return 1;
}

void matmul_neon_4x16_omp(const float* A, const float* B, float* C, size_t M, size_t N, size_t K)
{
    #pragma omp parallel for schedule(runtime)
    for (size_t r = 0; r < M; r += 4)
    {
        core_trace_mark();  // record which core this thread is on (output only)
        for (size_t c = 0; c < N; c += 16)
            kernel_4x16(A, B, C, N, K, r, c);
    }
}

void matmul_packed_omp(const float* A, const float* B, float* C, size_t M, size_t N, size_t K)
{
    float* packB = (float*)malloc(sizeof(float) * KC * NC);

    memset(C, 0, sizeof(float) * M * N);

    for (size_t jc = 0; jc < N; jc += NC)
    {
        size_t nc = min_sz(NC, N - jc);
        for (size_t pc = 0; pc < K; pc += KC)
        {
            size_t kc = min_sz(KC, K - pc);
            pack_B(B, packB, N, pc, jc, kc, nc);
            
            #pragma omp parallel
            {
                float* packA = (float*)malloc(sizeof(float) * MC * KC);

                #pragma omp for schedule(runtime)
                for (size_t ic = 0; ic < M; ic += MC)
                {
                    core_trace_mark();  // record which core this thread is on (output only)
                    size_t mc = min_sz(MC, M - ic);
                    pack_A(A, packA, K, ic, pc, mc, kc); // 이 A 블록은 아래 jr 루프 전체에서 재사용

                    for (size_t jr = 0; jr < nc; jr += NR)
                        for (size_t ir = 0; ir < mc; ir += MR)
                            kernel_4x16_packed(&packA[ir * kc], &packB[jr * kc], &C[(ic + ir) * N + jc + jr], N, kc);
                }
                free(packA);
            }
        }
    }

    free(packB);
}
