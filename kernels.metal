#include <metal_stdlib>

using namespace metal;

// matmul_tiled
#define T 16

// matmul_regtile
#define BM 64
#define BN 64
#define BK 16
#define TM 4
#define TN 4

struct Dims
{
    uint M; uint N; uint K;
};

kernel void matmul_naive(device const float* A      [[buffer(0)]],
                         device const float* B      [[buffer(1)]],
                         device float*       C      [[buffer(2)]],
                         constant Dims&      dims   [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]])
{
    uint r = gid.y;
    uint c = gid.x;

    if (r >= dims.M || c >= dims.N)
        return;

    float acc = 0.0f;

    for (uint k = 0; k < dims.K; k++)
        acc += A[r * dims.K + k] * B[k * dims.N + c];
    
    C[r * dims.N + c] = acc;
}

kernel void matmul_tiled(device const float* A    [[buffer(0)]],
                         device const float* B    [[buffer(1)]],
                         device float*       C    [[buffer(2)]],
                         constant Dims&      dims [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]],
                         uint2 tid [[thread_position_in_threadgroup]])
{
    // threadgroup memory
    threadgroup float tileA[T][T];
    threadgroup float tileB[T][T];

    uint r = gid.y;
    uint c = gid.x;
    float acc = 0.0f;

    for (uint k0 = 0; k0 < dims.K; k0 += T)
    {
        uint ak = k0 + tid.x;
        uint bk = k0 + tid.y;

        tileA[tid.y][tid.x] = (r < dims.M && ak < dims.K) ? A[r * dims.K + ak] : 0.0f;
        tileB[tid.y][tid.x] = (bk < dims.K && c < dims.N) ? B[bk * dims.N + c] : 0.0f;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0; k < T; k++)
            acc += tileA[tid.y][k] * tileB[k][tid.x];

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r < dims.M && c < dims.N)
        C[r * dims.N + c] = acc;
}

kernel void matmul_regtile(device const float* A    [[buffer(0)]],
                           device const float* B    [[buffer(1)]],
                           device float*       C    [[buffer(2)]],
                           constant Dims&      dims [[buffer(3)]],
                           uint2 tgid [[threadgroup_position_in_grid]],
                           uint2 tid  [[thread_position_in_threadgroup]],
                           uint  tidx [[thread_index_in_threadgroup]])
{
    threadgroup float tileA[BM][BK];
    threadgroup float tileB[BK][BN];

    uint rowBase = tgid.y * BM;
    uint colBase = tgid.x * BN;

    float acc[TM][TN];
    for (uint i = 0; i < TM; i++)
        for (uint j = 0; j < TN; j++)
            acc[i][j] = 0.0f;

    for (uint k0 = 0; k0 < dims.K; k0 += BK)
    {
        // tile elements 1024, thread 256 -> 4 elements per threads
        for (uint e = tidx; e < BM * BK; e += 256)
        {   
            uint rr = e / BK;
            uint kk = e % BK;

            uint r = rowBase + rr;
            uint k = k0 + kk;

            tileA[rr][kk] = (r < dims.M && k < dims.K) ? A[r * dims.K + k] : 0.0f;
        }

        for (uint e = tidx; e < BK * BN; e += 256)
        {
            uint kk = e / BN;
            uint cc = e % BN;

            uint k = k0 + kk; 
            uint c = colBase + cc;
            
            tileB[kk][cc] = (k < dims.K && c < dims.N) ? B[k * dims.N + c] : 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0; k < BK; k++)
        {
            // threadgroup memeory에서 A 4개, B 4개를 레지스터로 -> FMA 16번에 재사용
            float a[TM], b[TN];

            for (uint i = 0; i < TM; i++)
                a[i] = tileA[tid.y + i * 16][k];

            for (uint j = 0; j < TN; j++)
                b[j] = tileB[k][tid.x + j * 16];

            for (uint i = 0; i < TM; i++)
                for (uint j = 0; j < TN; j++)
                    acc[i][j] += a[i] * b[j];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

        for (uint i = 0; i < TM; i++)
            for (uint j = 0; j < TN; j++)
            {
                uint r = rowBase + tid.y + i * 16;
                uint c = colBase + tid.x + j * 16;

                if (r < dims.M && c < dims.N)
                    C[r * dims.N + c] = acc[i][j];
            }
}

// 가정: M, N은 64의 배수, K는 8의 배수 (경계 검사 없음. 호스트에서 크기를 검사한다)
kernel void matmul_simdgroup(device const float* A    [[buffer(0)]],
                             device const float* B    [[buffer(1)]],
                             device float*       C    [[buffer(2)]],
                             constant Dims&      dims [[buffer(3)]],
                             uint2 tgid [[threadgroup_position_in_grid]],
                             uint  sgid [[simdgroup_index_in_threadgroup]])   // 0~3: 몇 번째 simdgroup인가
{
    // 이 simdgroup이 맡은 32x32 블록의 왼쪽 위 좌표
    uint r0 = tgid.y * 64 + (sgid / 2) * 32;
    uint c0 = tgid.x * 64 + (sgid % 2) * 32;

    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 4; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < dims.K; k += 8)
    {
        simdgroup_float8x8 a[4], b[4];
        // A[r0+8i .. +7][k .. k+7] 로드. 마지막 인자는 행 하나의 원소 수(stride)
        for (uint i = 0; i < 4; i++)
            simdgroup_load(a[i], A + (r0 + i * 8) * dims.K + k, dims.K);
        // B[k .. k+7][c0+8j .. +7] 로드
        for (uint j = 0; j < 4; j++)
            simdgroup_load(b[j], B + k * dims.N + c0 + j * 8, dims.N);

        // a 하나를 4번, b 하나를 4번 재사용
        for (uint i = 0; i < 4; i++)
            for (uint j = 0; j < 4; j++)
                simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }

    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 4; j++)
            simdgroup_store(acc[i][j], C + (r0 + i * 8) * dims.N + c0 + j * 8, dims.N);
}