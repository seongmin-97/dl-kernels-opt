#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "gpu_matmul.h"

typedef struct
{
    uint32_t M, N, K;
} Dims;

static id<MTLDevice>                gDevice;
static id<MTLCommandQueue>          gQueue;
static id<MTLComputePipelineState>  gPipes[4]; // GPU_NAIVE ~ GPU_SIMDGROUP

static id<MTLComputePipelineState> make_pipeline(id<MTLLibrary> lib, NSString* name)
{
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn)
    {
        fprintf(stderr, "no function: %s\n", name.UTF8String);
        return nil;
    }

    id<MTLComputePipelineState> p = [gDevice newComputePipelineStateWithFunction:fn error:&err];
    if (!p)
    {
        fprintf(stderr, "pipeline fail: %s\n", err.localizedDescription.UTF8String);
    }

    return p;
}

int gpu_init(const char* metalSourcePath)
{
    @autoreleasepool
    {
        gDevice = MTLCreateSystemDefaultDevice();   // get GPU
        gQueue = [gDevice newCommandQueue];         // work Queue

        // .metal 소스를 읽어서 런타임 컴파일
        NSError*  err = nil;
        NSString* src = [NSString stringWithContentsOfFile:@(metalSourcePath) encoding:NSUTF8StringEncoding error:&err];
        if (!src) 
        { 
            fprintf(stderr, "read fail: %s\n", err.localizedDescription.UTF8String); 
            return 0; 
        }

        id<MTLLibrary> lib = [gDevice newLibraryWithSource:src options:nil error:&err];
        if (!lib) 
        { 
            fprintf(stderr, "compile fail: %s\n", err.localizedDescription.UTF8String); 
            return 0; 
        }

        // 커널마다 파이프라인 생성
        NSString* names[4] = { @"matmul_naive", @"matmul_tiled", @"matmul_regtile", @"matmul_simdgroup" };        
        for (int i = 0; i < 4; i++)
        {
            if (!(gPipes[i] = make_pipeline(lib, names[i])))
                return 0;
        }

        return 1;
    }
}

static void encode_mps(id<MTLCommandBuffer> cb, id<MTLBuffer> bA, id<MTLBuffer> bB, id<MTLBuffer> bC, size_t M, size_t N, size_t K)
{
    // 버퍼 + 모양(행, 열, 행 하나의 바이트 수) = MPSMatrix
    MPSMatrixDescriptor* dA = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:K rowBytes:K * sizeof(float) dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor* dB = [MPSMatrixDescriptor matrixDescriptorWithRows:K columns:N rowBytes:N * sizeof(float) dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor* dC = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:N * sizeof(float) dataType:MPSDataTypeFloat32];

    MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:bA descriptor:dA];
    MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:bB descriptor:dB];
    MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:bC descriptor:dC];

    // C = alpha * A * B + beta * C  (BLAS의 sgemm과 같은 형태)
    MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc] 
                                    initWithDevice:gDevice
                                    transposeLeft:NO transposeRight:NO
                                    resultRows:M resultColumns:N interiorColumns:K
                                    alpha:1.0 beta:0.0];

    [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
}

double gpu_matmul(GpuKernel kind, const float* A, const float* B, float* C, size_t M, size_t N, size_t K)
{
    if (kind == GPU_SIMDGROUP && (M % 64 || N % 64 || K % 8))
        return -1;

    @autoreleasepool
    {
        id<MTLBuffer> bA = [gDevice newBufferWithBytes:A length:M * K * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bB = [gDevice newBufferWithBytes:B length:K * N * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC = [gDevice newBufferWithLength:M * N * sizeof(float) options:MTLResourceStorageModeShared];
        Dims dims = { (uint32_t)M, (uint32_t)N, (uint32_t)K };

        id<MTLCommandBuffer> cb = [gQueue commandBuffer];

        if (kind == GPU_MPS)
        {
            encode_mps(cb, bA, bB, bC, M, N, K);
        }
        else
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:gPipes[kind]];   
            [enc setBuffer:bA offset:0 atIndex:0];  // kernel [[buffer(0)]]
            [enc setBuffer:bB offset:0 atIndex:1];
            [enc setBuffer:bC offset:0 atIndex:2];
            [enc setBytes:&dims length:sizeof(dims) atIndex:3]; // 작은 값은 버퍼 없이 바로 전달

            switch (kind)
            {
            case GPU_NAIVE :
            {
                [enc dispatchThreads:MTLSizeMake(N, M, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                break;
            }
            case GPU_TILED :
            {                     // 1 threadsgroup = 16 x 16 block of C
                [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, (M + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                break;
            }
            case GPU_REGTILE:     // threadgroup 1개 = C의 64x64 블록, 스레드 1개 = 4x4
            {
                [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                break;
            }
            case GPU_SIMDGROUP:   // threadgroup 1개 = simdgroup 4개 = C의 64x64 블록
            {
                [enc dispatchThreadgroups:MTLSizeMake(N / 64, M / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                break;
            }
            default:
                break;
            }
    
            [enc endEncoding];
        }



        [cb commit];
        [cb waitUntilCompleted];

        memcpy(C, bC.contents, M * N * sizeof(float));
        return cb.GPUEndTime - cb.GPUStartTime; // gpu work time
    }
}
