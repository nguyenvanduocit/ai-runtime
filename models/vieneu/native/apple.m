#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <unistd.h>

// SGEMM for the FP32 codec, including strided attention submatrices.
void vn_mm(const float *x, const float *w, float *out, int m, int n, int k, int ldx, int ldw, int ldo,
           int transpose) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, transpose ? CblasTrans : CblasNoTrans, m, n, k, 1, x, ldx, w,
                ldw, 0, out, ldo);
}

#include "sme.c"

// Single inference thread. All commands finish before the input buffers are reused.
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pipeline;
static id<MTLBuffer> input, output;
int vn_init(const char *src) {
    @autoreleasepool {
        if (pipeline)
            return queue && pipeline.threadExecutionWidth == 32;
        dev = MTLCreateSystemDefaultDevice();
        if (!dev)
            return 0;
        NSError *error = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(src) options:nil error:&error];
        if (lib)
            pipeline = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"project"]
                                                          error:&error];
        if (!pipeline) {
            NSLog(@"Metal: %@", error);
            return 0;
        }
        queue = [dev newCommandQueue];
        return queue != nil && pipeline.threadExecutionWidth == 32;
    }
}
int vn_prefill(const int8_t *x, const int8_t *w, int32_t *out, int m, int n, int k) {
    @autoreleasepool {
        if (!pipeline || !queue || pipeline.threadExecutionWidth != 32 || k % 64)
            return 0;
        if (input.length < m * k)
            input = [dev newBufferWithLength:m * k options:MTLResourceStorageModeShared];
        if (output.length < 4 * m * n)
            output = [dev newBufferWithLength:4 * m * n options:MTLResourceStorageModeShared];
        // Aligned packed projections can share the read-only mapping with Metal.
        // The command completes synchronously while the Rust slice is still borrowed.
        id<MTLBuffer> weights = nil;
        size_t page = getpagesize();
        if (((uintptr_t)w % page) == 0 && (n * k) % page == 0) {
            weights = [dev newBufferWithBytesNoCopy:(void *)w
                                             length:n * k
                                            options:MTLResourceStorageModeShared
                                        deallocator:nil];
        }
        if (!weights)
            weights = [dev newBufferWithBytes:w length:n * k options:MTLResourceStorageModeShared];
        if (!weights || !input || !output)
            return 0;
        memcpy(input.contents, x, m * k);
        unsigned params[3] = {m, n, k};
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc)
            return 0;
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:input offset:0 atIndex:0];
        [enc setBuffer:weights offset:0 atIndex:1];
        [enc setBuffer:output offset:0 atIndex:2];
        [enc setBytes:params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n / 32, (m + 31) / 32, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted)
            return 0;
        memcpy(out, output.contents, 4 * m * n);
        return 1;
    }
}

#include "ane.m"

#include "metal/prefill.m"
