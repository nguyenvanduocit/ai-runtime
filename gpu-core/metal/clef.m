// A thin bridge for gpu-core/metal/clef.metal: shared buffers, and kernels encoded into one
// command buffer. What to compute is decided in Rust (src/clef_gpu.rs).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

@interface ClefGpuState : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic, strong) NSArray<id<MTLComputePipelineState>> *pipelines;
@end
@implementation ClefGpuState
@end

@interface ClefRunState : NSObject
@property(nonatomic, strong) ClefGpuState *gpu;
@property(nonatomic, strong) id<MTLCommandBuffer> command;
@property(nonatomic, strong) id<MTLComputeCommandEncoder> encoder;
@end
@implementation ClefRunState
@end

static void clef_report(char *error, size_t cap, NSString *message) {
    if (error && cap) strlcpy(error, message.UTF8String ?: "Metal error", cap);
}

// The order of `Kernel` in src/clef_gpu.rs.
static NSString *const clef_names[] = {
    @"clef_gemm", @"clef_layer_norm", @"clef_softmax", @"clef_gelu",
    @"clef_add", @"clef_span_mean", @"clef_features", @"clef_logits",
};

void *clef_head_new(const char *source, char *error, size_t cap) {
    @autoreleasepool {
        ClefGpuState *gpu = [ClefGpuState new];
        gpu.device = MTLCreateSystemDefaultDevice();
        gpu.queue = [gpu.device newCommandQueue];
        if (!gpu.queue) {
            clef_report(error, cap, @"no Metal device");
            return NULL;
        }
        NSError *failure = nil;
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion3_1;
        id<MTLLibrary> library = [gpu.device newLibraryWithSource:@(source) options:options error:&failure];
        if (!library) {
            clef_report(error, cap, failure.localizedDescription);
            return NULL;
        }
        NSMutableArray<id<MTLComputePipelineState>> *pipelines = [NSMutableArray new];
        for (size_t i = 0; i < sizeof(clef_names) / sizeof(clef_names[0]); i++) {
            id<MTLFunction> function = [library newFunctionWithName:clef_names[i]];
            id<MTLComputePipelineState> pipeline =
                function ? [gpu.device newComputePipelineStateWithFunction:function error:&failure] : nil;
            if (!pipeline) {
                clef_report(error, cap, [NSString stringWithFormat:@"%@: %@", clef_names[i], failure.localizedDescription]);
                return NULL;
            }
            [pipelines addObject:pipeline];
        }
        gpu.pipelines = pipelines;
        return (__bridge_retained void *)gpu;
    }
}

// A zeroed shared buffer, or NULL.
void *clef_head_buffer(void *gpu, size_t bytes) {
    @autoreleasepool {
        ClefGpuState *g = (__bridge ClefGpuState *)gpu;
        id<MTLBuffer> buffer = [g.device newBufferWithLength:bytes ? bytes : 4 options:MTLResourceStorageModeShared];
        return buffer ? (__bridge_retained void *)buffer : NULL;
    }
}

void *clef_head_contents(void *buffer) {
    return ((__bridge id<MTLBuffer>)buffer).contents;
}

// Releases a GPU, a buffer or a run.
void clef_head_release(void *object) {
    @autoreleasepool {
        id released = (__bridge_transfer id)object;
        (void)released;
    }
}

void *clef_head_begin(void *gpu) {
    @autoreleasepool {
        ClefRunState *run = [ClefRunState new];
        run.gpu = (__bridge ClefGpuState *)gpu;
        run.command = [run.gpu.queue commandBuffer];
        // Serial dispatches: each kernel sees what the one before it wrote.
        run.encoder = [run.command computeCommandEncoder];
        return run.encoder ? (__bridge_retained void *)run : NULL;
    }
}

// `grid` counts threadgroups when `group` > 0, else threads.
void clef_head_dispatch(void *handle, uint32_t kernel, void *const *buffers, const size_t *offsets,
                        uint32_t count, const void *params, size_t params_bytes,
                        const uint32_t *grid, uint32_t group) {
    @autoreleasepool {
        ClefRunState *run = (__bridge ClefRunState *)handle;
        id<MTLComputePipelineState> pipeline = run.gpu.pipelines[kernel];
        [run.encoder setComputePipelineState:pipeline];
        for (uint32_t i = 0; i < count; i++) {
            [run.encoder setBuffer:(__bridge id<MTLBuffer>)buffers[i] offset:offsets[i] atIndex:i];
        }
        [run.encoder setBytes:params length:params_bytes atIndex:8];
        MTLSize size = MTLSizeMake(grid[0], grid[1], 1);
        if (group) {
            [run.encoder dispatchThreadgroups:size threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
        } else {
            NSUInteger width = pipeline.threadExecutionWidth;
            NSUInteger height = pipeline.maxTotalThreadsPerThreadgroup / width;
            [run.encoder dispatchThreads:size threadsPerThreadgroup:MTLSizeMake(width, height, 1)];
        }
    }
}

// Commits, waits, and releases the run.
bool clef_head_finish(void *handle, char *error, size_t cap) {
    @autoreleasepool {
        ClefRunState *run = (__bridge_transfer ClefRunState *)handle;
        [run.encoder endEncoding];
        [run.command commit];
        [run.command waitUntilCompleted];
        if (run.command.status != MTLCommandBufferStatusCompleted) {
            clef_report(error, cap, run.command.error.localizedDescription);
            return false;
        }
        return true;
    }
}
