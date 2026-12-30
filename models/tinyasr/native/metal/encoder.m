#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

// Copied at graph installation. Buffers 0..5 are resources and slot 8 is
// inline parameter storage. The corresponding layouts are in encoder.rs.
typedef struct {
    uint32_t ds, grid, width, threads, count, slots[6], dims[4];
    float factors[4];
} ZapStep;
typedef struct {
    uint32_t t, chunk, left, reserved, dims[4];
    float factors[4];
} ZapParams;

@interface ZapGPU : NSObject
@property(nonatomic,strong) id<MTLDevice> device;
@property(nonatomic,strong) id<MTLCommandQueue> queue;
@property(nonatomic,strong) id<MTLLibrary> library;
@property(nonatomic,strong) NSMutableDictionary *pipelines;
@property(nonatomic,strong) NSMutableArray *program;
@property(nonatomic,strong) NSMutableData *steps;
@property(nonatomic,strong) NSMutableArray *buffers;
@property(nonatomic,strong) NSMutableArray *scratch;
@property(nonatomic) size_t capacity;
@end
@implementation ZapGPU
@end

void *encoder_open(const char *source) {
    @autoreleasepool {
        ZapGPU *gpu = [ZapGPU new];
        gpu.device = MTLCreateSystemDefaultDevice();
        gpu.queue = [gpu.device newCommandQueue];
        if (!gpu.queue) return NULL;
        NSError *err = nil;
        gpu.library = [gpu.device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                              options:nil error:&err];
        if (!gpu.library) {
            NSLog(@"Zapformer shader error: %@",err);
            return NULL;
        }
        gpu.program = [NSMutableArray array];
        gpu.steps = [NSMutableData data];
        gpu.pipelines = [NSMutableDictionary dictionary];
        gpu.buffers = [NSMutableArray array];
        gpu.scratch = [NSMutableArray array];
        return (__bridge_retained void *)gpu;
    }
}
void encoder_free(void *gpu) {
    @autoreleasepool { (void)CFBridgingRelease(gpu); }
}

int encoder_buffer(void *handle, const void *data, size_t len) {
    @autoreleasepool {
        ZapGPU *gpu = (__bridge ZapGPU *)handle;
        if (!len) return 0;
        if (!data) {
            if (gpu.scratch.count != gpu.buffers.count) return 0;
            [gpu.scratch addObject:@(len)];
            [gpu.buffers addObject:NSNull.null];
        } else {
            id<MTLBuffer> buf = [gpu.device newBufferWithBytes:data length:len options:MTLResourceStorageModeShared];
            if (!buf) return 0;
            [gpu.buffers addObject:buf];
        }
        return 1;
    }
}

int encoder_step(void *handle, const char *kernel, const ZapStep *desc) {
    @autoreleasepool {
        ZapGPU *gpu = (__bridge ZapGPU *)handle;
        NSString *key = [NSString stringWithUTF8String:kernel];
        id<MTLComputePipelineState> pipeline = gpu.pipelines[key];
        if (!pipeline) {
            id<MTLFunction> f = [gpu.library newFunctionWithName:key];
            if (!f) return 0;
            NSError *err = nil;
            pipeline = [gpu.device newComputePipelineStateWithFunction:f error:&err];
            if (!pipeline || pipeline.threadExecutionWidth != 32) {
                NSLog(@"%@ pipeline: %@",key,err);
                return 0;
            }
            gpu.pipelines[key] = pipeline;
        }
        if (!desc->ds || !desc->threads || desc->threads > pipeline.maxTotalThreadsPerThreadgroup ||
            desc->count > 6) return 0;
        for (int i=0; i<desc->count; ++i) if (desc->slots[i] >= gpu.buffers.count) return 0;
        [gpu.program addObject:pipeline];
        [gpu.steps appendBytes:desc length:sizeof(*desc)];
        return 1;
    }
}

int encoder_run(void *handle, float *features, size_t rows, unsigned chunk, unsigned left) {
    @autoreleasepool {
        ZapGPU *gpu = (__bridge ZapGPU *)handle;
        if (!rows || rows>1536 || rows%4 || !gpu.program.count) return 0;
        if (rows > gpu.capacity) {
            size_t cap = (rows+127)&~(size_t)127;
            for (NSUInteger i=0; i<gpu.scratch.count; ++i) {
                size_t len = cap * [gpu.scratch[i] unsignedIntegerValue];
                id<MTLBuffer> b = [gpu.device newBufferWithLength:len options:MTLResourceStorageModeShared];
                if (!b) return 0;
                gpu.buffers[i] = b;
            }
            gpu.capacity = cap;
        }
        id<MTLBuffer> io = gpu.buffers[0];
        size_t bytes = rows*256*sizeof(float);
        if (io.length < bytes) return 0;
        memcpy(io.contents,features,bytes);
        id<MTLCommandBuffer> cb = [gpu.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return 0;
        const ZapStep *steps = gpu.steps.bytes;
        for (NSUInteger i=0; i<gpu.program.count; i++) {
            const ZapStep *s = steps+i;
            ZapParams p = {rows/s->ds,chunk/s->ds,left,0};
            memcpy(p.dims,s->dims,sizeof p.dims);
            memcpy(p.factors,s->factors,sizeof p.factors);
            [enc setComputePipelineState:gpu.program[i]];
            for (int j=0; j<s->count; j++) {
                [enc setBuffer:gpu.buffers[s->slots[j]] offset:0 atIndex:j];
            }
            [enc setBytes:&p length:sizeof p atIndex:8];
            MTLSize groups = MTLSizeMake(1,1,1);
            switch (s->grid) {
                case 0: groups.width = (p.t*s->width+s->threads-1)/s->threads; break;
                case 1: groups.width = p.t*s->width; break;
                case 2: groups.width = (p.dims[0]+31)/32; groups.height = (p.t+31)/32; break;
                case 3: groups.width = (s->width+s->threads-1)/s->threads; break;
            }
            [enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(s->threads,1,1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"Zapformer GPU: %@",cb.error);
            return 0;
        }
        const float *output = io.contents;
        for (size_t i=0;i<rows*256;++i) if (!isfinite(output[i])) return 0;
        memcpy(features,output,bytes);
        return 1;
    }
}
