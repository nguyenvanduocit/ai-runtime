#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <unistd.h>

enum Kernel { Rms, Scale, Global, Matmul, Split, Attention, Row, Add, Gate, Down, Count };
enum Scratch { Hidden, Temp, Ranges, Factors, Bytes, Raw, Cache, Slots };

@interface VNGraph : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> kernels[Count];
    id<MTLBuffer> weights, rope, scratch[Slots];
    size_t offsets[12][16], capacity;
}
@end
@implementation VNGraph
@end

void *vn_graph_open(const char *source, const void *map, size_t len, const size_t *offsets,
                    const float *table) {
    @autoreleasepool {
        VNGraph *g = [VNGraph new];
        g->device = MTLCreateSystemDefaultDevice();
        g->queue = [g->device newCommandQueue];
        if (!g->queue || len % getpagesize() || (uintptr_t)map % getpagesize()) return NULL;
        NSError *err = nil;
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.fastMathEnabled = NO;
        id<MTLLibrary> lib = [g->device newLibraryWithSource:@(source) options:options error:&err];
        if (!lib) { NSLog(@"VieNeu Metal: %@", err); return NULL; }
        NSString *names[] = {@"rms_range", @"global_scale", @"encode_global", @"project",
                             @"split_rope", @"causal", @"encode_row", @"residual", @"swiglu",
                             @"encode_down"};
        for (int i=0; i<Count; ++i) {
            id<MTLFunction> f = [lib newFunctionWithName:names[i]];
            if (!f) return NULL;
            g->kernels[i] = [g->device newComputePipelineStateWithFunction:f error:&err];
            if (!g->kernels[i] || g->kernels[i].threadExecutionWidth != 32 ||
                g->kernels[i].maxTotalThreadsPerThreadgroup < 128) {
                NSLog(@"VieNeu Metal %@: %@", names[i], err);
                return NULL;
            }
        }
        // Rust owns the read-only mapping for the full lifetime of this graph.
        g->weights = [g->device newBufferWithBytesNoCopy:(void *)map length:len
                      options:MTLResourceStorageModeShared deallocator:nil];
        g->rope = [g->device newBufferWithBytes:table length:1024*32*2*sizeof(float)
                   options:MTLResourceStorageModeShared];
        if (!g->weights || !g->rope) return NULL;
        memcpy(g->offsets, offsets, sizeof(g->offsets));
        return (__bridge_retained void *)g;
    }
}

void vn_graph_close(void *ptr) { @autoreleasepool { (void)CFBridgingRelease(ptr); } }

static BOOL reserveRows(VNGraph *g, size_t rows) {
    if (rows <= g->capacity) return YES;
    const size_t stride[Slots] = {768*4, 3072*4, 8, 8, 3072, 6144*4, 12*2*256*4};
    // Grow geometrically to avoid replacing every buffer on slightly longer prompts.
    size_t cap = 128;
    while (cap < rows) cap *= 2;
    g->capacity = 0;
    for (int i=0; i<Slots; i++) {
        MTLResourceOptions storage = (i==Hidden || i==Cache) ? MTLResourceStorageModeShared
                                                           : MTLResourceStorageModePrivate;
        g->scratch[i] = [g->device newBufferWithLength:cap*stride[i] options:storage];
        if (!g->scratch[i]) return NO;
    }
    g->capacity = cap;
    return YES;
}

typedef id<MTLComputeCommandEncoder> Encoder;
static void dispatch(Encoder e, VNGraph *g, enum Kernel kernel, size_t groups, size_t threads) {
    [e setComputePipelineState:g->kernels[kernel]];
    [e dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
}
static void projectRows(Encoder e, VNGraph *g, size_t *w, uint32_t m, uint32_t n, uint32_t k) {
    const uint32_t dims[] = {m,n,k};
    [e setComputePipelineState:g->kernels[Matmul]];
    [e setBuffer:g->scratch[Bytes] offset:0 atIndex:0];
    [e setBuffer:g->weights offset:w[0] atIndex:1];
    [e setBuffer:g->scratch[Raw] offset:0 atIndex:2];
    [e setBytes:dims length:sizeof(dims) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(n/32,(m+31)/32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    // Consumers dequantize in place as part of RoPE, SwiGLU or residual addition.
    [e setBuffer:g->scratch[Raw] offset:0 atIndex:0];
    [e setBuffer:g->weights offset:w[1] atIndex:1];
    [e setBuffer:g->weights offset:w[2] atIndex:2];
    [e setBuffer:g->scratch[Factors] offset:0 atIndex:3];
}
static void normInput(Encoder e, VNGraph *g, size_t offset, uint32_t m) {
    [e setBuffer:g->scratch[Hidden] offset:0 atIndex:0];
    [e setBuffer:g->weights offset:offset atIndex:1];
    [e setBuffer:g->scratch[Temp] offset:0 atIndex:2];
    [e setBuffer:g->scratch[Ranges] offset:0 atIndex:3];
    dispatch(e,g,Rms,m,32);
    [e setBuffer:g->scratch[Ranges] offset:0 atIndex:0];
    [e setBuffer:g->scratch[Factors] offset:0 atIndex:1];
    [e setBytes:&m length:sizeof(m) atIndex:2];
    dispatch(e,g,Scale,1,32);
    [e setBuffer:g->scratch[Temp] offset:0 atIndex:0];
    [e setBuffer:g->scratch[Bytes] offset:0 atIndex:2];
    dispatch(e,g,Global,m*6,128);
}
static void residualRows(Encoder e, VNGraph *g, size_t *w, uint32_t m, BOOL down) {
    [e setBuffer:g->scratch[down ? Temp : Raw] offset:0 atIndex:0];
    [e setBuffer:g->scratch[Factors] offset:0 atIndex:1];
    [e setBuffer:g->scratch[Bytes] offset:0 atIndex:2];
    dispatch(e,g,down ? Down : Row,m,32);
    projectRows(e,g,w,m,768,down ? 3072 : 768);
    [e setBuffer:g->scratch[Hidden] offset:0 atIndex:4];
    dispatch(e,g,Add,m*6,128);
}
// All tensors here have a multiple of 256 values. Test exponent bits in
// parallel, including both infinities and NaNs, before publishing any result.
static BOOL finiteRows(const float *data, size_t count) {
    const uint32x4_t exp = vdupq_n_u32(0x7f800000);
    uint32x4_t invalid = vdupq_n_u32(0);
    for (size_t i = 0; i < count; i += 4) {
        uint32x4_t bits = vreinterpretq_u32_f32(vld1q_f32(data + i));
        invalid = vorrq_u32(invalid, vceqq_u32(vandq_u32(bits, exp), exp));
    }
    return vmaxvq_u32(invalid) == 0;
}
const float *vn_graph_run(void *ptr, float *x, size_t rows) {
    @autoreleasepool {
        VNGraph *g = (__bridge VNGraph *)ptr;
        if (rows<16 || rows>1024 || !reserveRows(g, rows)) return NULL;
        uint32_t m=(uint32_t)rows;
        size_t bytes=m*768*sizeof(float), span=m*256*sizeof(float);
        memcpy(g->scratch[Hidden].contents, x, bytes);
        id<MTLCommandBuffer> cmd = [g->queue commandBuffer];
        Encoder e = [cmd computeCommandEncoder];
        if (!e) return NULL;
        for (int i=0; i<12; i++) {
            size_t *o=g->offsets[i], key=2*i*span, value=key+span;
            normInput(e,g,o[12],m);
            projectRows(e,g,o,m,1280,768);
            [e setBuffer:g->weights offset:o[14] atIndex:4];
            [e setBuffer:g->weights offset:o[15] atIndex:5];
            [e setBuffer:g->rope offset:0 atIndex:6];
            [e setBuffer:g->scratch[Temp] offset:0 atIndex:7];
            [e setBuffer:g->scratch[Cache] offset:key atIndex:8];
            [e setBuffer:g->scratch[Cache] offset:value atIndex:9];
            dispatch(e,g,Split,m*16,32);
            [e setBuffer:g->scratch[Temp] offset:0 atIndex:0];
            [e setBuffer:g->scratch[Cache] offset:key atIndex:1];
            [e setBuffer:g->scratch[Cache] offset:value atIndex:2];
            // Reuse the raw projection buffer for the attention result.
            [e setBuffer:g->scratch[Raw] offset:0 atIndex:3];
            dispatch(e,g,Attention,m*12,32);
            residualRows(e,g,o+3,m,NO);

            normInput(e,g,o[13],m);
            projectRows(e,g,o+6,m,6144,768);
            [e setBuffer:g->scratch[Temp] offset:0 atIndex:4];
            dispatch(e,g,Gate,m*24,128);
            residualRows(e,g,o+9,m,YES);
        }
        [e endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"VieNeu prefill: %@",cmd.error);
            return NULL;
        }
        const float *out=g->scratch[Hidden].contents, *kv=g->scratch[Cache].contents;
        if (!finiteRows(out, m*768) || !finiteRows(kv, m*256*24)) return NULL;
        memcpy(x,out,bytes);
        return kv;
    }
}
