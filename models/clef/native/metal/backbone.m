// The Qwen3.5 hybrid backbone on Metal 4: weight uploads, recurrent states and
// one forward pass per chunk, encoded into a single command buffer.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

// Everything here needs macOS 26; clef_metal_new refuses to start below it.
#pragma clang diagnostic ignored "-Wunguarded-availability-new"
#pragma clang diagnostic ignored "-Wunguarded-availability"

enum { SimdWidth = 32, MaxLayers = 128, MaxCuts = 16, Chunk = 512, UniformBytes = 2 << 20 };
// Tokens from which FP16 tiles are faster, as measured on an M4: 4 take 62 ms without and 68 with,
// 5 take 90 and 69, 15 take 744 and 94.
enum { HalfFrom = 5 };

// Mirrors of the Rust structures.
typedef struct {
    uint32_t cols, rows;
    void *buffer; // weights, then scales, then biases, each on a 256-byte boundary
} Projection;

typedef struct {
    uint32_t is_linear, attn_off, input_norm_off, post_norm_off;
    void *aux;
    void **state;
    uint32_t *qk_slot;
    Projection attention[5]; // linear: qkv, z, b, a, out; full: q, k, v, o
    Projection gate, up, down;
} LayerDesc;

typedef struct {
    uint32_t hidden, inter, nq, nk, head_dim, rotary;
    uint32_t linear_nk, linear_nv, linear_dk, linear_dv, conv_kernel;
    float eps, rope_theta;
} Shape;

typedef struct {
    Shape shape;
    uint32_t base_pos;
    int32_t rope_delta;
    void *final_norm;
    const uint32_t *mrope_pos;
} Run;

// Mirrors of the structures in backbone.metal.
typedef struct {
    uint32_t nk, heads, dk, dv, conv, rotary, pos;
    float eps, theta;
    int32_t rope_delta;
} AttentionShape;

typedef struct { uint32_t m, rows, cols; } GemmParams;
typedef struct {
    uint32_t nk, heads, dk, span, pos, rotary;
    float eps, theta;
    int32_t rope_delta;
} GqaParams;
typedef struct { uint32_t m, cols; } CastParams;
typedef struct {
    uint32_t width, count, w_off, add;
    float eps;
} NormShape;

typedef struct {
    id<MTLComputePipelineState> add_norm, swiglu, cast;
    id<MTLComputePipelineState> gemm[8]; // tiles of 8, 16, ... 64 rows
    id<MTLComputePipelineState> delta_conv, delta_prepare, delta_update, delta_gate, delta_one;
    id<MTLComputePipelineState> gqa_prepare_long, gqa_prepare_long_mrope, gqa_flash_long;
    id<MTLComputePipelineState> gqa_prepare, gqa_prepare_mrope, gqa_flash;
    id<MTLComputePipelineState> lanes[8], pairs[8];
} Pipelines;

// Per-chunk scratch space, reused between forwards.
typedef struct {
    size_t rows;
    id<MTLBuffer> x_stage, x, h, x_half, qkv, k, v, z, z_rot, a, b, gate, up, attn_out, q_half;
    id<MTLBuffer> invalid, mrope;
} Arena;

@interface ClefMetal : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> copy_queue;
    id<MTL4CommandQueue> queue;
    id<MTL4CommandAllocator> allocator;
    id<MTL4CommandBuffer> commands;
    id<MTL4ArgumentTable> table;
    id<MTLResidencySet> residency;
    bool residency_changed;
    NSMutableSet<id<MTLBuffer>> *resident;
    id<MTLBuffer> uniforms;
    size_t uniform_used;
    bool uniform_overflow;
    id<MTLSharedEvent> done;
    uint64_t done_value;
    NSMutableArray<id<MTLBuffer>> *pool;
    size_t pool_bytes;
    Pipelines p;
    Arena arena;
    // Valid while a command buffer is open.
    id<MTL4ComputeCommandEncoder> enc;
    uint64_t bound[16];
}
@end
@implementation ClefMetal
- (void)dealloc {
    [residency endResidency];
    if (residency) [queue removeResidencySet:residency];
}
@end

// One model per process; released buffers leave its residency set.
static __weak ClefMetal *current;

static void report(char *error, size_t capacity, NSString *message) {
    if (error && capacity) snprintf(error, capacity, "%s", message.UTF8String ?: "Metal error");
}

// ---------------------------------------------------------------- buffers

static uint64_t resident_address(ClefMetal *m, id<MTLBuffer> buffer) {
    if (!buffer) return 0;
    if (![m->resident containsObject:buffer]) {
        [m->resident addObject:buffer];
        [m->residency addAllocation:buffer];
        m->residency_changed = true;
    }
    return buffer.gpuAddress;
}

static void forget(id<MTLBuffer> buffer) {
    ClefMetal *m = current;
    if (!m || !buffer || ![m->resident containsObject:buffer]) return;
    [m->residency removeAllocation:buffer];
    [m->residency commit];
    m->residency_changed = false;
    [m->resident removeObject:buffer];
}

static id<MTLBuffer> shared_buffer(id<MTLDevice> device, size_t bytes) {
    return [device newBufferWithLength:bytes
                               options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
}

static size_t aligned(size_t offset) { return (offset + 255) & ~(size_t)255; }

void *clef_upload(void *metal, const uint8_t *data, size_t bytes) {
    @autoreleasepool {
        ClefMetal *m = (__bridge ClefMetal *)metal;
        if (!bytes || bytes > m->device.maxBufferLength) return NULL;
        id<MTLBuffer> buffer = shared_buffer(m->device, bytes);
        if (!buffer) return NULL;
        memcpy(buffer.contents, data, bytes);
        return (__bridge_retained void *)buffer;
    }
}

// An empty matrix to be filled at `parts`: `bytes` of weights, then `params` each of scales and biases.
void *clef_new_4bit(void *metal, size_t bytes, size_t params, uint8_t **parts) {
    @autoreleasepool {
        ClefMetal *m = (__bridge ClefMetal *)metal;
        size_t scales_at = aligned(bytes), biases_at = aligned(scales_at + params), total = biases_at + params;
        if (total > m->device.maxBufferLength) return NULL;
        id<MTLBuffer> buffer = shared_buffer(m->device, total);
        if (!buffer) return NULL;
        parts[0] = buffer.contents;
        parts[1] = parts[0] + scales_at;
        parts[2] = parts[0] + biases_at;
        return (__bridge_retained void *)buffer;
    }
}

// Keeps a state for the next decoder or snapshot that needs one of the same size.
static void recycle(id<MTLBuffer> buffer) {
    ClefMetal *m = current;
    const size_t cap = (size_t)2 << 30;
    if (m && m->pool.count < 256 && buffer.length <= cap && m->pool_bytes <= cap - buffer.length) {
        [m->pool addObject:buffer];
        m->pool_bytes += buffer.length;
    } else {
        forget(buffer);
    }
}

// Releases a buffer or a snapshot.
void clef_release(void *object) {
    @autoreleasepool {
        if (!object) return;
        id owned = (__bridge_transfer id)object;
        if ([owned conformsToProtocol:@protocol(MTLBuffer)]) {
            forget(owned);
        } else {
            for (id<MTLBuffer> buffer in (NSArray *)owned) recycle(buffer);
        }
    }
}

void clef_recycle_state(void *state) {
    @autoreleasepool {
        if (state) recycle((__bridge_transfer id<MTLBuffer>)state);
    }
}

static id<MTLBuffer> pool_take(ClefMetal *m, size_t bytes) {
    for (NSUInteger i = m->pool.count; i > 0; --i) {
        id<MTLBuffer> buffer = m->pool[i - 1];
        if (buffer.length == bytes) {
            [m->pool removeObjectAtIndex:i - 1];
            m->pool_bytes -= bytes;
            return buffer;
        }
    }
    return [m->device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
}

// ---------------------------------------------------------------- snapshots

static bool run_copies(ClefMetal *m, NSArray<id<MTLBuffer>> *from, NSArray<id<MTLBuffer>> *to) {
    id<MTLCommandBuffer> command = [m->copy_queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
    if (!blit) return false;
    for (NSUInteger i = 0; i < from.count; ++i) {
        [blit copyFromBuffer:from[i] sourceOffset:0 toBuffer:to[i] destinationOffset:0 size:from[i].length];
    }
    [blit endEncoding];
    [command commit];
    [command waitUntilCompleted];
    return command.status == MTLCommandBufferStatusCompleted;
}

bool clef_restore_states(void *metal, void *snapshot, void *const *states, size_t count) {
    @autoreleasepool {
        ClefMetal *m = (__bridge ClefMetal *)metal;
        NSArray<id<MTLBuffer>> *copies = (__bridge NSArray<id<MTLBuffer>> *)snapshot;
        if (!count || copies.count != count) return false;
        NSMutableArray<id<MTLBuffer>> *targets = [NSMutableArray array];
        for (size_t i = 0; i < count; ++i) {
            id<MTLBuffer> target = (__bridge id<MTLBuffer>)states[i];
            if (!target || target.length < copies[i].length) return false;
            [targets addObject:target];
        }
        return run_copies(m, copies, targets);
    }
}

// ---------------------------------------------------------------- setup

static id<MTLComputePipelineState> pipeline(id<MTLLibrary> library, NSString *name, const uint32_t *tile,
                                            char *error, size_t capacity) {
    NSError *issue = nil;
    MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
    if (tile) [values setConstantValue:tile type:MTLDataTypeUInt atIndex:0];
    id<MTLFunction> function = tile ? [library newFunctionWithName:name constantValues:values error:&issue]
                                    : [library newFunctionWithName:name];
    id<MTLComputePipelineState> state =
        function ? [library.device newComputePipelineStateWithFunction:function error:&issue] : nil;
    if (!state || state.threadExecutionWidth != SimdWidth) {
        report(error, capacity, issue.localizedDescription ?: [@"Unusable Metal kernel " stringByAppendingString:name]);
        return nil;
    }
    return state;
}

static bool build_pipelines(ClefMetal *m, const char *source, char *error, size_t capacity) {
    NSError *issue = nil;
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion4_0;
    options.mathMode = MTLMathModeSafe;
    id<MTLLibrary> safe = [m->device newLibraryWithSource:@(source) options:options error:&issue];
    options.mathMode = MTLMathModeFast;
    id<MTLLibrary> fast = safe ? [m->device newLibraryWithSource:@(source) options:options error:&issue] : nil;
    if (!fast) {
        report(error, capacity, issue.localizedDescription ?: @"Metal kernels did not compile");
        return false;
    }
    struct { id<MTLComputePipelineState> __strong *out; NSString *name; id<MTLLibrary> __unsafe_unretained library; }
    kernels[] = {
        {&m->p.add_norm, @"q35_add_rms_norm", safe},
        {&m->p.swiglu, @"q35_swiglu_vec", safe},
        {&m->p.cast, @"prefill_f32_to_half", safe},
        {&m->p.gemm[0], @"prefill_u4_8", fast},
        {&m->p.gemm[1], @"prefill_u4_16", fast},
        {&m->p.gemm[2], @"prefill_u4_24", fast},
        {&m->p.gemm[3], @"prefill_u4_32", fast},
        {&m->p.gemm[4], @"prefill_u4_40", fast},
        {&m->p.gemm[5], @"prefill_u4_48", fast},
        {&m->p.gemm[6], @"prefill_u4_56", fast},
        {&m->p.gemm[7], @"prefill_u4_64", fast},
        {&m->p.delta_conv, @"prefill_delta_conv", safe},
        {&m->p.delta_prepare, @"prefill_delta_prepare", safe},
        {&m->p.delta_update, @"prefill_delta_update", safe},
        {&m->p.delta_gate, @"prefill_delta_gate", safe},
        {&m->p.delta_one, @"delta_all_head_1", safe},
        {&m->p.gqa_prepare_long, @"prefill_gqa_prepare", safe},
        {&m->p.gqa_prepare_long_mrope, @"prefill_gqa_prepare_mrope", safe},
        {&m->p.gqa_flash_long, @"prefill_gqa_flash_nax", fast},
        {&m->p.gqa_prepare, @"gqa_prepare", safe},
        {&m->p.gqa_prepare_mrope, @"gqa_prepare_mrope", safe},
        {&m->p.gqa_flash, @"gqa_flash", safe},
    };
    for (size_t i = 0; i < sizeof(kernels) / sizeof(*kernels); ++i) {
        *kernels[i].out = pipeline(kernels[i].library, kernels[i].name, NULL, error, capacity);
        if (!*kernels[i].out) return false;
    }
    for (uint32_t tile = 1; tile <= 8; ++tile) {
        m->p.lanes[tile - 1] = pipeline(safe, @"affine_lanes", &tile, error, capacity);
        m->p.pairs[tile - 1] = pipeline(safe, @"affine_pairs", &tile, error, capacity);
        if (!m->p.lanes[tile - 1] || !m->p.pairs[tile - 1]) return false;
    }
    return true;
}

void *clef_metal_new(const char *source, char *error, size_t capacity) {
    @autoreleasepool {
        if (@available(macOS 26.0, *)) {
        } else {
            report(error, capacity, @"macOS 26 or newer is required");
            return NULL;
        }
        ClefMetal *m = [ClefMetal new];
        m->device = MTLCreateSystemDefaultDevice();
        m->copy_queue = [m->device newCommandQueue];
        m->queue = [m->device newMTL4CommandQueue];
        m->allocator = [m->device newCommandAllocator];
        m->commands = [m->device newCommandBuffer];
        m->done = [m->device newSharedEvent];
        m->resident = [NSMutableSet set];
        m->pool = [NSMutableArray array];
        MTLResidencySetDescriptor *set = [MTLResidencySetDescriptor new];
        set.initialCapacity = 1024;
        NSError *issue = nil;
        m->residency = [m->device newResidencySetWithDescriptor:set error:&issue];
        MTL4ArgumentTableDescriptor *bindings = [MTL4ArgumentTableDescriptor new];
        bindings.maxBufferBindCount = 16;
        m->table = [m->device newArgumentTableWithDescriptor:bindings error:&issue];
        m->uniforms = shared_buffer(m->device, UniformBytes);
        if (!m->copy_queue || !m->queue || !m->allocator || !m->commands || !m->done || !m->residency ||
            !m->table || !m->uniforms) {
            report(error, capacity, @"Could not set up Metal 4");
            return NULL;
        }
        [m->residency requestResidency];
        [m->queue addResidencySet:m->residency];
        resident_address(m, m->uniforms);
        if (!build_pipelines(m, source, error, capacity)) return NULL;
        current = m;
        return (__bridge_retained void *)m;
    }
}

void clef_metal_free(void *metal) {
    @autoreleasepool {
        if (metal) (void)(__bridge_transfer ClefMetal *)metal;
    }
}

// ---------------------------------------------------------------- encoding

static void use(ClefMetal *m, id<MTLComputePipelineState> state) { [m->enc setComputePipelineState:state]; }

static void bind(ClefMetal *m, NSUInteger index, id<MTLBuffer> buffer, size_t offset) {
    m->bound[index] = resident_address(m, buffer);
    [m->table setAddress:m->bound[index] + offset atIndex:index];
}

// Move an already bound buffer to another offset.
static void rebind(ClefMetal *m, NSUInteger index, size_t offset) {
    [m->table setAddress:m->bound[index] + offset atIndex:index];
}

static void bytes(ClefMetal *m, NSUInteger index, const void *data, size_t length) {
    size_t take = (length + 15) & ~(size_t)15;
    if (m->uniform_used + take > UniformBytes) {
        m->uniform_overflow = true;
        return;
    }
    memcpy((uint8_t *)m->uniforms.contents + m->uniform_used, data, length);
    [m->table setAddress:m->uniforms.gpuAddress + m->uniform_used atIndex:index];
    m->uniform_used += take;
}

static void groups(ClefMetal *m, size_t x, size_t y, size_t per_group) {
    [m->enc dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(per_group, 1, 1)];
}

static void threads(ClefMetal *m, size_t x, size_t y, size_t per_group) {
    [m->enc dispatchThreads:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(per_group, 1, 1)];
}

static void barrier(ClefMetal *m) {
    [m->enc barrierAfterEncoderStages:MTLStageDispatch
                  beforeEncoderStages:MTLStageDispatch
                    visibilityOptions:MTL4VisibilityOptionDevice];
}

// y = W x for `count` rows. With `half`, x has already been cast to FP16.
static void project(ClefMetal *m, const Projection *job, id<MTLBuffer> x, bool half, id<MTLBuffer> y,
                    size_t count) {
    size_t cols = job->cols, rows = job->rows;
    id<MTLBuffer> weights = (__bridge id<MTLBuffer>)job->buffer;
    size_t params = rows * (cols / 64) * sizeof(uint16_t);
    size_t scales = aligned(rows * (cols / 2)), biases = aligned(scales + params);
    if (half) {
        bind(m, 0, m->arena.x_half, 0);
        bind(m, 1, weights, 0);
        bind(m, 2, weights, scales);
        bind(m, 3, weights, biases);
        bind(m, 4, y, 0);
        // Whole tiles of 64 rows, then the smallest tile that holds the rest.
        for (size_t done = 0; done < count;) {
            size_t left = count - done, take = left > 64 ? left / 64 * 64 : left;
            size_t kind = MIN((left - 1) / 8, (size_t)7);
            GemmParams gemm = {(uint32_t)take, job->rows, job->cols};
            if (done) {
                rebind(m, 0, done * cols * sizeof(uint16_t));
                rebind(m, 4, done * rows * sizeof(float));
            }
            use(m, m->p.gemm[kind]);
            bytes(m, 5, &gemm, sizeof(gemm));
            groups(m, (rows + 63) / 64, (take + 63) / 64, 128);
            done += take;
        }
        return;
    }
    bind(m, 0, x, 0);
    bind(m, 1, weights, 0);
    bind(m, 2, y, 0);
    bytes(m, 3, &job->cols, sizeof(job->cols));
    bind(m, 4, weights, scales);
    bind(m, 5, weights, biases);
    bool pairs = rows >= 1024 && rows % 2 == 0;
    for (size_t done = 0; done < count;) {
        size_t left = count - done, tile = MIN(left, (size_t)8), tiles = left / tile;
        if (done) {
            rebind(m, 0, done * cols * sizeof(float));
            rebind(m, 2, done * rows * sizeof(float));
        }
        id<MTLComputePipelineState> state = pairs ? m->p.pairs[tile - 1] : m->p.lanes[tile - 1];
        use(m, state);
        size_t width = (rows > 512 && state.maxTotalThreadsPerThreadgroup >= 128) ? 128 : SimdWidth;
        threads(m, (rows / (pairs ? 2 : 1)) * SimdWidth, tiles, width);
        done += tiles * tile;
    }
}

// FP16 copy of x, shared by the next projections.
static void cast_half(ClefMetal *m, id<MTLBuffer> x, size_t cols, size_t count) {
    CastParams params = {(uint32_t)count, (uint32_t)cols};
    use(m, m->p.cast);
    bind(m, 0, x, 0);
    bind(m, 1, m->arena.x_half, 0);
    bytes(m, 2, &params, sizeof(params));
    groups(m, cols / 64, count, SimdWidth);
    barrier(m);
}

// out = rms_norm(x, weight), after x += residual when `add`.
static void add_norm(ClefMetal *m, const Shape *s, size_t offset, id<MTLBuffer> aux, uint32_t weight,
                     bool add, id<MTLBuffer> out, size_t count) {
    NormShape norm = {s->hidden, (uint32_t)count, weight, add ? 1 : 0, s->eps};
    use(m, m->p.add_norm);
    bytes(m, 0, &norm, sizeof(norm));
    bind(m, 1, m->arena.x, offset);
    bind(m, 2, m->arena.attn_out, offset);
    bind(m, 3, aux, 0);
    bind(m, 4, out, 0);
    bind(m, 5, m->arena.invalid, 0);
    groups(m, count, 1, 256);
}

// Where a pass copies the recurrent states on its way: after `at[i]` of its tokens, to `copies[i]`,
// one buffer per linear layer. Stopping the pass there instead would pad two chunks, not one.
typedef struct {
    size_t count;
    const uint32_t *at;
    NSMutableArray<id<MTLBuffer>> *__strong *copies;
} Cuts;

// Copy part of a state between the kernels that change it.
static void copy_state(ClefMetal *m, id<MTLBuffer> state, id<MTLBuffer> copy, size_t from, size_t to) {
    [m->enc barrierAfterEncoderStages:MTLStageDispatch
                  beforeEncoderStages:MTLStageBlit
                    visibilityOptions:MTL4VisibilityOptionDevice];
    [m->enc copyFromBuffer:state sourceOffset:from toBuffer:copy destinationOffset:from size:to - from];
    [m->enc barrierAfterEncoderStages:MTLStageBlit
                  beforeEncoderStages:MTLStageDispatch
                    visibilityOptions:MTL4VisibilityOptionDevice];
}

static AttentionShape linear_shape(const Shape *s) {
    return (AttentionShape){s->linear_nk, s->linear_nv, s->linear_dk, s->linear_dv, s->conv_kernel,
                            0, 0, s->eps, 1.0f, 0};
}

static AttentionShape full_shape(const Run *run, uint32_t pos) {
    const Shape *s = &run->shape;
    return (AttentionShape){s->nk, s->nq, s->head_dim, s->head_dim, 0, s->rotary, pos,
                            s->eps, s->rope_theta, run->rope_delta};
}

// The recurrent state, or a KV cache grown to hold position `s.pos`.
static id<MTLBuffer> state_memory(ClefMetal *m, id<MTLBuffer> old, AttentionShape s) {
    size_t width = s.nk * s.dk, values = s.heads * s.dv;
    size_t token = 2 * (size_t)s.nk * s.dk * sizeof(uint16_t);
    size_t need = s.conv
        ? (values * s.dk + (s.conv - 1) * (2 * width + values) + (s.conv - 1) * 2 * width) * sizeof(float)
        : (size_t)(s.pos + 1) * token;
    if (old && old.length >= need) return old;
    if (!s.conv) need = MAX(need, old ? old.length * 2 : 16 * token);
    if (need > m->device.maxBufferLength) return nil;
    id<MTLBuffer> memory = pool_take(m, need);
    if (!memory) return nil;
    if (s.conv || old) {
        resident_address(m, memory);
        if (old) {
            resident_address(m, old);
            [m->enc copyFromBuffer:old sourceOffset:0 toBuffer:memory destinationOffset:0 size:old.length];
        } else {
            [m->enc fillBuffer:memory range:NSMakeRange(0, need) value:0];
        }
    }
    return memory;
}

static bool arena_fits(ClefMetal *m, const Shape *s, size_t count, char *error, size_t capacity) {
    size_t rows = count <= 16 ? 16 : MIN(MAX(count, (size_t)64), (size_t)Chunk);
    Arena *a = &m->arena;
    if (a->rows >= rows) return true;
    size_t hidden = s->hidden, inter = s->inter;
    size_t linear_out = (size_t)s->linear_nv * s->linear_dv, full_out = (size_t)s->nq * s->head_dim;
    size_t qkv = MAX((size_t)2 * s->linear_nk * s->linear_dk + linear_out, 2 * full_out);
    size_t z = MAX(linear_out, full_out), kv = (size_t)s->nk * s->head_dim;
    size_t heads = MAX(s->linear_nv, s->nq), half = MAX(MAX(hidden, z), inter);
    id<MTLDevice> device = m->device;
    id<MTLBuffer> (^scratch)(size_t) = ^id<MTLBuffer>(size_t length) {
        return [device newBufferWithLength:length options:MTLResourceStorageModePrivate];
    };
    Arena n = {0};
    n.rows = rows;
    n.x_stage = shared_buffer(device, rows * hidden * sizeof(float));
    n.x = scratch(rows * hidden * sizeof(float));
    n.h = scratch(rows * hidden * sizeof(float));
    n.x_half = scratch(rows * half * sizeof(uint16_t));
    n.qkv = scratch(rows * qkv * sizeof(float));
    n.k = scratch(rows * kv * sizeof(float));
    n.v = scratch(rows * kv * sizeof(float));
    n.z = scratch(rows * z * sizeof(float));
    n.z_rot = scratch(rows * z * sizeof(float));
    n.a = scratch(rows * heads * sizeof(float));
    n.b = scratch(rows * heads * sizeof(float));
    n.gate = scratch(rows * inter * sizeof(float));
    n.up = scratch(rows * inter * sizeof(float));
    n.attn_out = scratch(rows * hidden * sizeof(float));
    n.q_half = scratch(((rows + 63) / 64) * 64 * full_out * sizeof(uint16_t));
    n.invalid = shared_buffer(device, 256);
    n.mrope = shared_buffer(device, rows * 3 * sizeof(uint32_t));
    id<MTLBuffer> all[] = {n.x_stage, n.x, n.h, n.x_half, n.qkv, n.k, n.v, n.z, n.z_rot, n.a, n.b,
                           n.gate, n.up, n.attn_out, n.q_half, n.invalid, n.mrope};
    for (size_t i = 0; i < sizeof(all) / sizeof(*all); ++i) {
        if (!all[i]) {
            report(error, capacity, @"Could not allocate the Metal workspace");
            return false;
        }
    }
    id<MTLBuffer> old[] = {a->x_stage, a->x, a->h, a->x_half, a->qkv, a->k, a->v, a->z, a->z_rot,
                           a->a, a->b, a->gate, a->up, a->attn_out, a->q_half, a->invalid, a->mrope};
    for (size_t i = 0; i < sizeof(old) / sizeof(*old); ++i) forget(old[i]);
    *a = n;
    return true;
}

// ---------------------------------------------------------------- forward

static void linear_attention(ClefMetal *m, const Run *run, const LayerDesc *layer, id<MTLBuffer> aux,
                             id<MTLBuffer> state, uint32_t *qk, size_t count, bool half,
                             const Cuts *cuts, NSUInteger slot) {
    const Shape *s = &run->shape;
    Arena *a = &m->arena;
    project(m, &layer->attention[0], a->h, half, a->qkv, count);
    project(m, &layer->attention[1], a->h, half, a->z, count);
    project(m, &layer->attention[2], a->h, false, a->b, count);
    project(m, &layer->attention[3], a->h, false, a->a, count);
    barrier(m);

    AttentionShape shape = linear_shape(s);
    size_t weights = layer->attn_off * sizeof(float);
    if (count == 1 && m->p.delta_one.maxTotalThreadsPerThreadgroup >= 512) {
        uint32_t next = *qk ^ 1;
        uint32_t slots[2] = {*qk, next};
        use(m, m->p.delta_one);
        bytes(m, 0, &shape, sizeof(shape));
        bind(m, 1, state, 0);
        bind(m, 2, aux, weights);
        bind(m, 3, a->qkv, 0);
        bind(m, 4, a->z, 0);
        bind(m, 5, a->b, 0);
        bind(m, 6, a->a, 0);
        bind(m, 7, a->z_rot, 0);
        bytes(m, 8, slots, sizeof(slots));
        bind(m, 9, a->invalid, 0);
        groups(m, s->linear_nv, 1, 512);
        *qk = next;
        barrier(m);
        if (cuts->count) copy_state(m, state, cuts->copies[0][slot], 0, state.length);
        return;
    }
    uint32_t channels = 2 * s->linear_nk * s->linear_dk + s->linear_nv * s->linear_dv;
    // The state is the memory, then the convolution history.
    size_t history = (size_t)s->linear_nv * s->linear_dv * s->linear_dk * sizeof(float);
    for (size_t part = 0, from = 0; from < count; ++part) {
        size_t to = part < cuts->count ? cuts->at[part] : count;
        uint32_t window[4] = {(uint32_t)(to - from), *qk, *qk, 0};
        use(m, m->p.delta_conv);
        bytes(m, 0, &shape, sizeof(shape));
        bind(m, 1, state, 0);
        bind(m, 2, aux, weights);
        bind(m, 3, a->qkv, from * channels * sizeof(float));
        bytes(m, 4, window, sizeof(window));
        bind(m, 5, a->invalid, 0);
        threads(m, channels, 1, MIN((size_t)256, (size_t)channels));
        if (part < cuts->count) copy_state(m, state, cuts->copies[part][slot], history, state.length);
        from = to;
    }
    barrier(m);

    use(m, m->p.delta_prepare);
    bytes(m, 0, &shape, sizeof(shape));
    bind(m, 1, aux, weights);
    bind(m, 2, a->qkv, 0);
    bind(m, 3, a->b, 0);
    bind(m, 4, a->a, 0);
    bind(m, 5, a->invalid, 0);
    groups(m, 2 * (size_t)s->linear_nk + s->linear_nv, count, SimdWidth);
    barrier(m);

    for (size_t part = 0, from = 0; from < count; ++part) {
        size_t to = part < cuts->count ? cuts->at[part] : count;
        uint32_t span = (uint32_t)(to - from);
        size_t heads = from * s->linear_nv * sizeof(float);
        use(m, m->p.delta_update);
        bytes(m, 0, &shape, sizeof(shape));
        bind(m, 1, state, 0);
        bind(m, 2, a->qkv, from * channels * sizeof(float));
        bind(m, 3, a->b, heads);
        bind(m, 4, a->a, heads);
        bytes(m, 5, &span, sizeof(span));
        groups(m, (size_t)s->linear_nv * (s->linear_dv / 4), 1, SimdWidth);
        if (part < cuts->count) copy_state(m, state, cuts->copies[part][slot], 0, history);
        from = to;
    }
    barrier(m);

    use(m, m->p.delta_gate);
    bytes(m, 0, &shape, sizeof(shape));
    bind(m, 1, aux, weights);
    bind(m, 2, a->qkv, 0);
    bind(m, 3, a->z, 0);
    bind(m, 4, a->z_rot, 0);
    bind(m, 5, a->invalid, 0);
    groups(m, s->linear_nv, count, SimdWidth);
    barrier(m);
}

static void full_attention(ClefMetal *m, const Run *run, const LayerDesc *layer, id<MTLBuffer> aux,
                           id<MTLBuffer> state, size_t count, bool half) {
    const Shape *s = &run->shape;
    Arena *a = &m->arena;
    project(m, &layer->attention[0], a->h, half, a->qkv, count);
    project(m, &layer->attention[1], a->h, half, a->k, count);
    project(m, &layer->attention[2], a->h, half, a->v, count);
    barrier(m);

    bool mrope = run->mrope_pos != NULL;
    size_t weights = layer->attn_off * sizeof(float);
    if (half) {
        GqaParams params = {s->nk, s->nq, s->head_dim, (uint32_t)count, run->base_pos, s->rotary,
                            s->eps, s->rope_theta, run->rope_delta};
        use(m, mrope ? m->p.gqa_prepare_long_mrope : m->p.gqa_prepare_long);
        bytes(m, 0, &params, sizeof(params));
        bind(m, 1, state, 0);
        bind(m, 2, aux, weights);
        bind(m, 3, a->qkv, 0);
        bind(m, 4, a->k, 0);
        bind(m, 5, a->v, 0);
        bind(m, 6, a->invalid, 0);
        bind(m, 7, a->q_half, 0);
        if (mrope) bind(m, 8, a->mrope, 0);
        groups(m, (size_t)s->nq + s->nk, ((count + 63) / 64) * 64, SimdWidth);
        barrier(m);

        use(m, m->p.gqa_flash_long);
        bytes(m, 0, &params, sizeof(params));
        bind(m, 1, state, 0);
        bind(m, 2, a->q_half, 0);
        bind(m, 3, a->qkv, 0);
        bind(m, 4, a->z_rot, 0);
        groups(m, s->nq, (count + 63) / 64, 256);
        barrier(m);
        return;
    }
    // Fewer than HalfFrom tokens.
    AttentionShape shape = full_shape(run, run->base_pos);
    use(m, mrope ? m->p.gqa_prepare_mrope : m->p.gqa_prepare);
    bytes(m, 0, &shape, sizeof(shape));
    bind(m, 1, state, 0);
    bind(m, 2, aux, weights);
    bind(m, 3, a->qkv, 0);
    bind(m, 4, a->k, 0);
    bind(m, 5, a->v, 0);
    bind(m, 6, a->invalid, 0);
    if (mrope) bind(m, 7, a->mrope, 0);
    groups(m, (size_t)s->nq + s->nk, count, SimdWidth);
    barrier(m);

    use(m, m->p.gqa_flash);
    bytes(m, 0, &shape, sizeof(shape));
    bind(m, 1, state, 0);
    bind(m, 2, a->qkv, 0);
    bind(m, 3, a->z_rot, 0);
    groups(m, s->nq, count, 256);
    barrier(m);
}

static void layer_pass(ClefMetal *m, const Run *run, const LayerDesc *layer, id<MTLBuffer> state,
                       uint32_t *qk, bool first, size_t count, const Cuts *cuts, NSUInteger slot) {
    const Shape *s = &run->shape;
    Arena *a = &m->arena;
    id<MTLBuffer> aux = (__bridge id<MTLBuffer>)layer->aux;
    // All but the shortest chunks multiply FP16 activations with SIMD-group matrices.
    bool half = count >= HalfFrom;

    // The MLP residual of the previous layer is added here.
    add_norm(m, s, 0, aux, layer->input_norm_off, !first, a->h, count);
    barrier(m);
    if (half) cast_half(m, a->h, s->hidden, count);

    if (layer->is_linear) {
        linear_attention(m, run, layer, aux, state, qk, count, half, cuts, slot);
        if (half) cast_half(m, a->z_rot, (size_t)s->linear_nv * s->linear_dv, count);
        project(m, &layer->attention[4], a->z_rot, half, a->attn_out, count);
    } else {
        full_attention(m, run, layer, aux, state, count, half);
        if (half) cast_half(m, a->z_rot, (size_t)s->nq * s->head_dim, count);
        project(m, &layer->attention[3], a->z_rot, half, a->attn_out, count);
    }
    barrier(m);

    add_norm(m, s, 0, aux, layer->post_norm_off, true, a->h, count);
    barrier(m);
    if (half) cast_half(m, a->h, s->hidden, count);
    project(m, &layer->gate, a->h, half, a->gate, count);
    project(m, &layer->up, a->h, half, a->up, count);
    barrier(m);

    uint32_t quads = (uint32_t)((count * s->inter) / 4);
    use(m, m->p.swiglu);
    bind(m, 0, a->gate, 0);
    bind(m, 1, a->up, 0);
    bytes(m, 2, &quads, sizeof(quads));
    threads(m, quads, 1, MIN((size_t)256, (size_t)quads));
    barrier(m);

    if (half) cast_half(m, a->gate, s->inter, count);
    project(m, &layer->down, a->gate, half, a->attn_out, count);
    barrier(m);
}

// Run `count` tokens with embeddings `x` through every layer and write their final states to `out`.
// `snapshots` gets the recurrent states after each of the `cut_count` ascending token counts `cuts`.
bool clef_forward(void *metal, const Run *run, const LayerDesc *layers, size_t layer_count,
                  const float *x, size_t count, float *out, const uint32_t *cuts, size_t cut_count,
                  void **snapshots, char *error, size_t capacity) {
    @autoreleasepool {
        ClefMetal *m = (__bridge ClefMetal *)metal;
        const Shape *s = &run->shape;
        bool ordered = cut_count <= MaxCuts;
        for (size_t i = 0; i < cut_count && ordered; ++i) {
            ordered = cuts[i] > (i ? cuts[i - 1] : 0) && cuts[i] <= count;
        }
        if (!count || count > Chunk || !layer_count || layer_count > MaxLayers || !ordered) {
            report(error, capacity, @"Invalid dispatch size");
            return false;
        }
        if (!arena_fits(m, s, count, error, capacity)) return false;
        Arena *a = &m->arena;
        size_t x_bytes = count * s->hidden * sizeof(float);
        memcpy(a->x_stage.contents, x, x_bytes);
        *(uint32_t *)a->invalid.contents = 0;
        if (run->mrope_pos) memcpy(a->mrope.contents, run->mrope_pos, count * 3 * sizeof(uint32_t));

        m->uniform_used = 0;
        m->uniform_overflow = false;
        [m->allocator reset];
        [m->commands beginCommandBufferWithAllocator:m->allocator];
        m->enc = [m->commands computeCommandEncoder];
        if (!m->enc) {
            [m->commands endCommandBuffer];
            report(error, capacity, @"Could not create a Metal encoder");
            return false;
        }
        [m->enc setArgumentTable:m->table];
        [m->enc barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                           beforeStages:(MTLStageDispatch | MTLStageBlit)
                      visibilityOptions:MTL4VisibilityOptionDevice];

        resident_address(m, a->x_stage);
        resident_address(m, a->x);
        [m->enc copyFromBuffer:a->x_stage sourceOffset:0 toBuffer:a->x destinationOffset:0 size:x_bytes];

        // Copies and fills first, then one barrier before any kernel reads them.
        id<MTLBuffer> states[MaxLayers] = {nil};
        bool allocated = true;
        for (size_t l = 0; l < layer_count && allocated; ++l) {
            AttentionShape shape = layers[l].is_linear
                ? linear_shape(s)
                : full_shape(run, run->base_pos + (uint32_t)count - 1);
            states[l] = state_memory(m, (__bridge id<MTLBuffer>)*layers[l].state, shape);
            allocated = states[l] != nil;
        }
        NSMutableArray<id<MTLBuffer>> *copies[MaxCuts] = {nil};
        for (size_t i = 0; i < cut_count; ++i) {
            copies[i] = [NSMutableArray array];
            for (size_t l = 0; l < layer_count && allocated; ++l) {
                if (!layers[l].is_linear) continue;
                id<MTLBuffer> copy = pool_take(m, states[l].length);
                allocated = copy != nil;
                if (!copy) break;
                resident_address(m, copy);
                [copies[i] addObject:copy];
            }
        }
        const Cuts places = {cut_count, cuts, copies};
        [m->enc barrierAfterEncoderStages:MTLStageBlit
                      beforeEncoderStages:MTLStageDispatch
                        visibilityOptions:MTL4VisibilityOptionDevice];

        uint32_t qk[MaxLayers] = {0};
        NSUInteger slot = 0;
        for (size_t l = 0; l < layer_count && allocated; ++l) {
            qk[l] = *layers[l].qk_slot;
            layer_pass(m, run, &layers[l], states[l], &qk[l], l == 0, count, &places, slot);
            slot += layers[l].is_linear ? 1 : 0;
        }
        if (allocated) {
            // The last MLP residual and the final norm, straight into the shared buffer.
            add_norm(m, s, 0, (__bridge id<MTLBuffer>)run->final_norm, 0, true, a->x_stage, count);
        }
        [m->enc endEncoding];
        m->enc = nil;
        [m->commands endCommandBuffer];

        bool ran = false;
        if (!allocated) {
            report(error, capacity, @"Could not allocate an attention state");
        } else if (m->uniform_overflow) {
            report(error, capacity, @"Metal uniform buffer overflow");
        } else {
            if (m->residency_changed) {
                [m->residency commit];
                m->residency_changed = false;
            }
            id<MTL4CommandBuffer> submit[] = {m->commands};
            [m->queue commit:submit count:1];
            [m->queue signalEvent:m->done value:++m->done_value];
            ran = [m->done waitUntilSignaledValue:m->done_value timeoutMS:60000];
            if (!ran) report(error, capacity, @"Metal command timed out");
        }
        if (!ran) {
            for (size_t l = 0; l < layer_count; ++l) {
                if (states[l] && states[l] != (__bridge id<MTLBuffer>)*layers[l].state) forget(states[l]);
            }
            for (size_t i = 0; i < cut_count; ++i) {
                for (id<MTLBuffer> copy in copies[i]) forget(copy);
            }
            return false;
        }
        for (size_t l = 0; l < layer_count; ++l) {
            if (states[l] != (__bridge id<MTLBuffer>)*layers[l].state) {
                clef_release(*layers[l].state);
                *layers[l].state = (__bridge_retained void *)states[l];
            }
            if (layers[l].is_linear) *layers[l].qk_slot = qk[l];
        }
        if (*(const uint32_t *)a->invalid.contents) {
            report(error, capacity, @"non-finite value in the GPU pass");
            for (size_t i = 0; i < cut_count; ++i) {
                for (id<MTLBuffer> copy in copies[i]) recycle(copy);
            }
            return false;
        }
        for (size_t i = 0; i < cut_count; ++i) snapshots[i] = (__bridge_retained void *)copies[i];
        memcpy(out, a->x_stage.contents, x_bytes);
        return true;
    }
}
