#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

typedef id<MTLBuffer> Buf;
typedef id<MTLComputeCommandEncoder> Compute;
@interface SpeechGPU : NSObject
@property(nonatomic,strong) id<MTLDevice> device;
@property(nonatomic,strong) id<MTLCommandQueue> queue;
@property(nonatomic,strong) NSMutableDictionary *pipelines;
@property(nonatomic,strong) NSMutableArray *weights;
@property(nonatomic,strong) NSMutableArray *work;
@end
@implementation SpeechGPU
@end

// Each handle serves either Silero or TDT. All weights are copied once.
void *speech_open(const char *source, int vad, const float *const *weights, const size_t *sizes) {
    @autoreleasepool {
        SpeechGPU *gpu = [SpeechGPU new];
        gpu.device = MTLCreateSystemDefaultDevice();
        gpu.queue = [gpu.device newCommandQueue];
        if (!gpu.queue) return NULL;
        gpu.pipelines = [NSMutableDictionary dictionary];
        gpu.weights = [NSMutableArray array];
        gpu.work = [NSMutableArray array];
        NSError *error = nil;
        id<MTLLibrary> lib = [gpu.device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                                    options:nil error:&error];
        if (!lib) { NSLog(@"Speech shaders: %@", error); return NULL; }
        NSArray *names = vad ? @[@"vad_stft",@"vad_conv",@"vad_lstm"]
                             : @[@"tdt_context",@"tdt_linear",@"tdt_tile",@"tdt_gate",@"tdt_residual",@"tdt_joint",@"tdt_top"];
        for (NSString *name in names) {
            id<MTLFunction> f = [lib newFunctionWithName:name];
            if (!f) return NULL;
            id<MTLComputePipelineState> p = [gpu.device newComputePipelineStateWithFunction:f error:&error];
            if (!p || p.threadExecutionWidth!=32 || p.maxTotalThreadsPerThreadgroup<([name isEqualToString:@"vad_lstm"] ? 512 : 128)) {
                NSLog(@"Speech pipeline %@: %@",name,error); return NULL;
            }
            gpu.pipelines[name]=p;
        }
        for (unsigned i=0;i<(vad?14:18);i++) {
            Buf w = [gpu.device newBufferWithBytes:weights[i] length:sizes[i]*4 options:MTLResourceStorageModeShared];
            if (!w) return NULL;
            [gpu.weights addObject:w];
        }
        // Up to 256 VAD windows or 4 hypotheses x 8 encoder frames.
        NSArray *workspace = vad ? @[@(64+512*256),@(516*256),@(512*256),@(256+256)]
            : @[@24,@4096,@2048,@2048,@2048,@4096,@16384,@(32*2080),@160,@(32*13)];
        for (NSNumber *count in workspace) {
            Buf b = [gpu.device newBufferWithLength:count.unsignedIntegerValue*4 options:MTLResourceStorageModeShared];
            if (!b) return NULL;
            [gpu.work addObject:b];
        }
        return (__bridge_retained void *)gpu;
    }
}
void speech_close(void *handle) {
    @autoreleasepool { (void)CFBridgingRelease(handle); }
}

static void dispatch(SpeechGPU *gpu, Compute enc, NSString *kernel, NSArray *buffers,
                     const unsigned *params, unsigned count, unsigned threads, unsigned group) {
    [enc setComputePipelineState:gpu.pipelines[kernel]];
    for (NSUInteger j=0;j<buffers.count;j++) [enc setBuffer:buffers[j] offset:0 atIndex:j];
    if (count) [enc setBytes:params length:count*4 atIndex:buffers.count];
    [enc dispatchThreads:MTLSizeMake(threads,1,1) threadsPerThreadgroup:MTLSizeMake(group,1,1)];
}
static int complete(id<MTLCommandBuffer> cb, Compute enc) {
    if (!enc) return 0;
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status!=MTLCommandBufferStatusCompleted) {
        NSLog(@"Speech command failed: %@",cb.error);
        return 0;
    }
    return 1;
}
int speech_vad(void *handle, const float *ctx, const float *pcm, float *h, float *c,
               float *prob, unsigned n) {
    @autoreleasepool {
        if (n==0 || n>256) return 0;
        SpeechGPU *gpu = (__bridge SpeechGPU *)handle;
        NSArray *w=gpu.weights, *b=gpu.work;
        Buf input=b[0], state=b[3];
        float *x=input.contents, *s=state.contents;
        memcpy(x,ctx,64*4);
        memcpy(x+64,pcm,512*n*4);
        memcpy(s,h,128*4);
        memcpy(s+128,c,128*4);
        id<MTLCommandBuffer> cb=[gpu.queue commandBuffer];
        Compute e=[cb computeCommandEncoder];
        dispatch(gpu,e,@"vad_stft",@[input,w[0],b[1]],NULL,0,n*516,128);
        const unsigned dims[][4]={{4,129,128,1},{4,128,64,2},{2,64,64,2},{1,64,128,1}};
        for(unsigned i=0;i<4;i++){
            const unsigned *d=dims[i];
            dispatch(gpu,e,@"vad_conv",@[b[1+i%2],w[1+i*2],w[2+i*2],b[2-i%2]],
                     d,4,n*d[0]/d[3]*d[2],128);
        }
        dispatch(gpu,e,@"vad_lstm",@[b[1],w[9],w[10],w[11],w[12],w[13],state],&n,1,512,512);
        if (!complete(cb,e)) return 0;
        for(unsigned i=0;i<256+n;i++) if(!isfinite(s[i]))return 0;
        memcpy(h,s,128*4);
        memcpy(c,s+128,128*4);
        memcpy(prob,s+256,n*4);
        return 1;
    }
}

static void linear(SpeechGPU *g, Compute e, unsigned idx, Buf x, Buf dst,
                   unsigned rows, unsigned n, unsigned k) {
    if (rows%8==0 && n%8==0 && k==512) {
        dispatch(g,e,@"tdt_tile",@[x,g.weights[idx],g.weights[idx+1],dst],&n,1,rows*n/64*32,32);
        return;
    }
    unsigned shape[]={n,k};
    dispatch(g,e,@"tdt_linear",@[x,g.weights[idx],g.weights[idx+1],dst],shape,2,rows*n*32,32);
}
int speech_tdt(void *handle, const float *enc, const unsigned *contexts,
               unsigned t, unsigned m, void *scores) {
    @autoreleasepool {
        if (!t || !m || t>8 || m>4) return 0;
        SpeechGPU *g=(__bridge SpeechGPU *)handle;
        NSArray *w=g.weights,*b=g.work;
        Buf tokens=b[0], audio=b[1],res=b[2],x=b[3],y=b[4],ep=b[5],joint=b[6],
            logits=b[7],dur=b[8],output=b[9];
        memcpy(tokens.contents,contexts,m*6*4);
        memcpy(audio.contents,enc,t*512*4);
        id<MTLCommandBuffer> cb=[g.queue commandBuffer];
        Compute e=[cb computeCommandEncoder];
        dispatch(g,e,@"tdt_context",@[tokens,w[0],w[1],w[2],w[3],res,x],NULL,0,m*512,128);
        linear(g,e,6,x,y,m,512,512);
        dispatch(g,e,@"tdt_gate",@[y,x],NULL,0,m*256,128);
        linear(g,e,8,x,y,m,512,256);
        dispatch(g,e,@"tdt_residual",@[y,res,w[4],w[5]],NULL,0,m*512,128);
        linear(g,e,10,res,x,m,512,512);
        linear(g,e,12,audio,ep,t,512,512);
        dispatch(g,e,@"tdt_joint",@[ep,x,joint],&t,1,m*t*512,128);
        linear(g,e,14,joint,logits,m*t,2080,512);
        linear(g,e,16,joint,dur,m*t,5,512);
        dispatch(g,e,@"tdt_top",@[logits,dur,output],NULL,0,m*t*32,32);
        if (!complete(cb,e)) return 0;
        memcpy(scores,output.contents,m*t*13*4);
        return 1;
    }
}
