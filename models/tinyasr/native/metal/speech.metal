#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float logistic(float x) { return 1.f/(1.f+exp(-x)); }

// PCM contains a single 64-sample overlap before the first window. Reflect
// within each window, even when more audio is available in the batch.
kernel void vad_stft(device const float *pcm [[buffer(0)]],device const float *w [[buffer(1)]],
                     device float *spec [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    uint frame=i/129, bin=i%129, imag=129+bin;
    uint start=(frame%4)*128;
    float re=0,im=0;
    for(uint k=0;k<256;k++){
        uint t=start+k;
        float v=pcm[(frame/4)*512+(t<576?t:1150-t)];
        re+=v*w[((bin/16)*256+k)*16+bin%16];
        im+=v*w[((imag/16)*256+k)*16+imag%16];
    }
    spec[i]=sqrt(re*re+im*im);
}

kernel void vad_conv(device const float *x [[buffer(0)]],device const float *w [[buffer(1)]],
                     device const float *bias [[buffer(2)]],device float *y [[buffer(3)]],
                     constant uint4 &shape [[buffer(4)]],uint i [[thread_position_in_grid]]){
    uint frames=shape.x,cin=shape.y,cout=shape.z,stride=shape.w;
    uint outFrames=(frames+stride-1)/stride, row=i/cout, o=i%cout;
    uint block=row/outFrames, t=row%outFrames*stride;
    float v=bias[o];
    for(uint j=0;j<3;j++){
        uint f=t+j-1;
        if(f>=frames)continue;
        for(uint c=0;c<cin;c++){
            v+=x[(block*frames+f)*cin+c]*w[((o/16)*cin*3+c*3+j)*16+o%16];
        }
    }
    y[i]=max(v,0.f);
}

// One group walks the recurrent state in order. State lives in the caller's
// VadState across calls, never in a global stream shared between utterances.
kernel void vad_lstm(device const float *x [[buffer(0)]],device const float4 *wi [[buffer(1)]],
                     device const float4 *wh [[buffer(2)]],device const float *bias [[buffer(3)]],
                     device const float *outw [[buffer(4)]],device const float *outb [[buffer(5)]],
                     device float *state [[buffer(6)]],constant uint &steps [[buffer(7)]],
                     uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]]){
    threadgroup float h[128],parts[16];
    uint j=tid/4, lane=tid%4;
    float cell=state[128+j];
    if(lane==0)h[j]=state[j];
    float4 b=float4(bias[j],bias[j+128],bias[j+256],bias[j+384]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint t=0;t<steps;t++){
        float4 a=0,r=0;
        for(uint k=0;k<32;k++){
            a+=wi[k*512+tid]*x[t*128+4*k+lane];
            r+=wh[k*512+tid]*h[4*k+lane];
        }
        float4 g=a+r;
        g+=simd_shuffle_xor(g,1);
        g+=simd_shuffle_xor(g,2);
        g+=b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float y=0;
        if(lane==0){
            cell=logistic(g.y)*cell+logistic(g.x)*tanh(g.z);
            // The cell can accumulate during long silence. Saturate only
            // the tanh argument, keeping the full recurrent cell value.
            h[j]=logistic(g.w)*tanh(clamp(cell,-10.f,10.f));
            y=max(h[j],0.f)*outw[j];
        }
        float part=simd_sum(y);
        if(tid%32==0)parts[sg]=part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(sg==0){
            float z=simd_sum(tid<16?parts[tid]:0.f);
            if(tid==0)state[256+t]=logistic(z+outb[0]);
        }
    }
    if(lane==0){state[j]=h[j]; state[128+j]=cell;}
}

// Grouped convolution over six token embeddings followed by a causal
// depthwise convolution. The last first-stage output is the residual.
kernel void tdt_context(device const uint *ctx [[buffer(0)]],device const float *embed [[buffer(1)]],
                        device const float *w [[buffer(2)]],device const float *dw [[buffer(3)]],
                        device const float *b [[buffer(4)]],device float *res [[buffer(5)]],
                        device float *y [[buffer(6)]],uint i [[thread_position_in_grid]]){
    uint c=i%512, group=c/4, row=i/512;
    float v=b[c],last=0;
    for(uint t=0;t<4;t++){
        float a=0;
        for(uint k=0;k<3;k++){
            uint token=ctx[row*6+t+k];
            for(uint l=0;l<4;l++){
                a+=embed[token*512+group*4+l]*w[(group*3+k)*16+l*4+c%4];
            }
        }
        last=max(a,0.f);
        v+=dw[c*4+t]*last;
    }
    y[i]=v;
    res[i]=last;
}

kernel void tdt_linear(device const float4 *x [[buffer(0)]],device const float4 *w [[buffer(1)]],
                       device const float *b [[buffer(2)]],device float *y [[buffer(3)]],
                       constant uint2 &shape [[buffer(4)]],uint i [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]){
    uint c=i%shape.x, row=i/shape.x, k=shape.y/4;
    float s=0;
    for(uint j=lane;j<k;j+=32)s+=dot(x[row*k+j],w[c*k+j]);
    s=simd_sum(s);
    if(lane==0)y[i]=s+b[c];
}
// Reuse one tile of vocabulary weights over eight encoder frames.
// Only called for full 8x8 tiles with 512 input channels.
kernel void tdt_tile(device const float *x [[buffer(0)]],device const float *w [[buffer(1)]],
                     device const float *b [[buffer(2)]],device float *y [[buffer(3)]],
                     constant uint &width [[buffer(4)]], uint tile [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]){
    uint col=tile*8%width, row=tile*8/width*8;
    simdgroup_float8x8 acc=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint j=0;j<512;j+=8){
        simdgroup_float8x8 a,v;
        simdgroup_load(a,x+row*512+j,512);
        simdgroup_load(v,w+col*512+j,512,ulong2(0),true);
        simdgroup_multiply_accumulate(acc,a,v,acc);
    }
    threadgroup float sums[64];
    simdgroup_store(acc,sums,8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=lane;j<64;j+=32)y[(row+j/8)*width+col+j%8]=sums[j]+b[col+j%8];
}
kernel void tdt_gate(device const float *x [[buffer(0)]],device float *y [[buffer(1)]],
                     uint i [[thread_position_in_grid]]){
    uint k=i/256*512+i%256;
    float g=x[k+256];
    y[i]=x[k]*g*logistic(g);
}
kernel void tdt_residual(device const float *x [[buffer(0)]],device float *res [[buffer(1)]],
                         device const float *lang [[buffer(2)]],device const float *gate [[buffer(3)]],
                         uint i [[thread_position_in_grid]]){
    res[i]+=gate[0]*x[i]+lang[i%512];
}
kernel void tdt_joint(device const float *ep [[buffer(0)]],device const float *dec [[buffer(1)]],
                      device float *h [[buffer(2)]],constant uint &t [[buffer(3)]],uint i [[thread_position_in_grid]]){
    h[i]=tanh(ep[i%(512*t)]+dec[(i/512/t)*512+i%512]);
}

struct Score {uint ids[4]; float tokens[4], duration[5];};
// Return only the four best tokens with normalized log probabilities and
// all five durations. Token 0 is blank. Resolve ties by smaller token id.
kernel void tdt_top(device const float *logits [[buffer(0)]],device const float *dur [[buffer(1)]],
                    device Score *scores [[buffer(2)]],uint i [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]){
    threadgroup float values[2080];
    float best=-INFINITY;
    for(uint j=lane;j<2080;j+=32){
        float x=logits[i*2080+j];
        values[j]=x;
        best=max(best,x);
    }
    best=simd_max(best);
    float sum=0;
    for(uint j=lane;j<2080;j+=32)sum+=exp(values[j]-best);
    float norm=best+log(simd_sum(sum));
    for(uint p=0;p<4;p++){
        float local=-INFINITY;
        uint idx=2080;
        for(uint j=lane;j<2080;j+=32) {
            if(values[j]>local){local=values[j];idx=j;}
        }
        best=simd_max(local);
        uint id=simd_min(local==best?idx:2080u);
        if(lane==0){scores[i].ids[p]=id;scores[i].tokens[p]=best-norm;}
        if(id==idx && id<2080)values[id]=-INFINITY;
    }
    if(lane==0){
        float m=dur[i*5],s=0;
        for(uint j=1;j<5;j++)m=max(m,dur[i*5+j]);
        for(uint j=0;j<5;j++)s+=exp(dur[i*5+j]-m);
        for(uint j=0;j<5;j++)scores[i].duration[j]=dur[i*5+j]-(m+log(s));
    }
}
