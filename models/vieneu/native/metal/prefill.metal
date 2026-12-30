// Compiled with project.metal. The prompt uses global
// quantization for shared inputs, but per-row ranges for out and down.
struct QParams { float scale; int zero; };
inline QParams params(float lo, float hi) {
    float scale = hi > lo ? (hi-lo)/255.f : 1.f;
    return {scale, int(clamp(rint(-lo/scale),0.f,255.f))-128};
}
inline char quant(float v, QParams p) {
    return char(clamp(int(rint(v/p.scale))+p.zero,-128,127));
}
inline float unpack(int a, float scale, int sum, QParams p) {
    return float(a-p.zero*sum)*(p.scale*scale);
}

// One SIMD group per row. Compute the quantization extrema while
// normalizing, so the global pass only needs to reduce two floats per row.
kernel void rms_range(device const float *x, device const float *w,
                      device float *out, device float2 *ranges,
                      uint row [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint i=row*768+lane;
    float sum=0.f, lo=0.f, hi=0.f;
    for(uint j=0;j<768;j+=32) sum+=x[i+j]*x[i+j];
    float inv=1.f/sqrt(simd_sum(sum)/768.f+1e-6f);
    for(uint j=0;j<768;j+=32) {
        float v=x[i+j]*inv*w[lane+j];
        out[i+j]=v;
        lo=min(lo,v); hi=max(hi,v);
    }
    lo=simd_min(lo); hi=simd_max(hi);
    if(!lane) ranges[row]=float2(lo,hi);
}
kernel void global_scale(device const float2 *ranges, device QParams *scale, constant uint &m,
                         uint lane [[thread_index_in_simdgroup]]) {
    float lo=0, hi=0;
    for(uint i=lane;i<m;i+=32) { lo=min(lo,ranges[i].x); hi=max(hi,ranges[i].y); }
    lo=simd_min(lo); hi=simd_max(hi);
    if(!lane) scale[0]=params(lo,hi);
}
kernel void encode_global(device const float *x, device const QParams *scale, device char *out,
                          uint i [[thread_position_in_grid]]) {
    out[i]=quant(x[i],scale[0]);
}

// 12 query heads, 4 KV heads. Each lane owns both halves of one RoPE pair.
kernel void split_rope(device const int *raw, device const float *scale, device const int *sum,
                       device const QParams *p, device const float *qn, device const float *kn,
                       device const float2 *rope, device float *q, device float *k, device float *v,
                       uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row=group/16, head=group%16, col=head*64+lane;
    uint i=row*1280+col;
    float a=unpack(raw[i],scale[col],sum[col],p[0]);
    float b=unpack(raw[i+32],scale[col+32],sum[col+32],p[0]);
    float inv=1.f/sqrt(simd_sum(a*a+b*b)/64.f+1e-6f);
    device const float *norm=head<12?qn:kn;
    a*=inv*norm[lane]; b*=inv*norm[lane+32];
    float2 sc=rope[row*32+lane];
    uint pos=head<12?row*768+col:row*256+col-768;
    device float *dst=head<12?q:k;
    dst[pos]=a*sc.y-b*sc.x; dst[pos+32]=a*sc.x+b*sc.y;
    if(head>=12) {
        v[pos]=unpack(raw[i+256],scale[col+256],sum[col+256],p[0]);
        v[pos+32]=unpack(raw[i+288],scale[col+288],sum[col+288],p[0]);
    }
}

// Causal GQA. Keep one row of scores per group instead of a quadratic
// attention matrix. The 1024-token bound is also checked by the host.
kernel void causal(device const float4 *q, device const float4 *k, device const float2 *v,
                   device float2 *output, uint group [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
    uint row=group/12, kvHead=(group%12)/3;
    threadgroup float score[1024];
    float peak=-INFINITY;
    for(uint j=lane;j<=row;j+=32) {
        float s=0;
        for(uint d=0;d<16;++d) s+=dot(q[group*16+d],k[j*64+kvHead*16+d]);
        peak=max(peak,s); score[j]=s;
    }
    peak=simd_max(peak);
    float total=0;
    for(uint j=lane;j<=row;j+=32) {
        float e=exp((score[j]-peak)*0.125f);
        score[j]=e; total+=e;
    }
    float inv=1.f/simd_sum(total);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float2 out=0;
    for(uint j=0;j<=row;++j) out+=v[j*128+kvHead*32+lane]*(score[j]*inv);
    output[group*32+lane]=out;
}
kernel void encode_row(device const float *x, device QParams *p, device char *out,
                       uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint i=row*768+lane;
    float lo=0,hi=0;
    for(uint j=0;j<768;j+=32){lo=min(lo,x[i+j]);hi=max(hi,x[i+j]);}
    QParams r=params(simd_min(lo),simd_max(hi));
    if(!lane) p[row]=r;
    for(uint j=0;j<768;j+=32) out[i+j]=quant(x[i+j],r);
}
kernel void residual(device const int *raw, device const float *scale, device const int *sum,
                     device const QParams *p, device float *x, uint i [[thread_position_in_grid]]) {
    x[i]+=unpack(raw[i],scale[i%768],sum[i%768],p[i/768]);
}
kernel void swiglu(device const int *raw, device const float *scale, device const int *sum,
                   device const QParams *p, device float *x, uint i [[thread_position_in_grid]]) {
    uint col=i%3072, j=(i/3072)*6144+col;
    float g=unpack(raw[j],scale[col],sum[col],p[0]);
    float u=unpack(raw[j+3072],scale[col+3072],sum[col+3072],p[0]);
    x[i]=g/(1.f+exp(-g))*u;
}
kernel void encode_down(device const float *x, device QParams *p, device char *out,
                        uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint i=row*3072+lane;
    float lo=0,hi=0;
    for(uint j=0;j<3072;j+=32){lo=min(lo,x[i+j]);hi=max(hi,x[i+j]);}
    QParams r=params(simd_min(lo),simd_max(hi));
    if(!lane) p[row]=r;
    for(uint j=0;j<3072;j+=32) out[i+j]=quant(x[i+j],r);
}
