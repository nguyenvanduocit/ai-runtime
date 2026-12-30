#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct P {
    uint t, chunk, left, reserved;
    uint d, k, flags, residual;
    float a, b, c, e;
};
inline float sigmoid(float x) { return 1.f/(1.f+exp(-x)); }

// Four SIMD groups compute a 32 x 32 tile. Read the CPU kernels' panels of 64
// outputs in 8-code words. Dequantized weights live only in threadgroup RAM.
template<bool quant>
inline void project(device const float *x, device const uint *w, device const float *scales,
                    device const float *bias, device const float *skip, device float *out,
                    constant P &p, uint2 tile, uint tid, uint sg, uint lane,
                    threadgroup half *A, threadgroup half *B, threadgroup float *C) {
    uint m0=tile.y*32, n0=tile.x*32;
    uint row=(sg/2)*16, col=(sg%2)*16;
    simdgroup_float8x8 acc[2][2];
    #pragma unroll
    for (uint i=0;i<2;i++) for (uint j=0;j<2;j++)
        acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    uint r=tid/4, h=(tid%4)*8, n=n0+r;
    for (uint k0=0;k0<p.k;k0+=32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint s=0;s<8;s+=4){
            float4 v=0;
            if(m0+r<p.t) v=*(device const float4*)(x+(m0+r)*p.k+k0+h+s);
            *(threadgroup half4*)(A+r*32+h+s)=half4(v);
        }
        half4 lo=0,hi=0;
        if(n<p.d){
            if(quant){
                uint k=k0+h;
                uint word=w[(n/64)*p.k*8+(k/8)*64+n%64];
                float scale=scales[(n/64)*p.k+(k/64)*64+n%64];
                lo=half4(float4(as_type<char4>((word<<4)&0xf0f0f0f0u))*scale);
                hi=half4(float4(as_type<char4>(word&0xf0f0f0f0u))*scale);
            } else {
                device const float *f=scales+(n/16)*p.k*16+(k0+h)*16+n%16;
                lo=half4(f[0],f[16],f[32],f[48]);
                hi=half4(f[64],f[80],f[96],f[112]);
            }
        }
        *(threadgroup half4*)(B+r*32+h)=lo;
        *(threadgroup half4*)(B+r*32+h+4)=hi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for(uint k=0;k<32;k+=8){
            simdgroup_half8x8 a[2],b[2];
            #pragma unroll
            for(uint i=0;i<2;i++){
                simdgroup_load(a[i],A+(row+i*8)*32+k,32);
                simdgroup_load(b[i],B+(col+i*8)*32+k,32,ulong2(0),true);
            }
            #pragma unroll
            for(uint i=0;i<2;i++) for(uint j=0;j<2;j++)
                simdgroup_multiply_accumulate(acc[i][j],a[i],b[j],acc[i][j]);
        }
    }
    threadgroup float *res=C+sg*256;
    #pragma unroll
    for(uint i=0;i<2;i++) for(uint j=0;j<2;j++)
        simdgroup_store(acc[i][j],res+i*128+j*8,16);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=lane;i<256;i+=32){
        uint y=m0+row+i/16,z=n0+col+i%16;
        if(y<p.t && z<p.d){
            float value=res[i];
            if(p.flags&4) value*=3.f;
            if(p.flags&8) value+=bias[z];
            if(p.flags&2) value*=sigmoid(value);
            if(p.flags&1) value+=skip[y*p.d+z];
            out[y*p.d+z]=value;
        }
    }
}

#define PARAM constant P &p [[buffer(8)]]
#define LINEAR(NAME,Q) \
kernel void NAME(device const float *x [[buffer(0)]],device const uint *w [[buffer(1)]], \
 device const float *s [[buffer(2)]],device const float *b [[buffer(3)]], \
 device const float *skip [[buffer(4)]],device float *out [[buffer(5)]], PARAM, \
 uint2 tile [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]], \
 uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) { \
 threadgroup half A[1024],B[1024]; threadgroup float C[1024]; \
 project<Q>(x,w,s,b,skip,out,p,tile,tid,sg,lane,A,B,C); }
LINEAR(zap_int4,true)
LINEAR(zap_dense,false)

#define ID uint i [[thread_position_in_grid]]
#define ROW uint r [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
kernel void zap_init(device float *x [[buffer(0)]],device float *bypass [[buffer(1)]],PARAM, ID){
    if(i>=p.t*p.d) return;
    bypass[i]=x[i]*p.b;
    x[i]*=p.a;
}
kernel void zap_copy(device float *x [[buffer(0)]],device float *dst [[buffer(1)]],PARAM, ID){
    if(i<p.t*p.d) dst[i]=x[i];
}
kernel void zap_rms(device const float *x [[buffer(0)]],device float *y [[buffer(1)]],PARAM, ROW){
    float ss=0;
    for(uint j=lane;j<p.d;j+=32){float a=x[r*p.d+j]; ss+=a*a;}
    float scale=p.a*rsqrt(simd_sum(ss)/p.d+p.b);
    for(uint j=lane;j<p.d;j+=32) y[r*p.d+j]=x[r*p.d+j]*scale;
}
kernel void zap_gates(device const float *vg [[buffer(0)]],device const float *w [[buffer(1)]],
                      device float *v [[buffer(2)]],device float *mean [[buffer(3)]],PARAM, ID){
    // A SIMD group scans one channel. Carry the accumulated sum
    // across strips of 32 timestamps without writing a partial buffer.
    uint c=i/32,lane=i%32;
    if(c>=p.d)return;
    float carry=0;
    for(uint base=0;base<p.t;base+=32){
        uint r=base+lane, j=r*768+c;
        float val=r<p.t ? vg[j]*sigmoid(vg[j+256]) : 0.f;
        float sum=carry+simd_prefix_inclusive_sum(val);
        carry=simd_broadcast(sum,31);
        if(r<p.t){
            v[r*256+c]=val;
            mean[r*256+c]=sum/(r+1)*w[c];
        }
    }
}

// One group per query/head. Keep only that query's valid scores on chip.
// The precomputed relative-position table is centered at p.d-1.
kernel void zap_attention(device const float4 *qkp [[buffer(0)]],device const float *v [[buffer(1)]],
        device const float *mean [[buffer(2)]],device const float *vg [[buffer(3)]],
        device const float *rel [[buffer(4)]],device float *out [[buffer(5)]],PARAM, ROW,
        uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scores[1536],reduce[4];
    uint t=r/4, head=r%4;
    uint lo=0,hi=p.t;
    if(p.chunk>0){
        uint c=t/p.chunk;
        lo=(c>p.left? c-p.left:0u)*p.chunk;
        hi=min(hi,(c+1)*p.chunk);
    }
    float best=-INFINITY;
    float4 pos=qkp[t*100+96+head];
    for(uint j=lo+lane;j<hi;j+=128){
        float s=0;
        #pragma unroll
        for(uint l=0;l<12;l++)
            s+=dot(qkp[t*100+head*12+l],qkp[j*100+48+head*12+l]);
        s*=rsqrt(48.f);
        for(uint l=0;l<4;l++)s+=pos[l]*rel[(head*4+l)*(2*p.d-1)+p.d-1+j-t];
        scores[j]=s;
        best=max(best,s);
    }
    float m=simd_max(best);
    if(lane%32==0)reduce[sg]=m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    best=max(max(reduce[0],reduce[1]),max(reduce[2],reduce[3]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum=0;
    for(uint j=lo+lane;j<hi;j+=128) {
        float value=exp(scores[j]-best);
        scores[j]=value;
        sum+=value;
    }
    sum=simd_sum(sum);
    if(lane%32==0)reduce[sg]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(lane<64){
        uint c=head*64+lane;
        float acc=0;
        for(uint j=lo;j<hi;j++) acc+=scores[j]*v[j*256+c];
        float denom=reduce[0]+reduce[1]+reduce[2]+reduce[3];
        out[t*256+c]=(acc/denom+mean[t*256+c])*sigmoid(vg[t*768+512+c]);
    }
}

kernel void zap_mean(device const float *xy [[buffer(0)]],device const float *w [[buffer(1)]],
                     device float *mean [[buffer(2)]],PARAM, ID){
    uint c=i/32,lane=i%32;
    if(c>=p.d)return;
    float carry=0;
    for(uint base=0;base<p.t;base+=32){
        uint r=base+lane;
        float x=r<p.t ? xy[r*2*p.d+c] : 0.f;
        float sum=carry+simd_prefix_inclusive_sum(x);
        carry=simd_broadcast(sum,31);
        if(r<p.t) mean[r*p.d+c]=sum/(r+1)*w[c];
    }
}
kernel void zap_depth(device const float *xy [[buffer(0)]],device const float *mean [[buffer(1)]],
                      device const float *dw [[buffer(2)]],device float *dst [[buffer(3)]],PARAM, ID){
    if(i>=p.d*p.t)return;
    uint t=i/p.d,c=i%p.d;
    float x=0;
    for(uint j=0;j<=min(30u,t);j++) x+=dw[(30-j)*p.d+c]*xy[(t-j)*2*p.d+c];
    x=(x+mean[i])*sigmoid(xy[t*2*p.d+p.d+c]);
    dst[i]=x*sigmoid(x);
}
kernel void zap_mix(device float *src [[buffer(0)]],device const float *end [[buffer(1)]],
                    device float *ss [[buffer(2)]],PARAM, ROW){
    float sum=0;
    for(uint j=lane;j<p.d;j+=32){
        uint i=r*p.d+j;
        float v=src[i]+0.25f*(end[i]-src[i]);
        src[i]=v;
        sum+=v*v;
    }
    float total=simd_sum(sum);
    if(lane==0)ss[r]=total/p.d;
}
kernel void zap_seq(device float *src [[buffer(0)]],device const float *ss [[buffer(1)]],
                    device float *bypass [[buffer(2)]],PARAM, ROW){
    float s=0;
    for(uint j=lane;j<=r;j+=32)s+=ss[j];
    float mult=p.a*sqrt((p.c+r+1)/max(p.e+simd_sum(s),1e-12f))+p.b;
    for(uint j=lane;j<p.d;j+=32){
        uint i=r*p.d+j;
        src[i]=clamp(src[i]*mult,-5.f,5.f);
        bypass[i]+=as_type<float>(p.residual)*src[i];
    }
}
