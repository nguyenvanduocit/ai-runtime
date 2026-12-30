#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
struct Params { uint m,n,k; };
// Four simdgroups multiply 32x32 signed INT8 tiles. Float products are exact.
// Restart FP32 accumulation every 512 terms so partial sums fit in 24 bits.
kernel void project(device const char4 *x [[buffer(0)]], device const char4 *w [[buffer(1)]],
                    device int *y [[buffer(2)]], constant Params &p [[buffer(3)]],
                    uint2 gid [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 a[256], b[256];
    threadgroup float c[1024];
    const uint r=gid.y*32, s=gid.x*32, i=sg/2*16, j=sg%2*16;
    int total[8]={};
    for(uint start=0;start<p.k;start+=512) {
        simdgroup_float8x8 acc[4];
        for(uint l=0;l<4;l++) acc[l]=make_filled_simdgroup_matrix<float,8,8>(0);
        for(uint k=start;k<min(p.k,start+512);k+=32){
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for(uint at=t;at<256;at+=128){
                uint row=at/8, off=k/4+(at%8);
                a[at]=r+row<p.m?float4(x[(r+row)*(p.k/4)+off]):float4(0);
                b[at]=float4(w[(s+row)*(p.k/4)+off]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for(uint d=0;d<32;d+=8){
                simdgroup_float8x8 av[2],bv[2];
                for(uint l=0;l<2;l++){
                    simdgroup_load(av[l],(threadgroup float*)a+(i+l*8)*32+d,32);
                    simdgroup_load(bv[l],(threadgroup float*)b+(j+l*8)*32+d,32,ulong2(0),true);
                }
                for(uint l=0;l<4;l++) simdgroup_multiply_accumulate(acc[l],av[l/2],bv[l%2],acc[l]);
            }
        }
        for(uint l=0;l<4;l++)simdgroup_store(acc[l],c+sg*256+l/2*128+l%2*8,16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for(uint l=0;l<8;l++) total[l]+=int(c[sg*256+lane+l*32]);
    }
    for(uint l=0;l<8;l++) {
        uint row=r+i+lane/16+l*2;
        if(row<p.m)y[row*p.n+s+j+lane%16]=total[l];
    }
}
