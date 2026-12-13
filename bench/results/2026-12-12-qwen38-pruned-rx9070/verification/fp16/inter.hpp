// Six-row prototype over ordinary GGML Q8_0 blocks.
#include <hip/hip_runtime.h>
using H2 = _Float16 __attribute__((ext_vector_type(2)));
using V4 = float __attribute__((ext_vector_type(4)));
using I4 = unsigned __attribute__((ext_vector_type(4)));
__device__ inline H2 pair8(unsigned a, unsigned sel) {
    // Signed byte -> biased unsigned -> half mantissa, exact in [-128,127].
    unsigned bits = __builtin_amdgcn_perm(0x64646464u, a ^ 0x80808080u, sel);
    return __builtin_bit_cast(H2, bits) - (_Float16)1152;
}
template<int M, int V>
__global__ void q8_half(const _Float16* __restrict__ d,
                        const float* __restrict__ x, float* out, int k, int n) {
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    float a[M] = {};
    for (int col = lane * V; col < k; col += 32 * V) {
        const float scale = d[((row*k + col) / 32)*17];
        unsigned code[V/4];
        __builtin_memcpy(code, (const unsigned short*)d + (row*k+col)/2 + (row*k+col)/32 + 1, V);
        #pragma unroll
        for(int r=0;r<M;r++){
            float t=0;
            #pragma unroll
            for(int j=0;j<V/4;j++){
                V4 f = reinterpret_cast<const V4*>(x+r*k+col)[j];
                H2 lo = __builtin_convertvector(f.xy,H2), hi = __builtin_convertvector(f.zw,H2);
                t = __builtin_amdgcn_fdot2(pair8(code[j],0x04010400u),lo,t,false);
                t = __builtin_amdgcn_fdot2(pair8(code[j],0x04030402u),hi,t,false);
            }
            a[r] += t * scale;
        }
    }
    #pragma unroll
    for (int r=0;r<M;r++) {
        for(int i=16;i>0;i>>=1)a[r]+=__shfl_xor(a[r],i,32);
        if(!lane)out[r*n+row]=a[r];
    }
}
