from pathlib import Path
s=Path('../../../src/kernels/cuda/dflash2_mxfp4.cu').read_text().replace('n > 7680','n > 12288')
p=s[s.index('__global__ void project'):s.index('__global__ void finish')].replace('void project','void project8')
p=p[:p.index('        unsigned e =')] + '''        int exp = w.scales[(base+g)*16+lane%16];
        float scale = __int_as_float(exp<<23);
        I4 w8 = reinterpret_cast<const I4*>(w.codes)[(base+g)*32+lane];
        F8 v = {};
        v = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(act.xy,w8.xy,v);
        v = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(act.zw,w8.zw,v);
        acc += v * scale;
''' + p[p.index('    }\n    const int width'):]
s=s.replace('__global__ void finish',p+'__global__ void finish')
s=s[:s.rindex('}  // namespace strata')] + s[s.index('void df2_mx_project'):].replace('void df2_mx_project','void mx8_project').replace('project<<<','project8<<<')
Path('kernels.inc').write_text(s)
