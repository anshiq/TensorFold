// Shared exact BF16 / FP8-E4M3 / NVFP4 helpers matching Fold8 CPU (cpu_projection.zig, cpu_gpu.zig, cpu_gdn.zig).
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_KHR_shader_subgroup_shuffle : require

#define TF_CACHE_PARTS 32

float bf(uint16_t bits) {
    return uintBitsToFloat(uint(bits) << 16u);
}

uint16_t to_bf16(float x) {
    uint bits = floatBitsToUint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return uint16_t((bits >> 16u) | 0x40u);
    return uint16_t((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
}

float cut(float x) {
    return bf(to_bf16(x));
}

float tf_sigmoid(float x) {
    float e = exp(-abs(x));
    return (x < 0.0 ? e : 1.0) / (1.0 + e);
}

float tf_silu(float x) {
    float e = exp(-abs(x));
    return (x < 0.0 ? x * e : x) / (1.0 + e);
}

const float FP4_LUT[16] = float[16](
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
);

float fp4_decode(uint n) {
    uint e = (n >> 1u) & 3u;
    uint m = n & 1u;
    uint mag = (e == 0u) ? (m * 0x3f000000u) : (((e + 126u) << 23u) | (m << 22u));
    return uintBitsToFloat(((n & 8u) << 28u) | mag);
}

float fp8_e4m3(uint8_t code) {
    uint c = uint(code);
    uint e = (c >> 3u) & 15u;
    uint m = c & 7u;
    if (e == 15u && m == 7u) return uintBitsToFloat(0x7fc00000u);
    uint sign = (c & 128u) << 24u;
    if (e == 0u) return uintBitsToFloat(floatBitsToUint(float(m) * (1.0 / 512.0)) | sign);
    return uintBitsToFloat(sign | ((e + 120u) << 23u) | (m << 20u));
}

float xor_reduce32(float v) {
    v += subgroupShuffleXor(v, 16u);
    v += subgroupShuffleXor(v, 8u);
    v += subgroupShuffleXor(v, 4u);
    v += subgroupShuffleXor(v, 2u);
    v += subgroupShuffleXor(v, 1u);
    return v;
}
