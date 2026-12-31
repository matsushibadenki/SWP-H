#include <metal_stdlib>
using namespace metal;

// One thread per (episode, bank). No future samples are bound to this kernel.
kernel void forecast(device const uint *words [[buffer(0)]],
                     device const float4 *weights [[buffer(1)]],
                     constant uint *gate [[buffer(2)]],
                     device float2 *output [[buffer(3)]],
                     uint idx [[thread_position_in_grid]]) {
    uint row = idx / 64;
    uint state = 0;
    for (uint i = 0; i < 12; ++i) {
        uint word = words[13*row+i];
        uint mask = gate[word >> 1];
        state = (state & ~mask) | ((word & 1) * mask);
    }
    float x = as_type<float>(words[13*row+12]);
    uint base = 8*(idx % 64) + state;
    float4 y = weights[base] + x*weights[base+4];
    output[idx] = 0.5f * float2(y.x+y.y+y.z+y.w, y.x-y.y+y.z-y.w);
}

// E10. Each reference contains the predicted slope for 64 banks x 4 states.
// The first two Hadamard coordinates are the E8 latent pair (scaled by 2).
// Inputs are clamped to +/-2047. By orthogonality the weighted energy is
// bounded by 8 * 16 * 4094^2, which fits in a signed 32-bit integer.
kernel void change_energy(device const short4 *observed [[buffer(0)]],
                          device const short4 *references [[buffer(1)]],
                          device uint *scores [[buffer(2)]],
                          uint idx [[thread_position_in_grid]]) {
    int sum = 0;
    for (uint s = 0; s < 4; ++s) {
        int4 d = int4(observed[4*(idx%64)+s]) - int4(references[4*idx+s]);
        int a = d.x + d.z, b = d.y + d.w;
        int c = d.x - d.z, e = d.y - d.w;
        sum += 4*(a*a + b*b) + 2*(c*c + e*e);
    }
    scores[idx] = uint(sum);
}
