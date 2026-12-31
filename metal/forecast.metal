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
