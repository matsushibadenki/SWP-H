#include <metal_stdlib>
using namespace metal;

kernel void transplant_product(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    constant uint *shape [[buffer(2)]],
    device float *out [[buffer(3)]],
    uint index [[thread_position_in_grid]]) {
    uint row = index / shape[2];
    uint col = index % shape[2];
    float sum = 0.0f;
    for (uint k = 0; k < shape[1]; ++k)
        sum = fma(a[row * shape[1] + k], b[k * shape[2] + col], sum);
    out[index] = sum;
}
