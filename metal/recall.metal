#include <metal_stdlib>
using namespace metal;

// One stream per thread. Learn the three actions and four readout codes on CPU.
kernel void recall(device const uint *tokens [[buffer(0)]],
                   constant uint *model [[buffer(1)]],
                   constant uint &width [[buffer(2)]],
                   device uint *out [[buffer(3)]],
                   uint row [[thread_position_in_grid]]) {
    uint state = 0;
    for (uint i=0; i<width; ++i) {
        uint token = tokens[row*width+i];
        uint mask = model[token >> 1];
        state = (state & ~mask) | ((token & 1) * mask);
    }
    out[row] = model[3+state];
}
