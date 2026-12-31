// Host bridge for a single validation batch. Rust retains all model ownership.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <stdio.h>

int swph_metal(const char *source, const uint32_t *tokens, uint32_t rows,
               uint32_t width, const uint32_t *model, uint32_t *out) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return 1;
        fprintf(stderr, "Metal device: %s\n", device.name.UTF8String);
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:@(source) options:nil error:&error];
        if (!lib) { NSLog(@"%@", error); return 2; }
        id<MTLFunction> fn = [lib newFunctionWithName:@"recall"];
        if (!fn) return 3;
        id<MTLComputePipelineState> pipeline =
            [device newComputePipelineStateWithFunction:fn error:&error];
        if (!pipeline) { NSLog(@"%@", error); return 4; }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLBuffer> input = [device newBufferWithBytes:tokens
            length:sizeof(uint32_t)*(size_t)rows*width options:MTLResourceStorageModeShared];
        id<MTLBuffer> output = [device newBufferWithLength:sizeof(uint32_t)*rows
            options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [cmd computeCommandEncoder];
        if (!input || !output || !encoder) return 5;
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:input offset:0 atIndex:0];
        [encoder setBytes:model length:7*sizeof(uint32_t) atIndex:1];
        [encoder setBytes:&width length:sizeof(width) atIndex:2];
        [encoder setBuffer:output offset:0 atIndex:3];
        [encoder dispatchThreads:MTLSizeMake(rows,1,1)
            threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth,1,1)];
        [encoder endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@",cmd.error); return 6; }
        memcpy(out, output.contents, sizeof(uint32_t)*rows);
        return 0;
    }
}
