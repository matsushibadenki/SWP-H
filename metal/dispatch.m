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

// Reusable E8 pipeline. Each owner issues synchronous, non-overlapping batches.
@interface SWPHForecast : NSObject
@property (strong) id<MTLCommandQueue> queue;
@property (strong) id<MTLComputePipelineState> pipeline, changes;
@property (strong) id<MTLBuffer> input, weights, output;
@end
@implementation SWPHForecast
@end

void *swph_open_forecast(const char *source) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return NULL;
        fprintf(stderr, "Metal device: %s\n", device.name.UTF8String);
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:@(source) options:nil error:&error];
        if (!lib) { NSLog(@"%@", error); return NULL; }
        id<MTLFunction> fn = [lib newFunctionWithName:@"forecast"];
        if (!fn) return NULL;
        SWPHForecast *p = [SWPHForecast new];
        p.pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
        if (!p.pipeline) { NSLog(@"%@", error); return NULL; }
        id<MTLFunction> changes = [lib newFunctionWithName:@"change_energy"];
        if (!changes) return NULL;
        p.changes = [device newComputePipelineStateWithFunction:changes error:&error];
        if (!p.changes) { NSLog(@"%@", error); return NULL; }
        p.queue = [device newCommandQueue];
        p.weights = [device newBufferWithLength:64*8*4*sizeof(float)
            options:MTLResourceStorageModeShared];
        if (!p.queue || !p.weights) return NULL;
        return (__bridge_retained void *)p;
    }
}

int swph_forecast(void *owner, const uint32_t *words, uint32_t rows,
                  const float *weights, const uint32_t *gate, float *output) {
    @autoreleasepool {
        SWPHForecast *p = (__bridge SWPHForecast *)owner;
        if (!p || rows == 0 || rows > 8192) return 1;
        NSUInteger inBytes = rows*13*sizeof(uint32_t);
        NSUInteger outBytes = rows*64*2*sizeof(float);
        if (p.input.length < inBytes || p.output.length < outBytes) {
            p.input = [p.queue.device newBufferWithLength:inBytes options:MTLResourceStorageModeShared];
            p.output = [p.queue.device newBufferWithLength:outBytes options:MTLResourceStorageModeShared];
            if (!p.input || !p.output) return 2;
        }
        memcpy(p.input.contents, words, inBytes);
        memcpy(p.weights.contents, weights, p.weights.length);
        id<MTLCommandBuffer> cmd = [p.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [cmd computeCommandEncoder];
        if (!encoder) return 3;
        [encoder setComputePipelineState:p.pipeline];
        [encoder setBuffer:p.input offset:0 atIndex:0];
        [encoder setBuffer:p.weights offset:0 atIndex:1];
        [encoder setBytes:gate length:3*sizeof(uint32_t) atIndex:2];
        [encoder setBuffer:p.output offset:0 atIndex:3];
        [encoder dispatchThreads:MTLSizeMake(rows*64,1,1)
            threadsPerThreadgroup:MTLSizeMake(p.pipeline.threadExecutionWidth,1,1)];
        [encoder endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@", cmd.error); return 4; }
        memcpy(output,p.output.contents,outBytes);
        return 0;
    }
}

void swph_close_forecast(void *owner) {
    @autoreleasepool {
        SWPHForecast *p = (__bridge_transfer SWPHForecast *)owner;
        (void)p;
    }
}

// Same single-owner queue as forecast. At most active + previous + four memories.
int swph_change_energy(void *owner, const int16_t *observed, const int16_t *references,
                       uint32_t count, uint32_t *scores) {
    @autoreleasepool {
        SWPHForecast *p = (__bridge SWPHForecast *)owner;
        if (!p || count == 0 || count > 6) return 1;
        NSUInteger bytes = 64*16*sizeof(int16_t);
        NSUInteger outBytes = count*64*sizeof(uint32_t);
        if (p.input.length < count*bytes)
            p.input = [p.queue.device newBufferWithLength:count*bytes options:MTLResourceStorageModeShared];
        if (p.output.length < outBytes)
            p.output = [p.queue.device newBufferWithLength:outBytes options:MTLResourceStorageModeShared];
        if (!p.input || !p.output) return 2;
        memcpy(p.weights.contents, observed, bytes);
        memcpy(p.input.contents, references, count*bytes);
        id<MTLCommandBuffer> cmd = [p.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [cmd computeCommandEncoder];
        if (!encoder) return 3;
        [encoder setComputePipelineState:p.changes];
        [encoder setBuffer:p.weights offset:0 atIndex:0];
        [encoder setBuffer:p.input offset:0 atIndex:1];
        [encoder setBuffer:p.output offset:0 atIndex:2];
        [encoder dispatchThreads:MTLSizeMake(count*64,1,1)
            threadsPerThreadgroup:MTLSizeMake(p.changes.threadExecutionWidth,1,1)];
        [encoder endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@",cmd.error); return 4; }
        memcpy(scores, p.output.contents, outBytes);
        return 0;
    }
}

// E27 uses the same synchronous buffer ownership for rectangular products.
void *swph_open_transplant(const char *source) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return NULL;
        fprintf(stderr, "Metal device: %s\n", device.name.UTF8String);
        NSError *error = nil;
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.fastMathEnabled = NO;
        id<MTLLibrary> library = [device newLibraryWithSource:@(source) options:options error:&error];
        if (!library) { NSLog(@"%@", error); return NULL; }
        id<MTLFunction> function = [library newFunctionWithName:@"transplant_product"];
        if (!function) return NULL;
        SWPHForecast *owner = [SWPHForecast new];
        owner.pipeline = [device newComputePipelineStateWithFunction:function error:&error];
        owner.queue = [device newCommandQueue];
        if (!owner.pipeline) { NSLog(@"%@", error); return NULL; }
        if (!owner.queue) return NULL;
        return (__bridge_retained void *)owner;
    }
}

int swph_transplant_product(void *handle, const float *a, const float *b,
                            const uint32_t *shape, float *out) {
    @autoreleasepool {
        SWPHForecast *owner = (__bridge SWPHForecast *)handle;
        if (!owner) return 1;
        for (int i = 0; i < 3; ++i) {
            if (shape[i] == 0 || shape[i] > 8192) return 1;
        }
        size_t rows = shape[0], inner = shape[1], cols = shape[2];
        size_t aBytes = rows * inner * sizeof(float);
        size_t bBytes = inner * cols * sizeof(float);
        size_t outBytes = rows * cols * sizeof(float);
        id<MTLDevice> device = owner.queue.device;
        if (owner.input.length < aBytes)
            owner.input = [device newBufferWithLength:aBytes options:MTLResourceStorageModeShared];
        if (owner.weights.length < bBytes)
            owner.weights = [device newBufferWithLength:bBytes options:MTLResourceStorageModeShared];
        if (owner.output.length < outBytes)
            owner.output = [device newBufferWithLength:outBytes options:MTLResourceStorageModeShared];
        if (!owner.input || !owner.weights || !owner.output) return 2;
        memcpy(owner.input.contents, a, aBytes);
        memcpy(owner.weights.contents, b, bBytes);
        id<MTLCommandBuffer> command = [owner.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) return 3;
        [encoder setComputePipelineState:owner.pipeline];
        [encoder setBuffer:owner.input offset:0 atIndex:0];
        [encoder setBuffer:owner.weights offset:0 atIndex:1];
        [encoder setBytes:shape length:3*sizeof(uint32_t) atIndex:2];
        [encoder setBuffer:owner.output offset:0 atIndex:3];
        [encoder dispatchThreads:MTLSizeMake(rows*cols,1,1)
            threadsPerThreadgroup:MTLSizeMake(owner.pipeline.threadExecutionWidth,1,1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@", command.error); return 4; }
        memcpy(out, owner.output.contents, outBytes);
        return 0;
    }
}

void swph_close_transplant(void *owner) {
    swph_close_forecast(owner);
}
