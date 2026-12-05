#include "ember/backend.hpp"

#include "backend_internal.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>

namespace ember {
namespace {

constexpr char matvec_source[] = R"metal(
#include <metal_stdlib>
using namespace metal;

kernel void ember_matvec(device const float* weights [[buffer(0)]],
                         device const float* input [[buffer(1)]],
                         device float* output [[buffer(2)]],
                         constant uint& columns [[buffer(3)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint lanes [[threads_per_simdgroup]]) {
    // A SIMD group owns one row. Neighboring lanes read neighboring columns.
    const ulong offset = ulong(row) * columns;
    float partial = 0.0f;
    for (ulong column = lane; column < columns; column += lanes) {
        partial = fma(weights[offset + column], input[column], partial);
    }
    const float total = simd_sum(partial);
    if (lane == 0) {
        output[row] = total;
    }
}
)metal";

std::runtime_error metal_error(std::string message, NSError* error = nil) {
    if (const char* detail = error.localizedDescription.UTF8String) {
        message += ": ";
        message += detail;
    }
    return std::runtime_error(message);
}

class MetalBackend final : public Backend {
public:
    explicit MetalBackend(id<MTLDevice> device) : device_(device) {
        queue_ = [device_ newCommandQueue];
        if (!queue_) {
            throw metal_error("could not create Metal command queue");
        }

        NSError* error = nil;
        NSString* source = [NSString stringWithUTF8String:matvec_source];
        id<MTLLibrary> library = [device_ newLibraryWithSource:source options:nil error:&error];
        if (!library) {
            throw metal_error("could not compile Metal matvec kernel", error);
        }
        id<MTLFunction> function = [library newFunctionWithName:@"ember_matvec"];
        if (!function) {
            throw metal_error("Metal matvec kernel is missing");
        }
        error = nil;
        pipeline_ = [device_ newComputePipelineStateWithFunction:function error:&error];
        if (!pipeline_) {
            throw metal_error("could not create Metal matvec pipeline", error);
        }
    }

    std::string_view name() const noexcept override { return "metal"; }

    void matvec(std::span<const float> weights, std::span<const float> input,
                std::span<float> output) const override {
        detail::validate_matvec_shape(weights.size(), input.size(), output.size());
        if (output.empty()) {
            return;
        }
        if (input.empty()) {
            std::ranges::fill(output, 0.0F);
            return;
        }

        const std::size_t max_elements = device_.maxBufferLength / sizeof(float);
        constexpr auto max_dimension = std::numeric_limits<std::uint32_t>::max();
        if (weights.size() > max_elements || input.size() > max_dimension ||
            output.size() > max_dimension) {
            throw std::length_error("matvec dimensions exceed Metal buffer or dispatch limits");
        }

        @autoreleasepool {
            id<MTLBuffer> matrix_buffer = [device_ newBufferWithBytes:weights.data()
                                                              length:weights.size_bytes()
                                                             options:MTLResourceStorageModeShared];
            id<MTLBuffer> input_buffer = [device_ newBufferWithBytes:input.data()
                                                             length:input.size_bytes()
                                                            options:MTLResourceStorageModeShared];
            id<MTLBuffer> output_buffer = [device_ newBufferWithLength:output.size_bytes()
                                                              options:MTLResourceStorageModeShared];
            if (!matrix_buffer || !input_buffer || !output_buffer) {
                throw metal_error("could not allocate Metal matvec buffers");
            }

            id<MTLCommandBuffer> command = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
            if (!encoder) {
                throw metal_error("could not create Metal compute command encoder");
            }
            const auto columns = static_cast<std::uint32_t>(input.size());
            [encoder setComputePipelineState:pipeline_];
            [encoder setBuffer:matrix_buffer offset:0 atIndex:0];
            [encoder setBuffer:input_buffer offset:0 atIndex:1];
            [encoder setBuffer:output_buffer offset:0 atIndex:2];
            [encoder setBytes:&columns length:sizeof(columns) atIndex:3];
            [encoder dispatchThreadgroups:MTLSizeMake(output.size(), 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(pipeline_.threadExecutionWidth, 1, 1)];
            [encoder endEncoding];
            [command commit];
            [command waitUntilCompleted];
            if (command.status != MTLCommandBufferStatusCompleted) {
                throw metal_error("Metal matvec command failed", command.error);
            }
            std::memcpy(output.data(), output_buffer.contents, output.size_bytes());
        }
    }

private:
    id<MTLDevice> device_;
    id<MTLCommandQueue> queue_;
    id<MTLComputePipelineState> pipeline_;
};

} // namespace

std::unique_ptr<Backend> make_metal_backend() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            return nullptr;
        }
        return std::make_unique<MetalBackend>(device);
    }
}

} // namespace ember
