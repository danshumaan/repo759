#include "stencil.cuh"

// This entire file was generated using Claude. I provided the pseudocode for generation,
// and Claude generated the code.

// Each thread computes one output element:
//     output[i] = sum over j = -R, ..., R of image[i + j] * mask[j + R],
// where image[i] = 1 when i < 0 or i > n - 1.
//
// The dynamically allocated shared memory holds, one after another:
//     s_mask:   the whole mask (2R + 1 values)
//     s_image:  the image elements this block needs: its own blockDim.x elements,
//               plus R more on each side (blockDim.x + 2R values)
//     s_output: this block's output elements, before they are written back (blockDim.x values)
__global__ void stencil_kernel(const float *image, const float *mask, float *output, unsigned int n,
                               unsigned int R) {
    extern __shared__ float shared[];
    float *s_mask = shared;
    float *s_image = s_mask + (2 * R + 1);
    float *s_output = s_image + (blockDim.x + 2 * R);

    unsigned int t = threadIdx.x;
    long long first = (long long)blockIdx.x * blockDim.x; // first element this block computes
    long long i = first + t;                              // the element this thread computes

    // The mask: blockDim.x >= 2R + 1, so one value per thread covers it
    if (t < 2 * R + 1) {
        s_mask[t] = mask[t];
    }

    // This thread's own image element goes to position R + t (1 outside the image)
    s_image[R + t] = (i < n) ? image[i] : 1.0f;

    // The first R threads also load the R elements before and the R elements after the block
    if (t < R) {
        long long left = first - R + t;
        long long right = first + blockDim.x + t;
        s_image[t] = (left >= 0 && left < n) ? image[left] : 1.0f;
        s_image[R + blockDim.x + t] = (right < n) ? image[right] : 1.0f;
    }

    // Wait until the whole mask and image slice are in shared memory
    __syncthreads();

    // Image element i + j sits at s_image[t + j + R], so with jj = j + R:
    float sum = 0.0f;
    for (unsigned int jj = 0; jj <= 2 * R; jj++) {
        sum += s_image[t + jj] * s_mask[jj];
    }
    s_output[t] = sum;

    // Write this thread's result back to global memory
    if (i < n) {
        output[i] = s_output[t];
    }
}

__host__ void stencil(const float *image,
                      const float *mask,
                      float *output,
                      unsigned int n,
                      unsigned int R,
                      unsigned int threads_per_block) {
    // Enough blocks to give every output element its own thread
    unsigned int num_blocks = (n + threads_per_block - 1) / threads_per_block;

    // Shared memory per block: mask + image slice (with R extra on each side) + block's outputs
    size_t shared_bytes =
        ((2 * R + 1) + (threads_per_block + 2 * R) + threads_per_block) * sizeof(float);

    stencil_kernel<<<num_blocks, threads_per_block, shared_bytes>>>(image, mask, output, n, R);
}
