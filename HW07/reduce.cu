#include "reduce.cuh"

// This file was generated using Claude, after I provided an explanation
// from the slides.

// Reduction #4, "first add during global load": each block sums 2 * blockDim.x elements of
// g_idata and writes its partial sum to g_odata[blockIdx.x]. Each thread adds two elements
// while loading them into shared memory, then the block sums its shared array with
// sequential addressing.
__global__ void reduce_kernel(float *g_idata, float *g_odata, unsigned int n) {
    extern __shared__ float sdata[];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * (blockDim.x * 2) + threadIdx.x;

    // First add during load; elements past the end of the array count as 0
    float sum = 0.0f;
    if (i < n) {
        sum = g_idata[i];
    }
    if (i + blockDim.x < n) {
        sum += g_idata[i + blockDim.x];
    }
    sdata[tid] = sum;
    __syncthreads();

    // Sequential addressing: fold the upper half of the active part onto the lower half.
    // Halving with rounding up works for any block size; for a power of 2 it is exactly the
    // lecture's "for (s = blockDim.x / 2; s > 0; s >>= 1)" loop.
    for (unsigned int len = blockDim.x; len > 1; len = (len + 1) / 2) {
        unsigned int half = (len + 1) / 2;
        if (tid < len / 2) {
            sdata[tid] += sdata[tid + half];
        }
        __syncthreads();
    }

    if (tid == 0) {
        g_odata[blockIdx.x] = sdata[0];
    }
}

__host__ void reduce(float **input, float **output, unsigned int N,
                     unsigned int threads_per_block) {
    float *in = *input;
    float *out = *output;
    unsigned int n = N;
    size_t shared_size = threads_per_block * sizeof(float);

    // Each pass turns n values into one partial sum per block, until one value is left.
    // The partial sums of one pass are the input of the next, so the two arrays swap roles.
    while (n > 1) {
        unsigned int num_blocks = (n + 2 * threads_per_block - 1) / (2 * threads_per_block);
        reduce_kernel<<<num_blocks, threads_per_block, shared_size>>>(in, out, n);
        float *temp = in;
        in = out;
        out = temp;
        n = num_blocks;
    }

    // The sum is now in[0]. If that is the output array, copy it (on the device) to the first
    // element of the input array, where reduce.cuh says it should be.
    if (in != *input) {
        cudaMemcpy(*input, in, sizeof(float), cudaMemcpyDeviceToDevice);
    }

    cudaDeviceSynchronize();
}
