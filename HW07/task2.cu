#include <cstdlib>
#include <iostream>
#include <random>
#include <string>

#include "reduce.cuh"

int main(int argc, char *argv[]) {
    unsigned int N = std::stoul(argv[1]);
    unsigned int threads_per_block = std::stoul(argv[2]);

    // Random numbers in [-1.0, 1.0] (uniform_real_distribution gives values in [-1.0, 1.0))
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    float *h_input = new float[N];
    for (unsigned int i = 0; i < N; i++) {
        h_input[i] = dist(gen);
    }

    // Input array on the device, and an output array with one entry per block of the
    // first reduce_kernel call (each block handles 2 * threads_per_block elements)
    unsigned int num_blocks = (N + 2 * threads_per_block - 1) / (2 * threads_per_block);
    float *d_input;
    float *d_output;
    cudaMalloc((void **)&d_input, N * sizeof(float));
    cudaMalloc((void **)&d_output, num_blocks * sizeof(float));
    cudaMemcpy(d_input, h_input, N * sizeof(float), cudaMemcpyHostToDevice);

    // Time the reduce call, using CUDA events
    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    reduce(&d_input, &d_output, N, threads_per_block);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    // A failed launch (for example threads_per_block > 1024) would otherwise print a wrong
    // sum silently
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "CUDA error: " << cudaGetErrorString(err) << "\n";
        std::exit(1);
    }

    // The sum is the first element of the input array
    float sum;
    cudaMemcpy(&sum, d_input, sizeof(float), cudaMemcpyDeviceToHost);

    // The sum, then the time in milliseconds
    std::cout << sum << "\n";
    std::cout << ms << "\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_input);
    cudaFree(d_output);
    delete[] h_input;

    return 0;
}
