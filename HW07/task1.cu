#include <cstdlib>
#include <iostream>
#include <random>
#include <string>

#include "matmul.cuh"

// Moves a managed array to the GPU, so timing does not include moving data
// Code snippet obtained from Claude
static void prefetch_to_gpu(const void *ptr, size_t bytes) {
    int device;
    cudaGetDevice(&device);
#if CUDART_VERSION >= 13000
    cudaMemLocation location = {};
    location.type = cudaMemLocationTypeDevice;
    location.id = device;
    cudaMemPrefetchAsync(ptr, bytes, location, 0);
#else
    cudaMemPrefetchAsync(ptr, bytes, device);
#endif
}

// Reused and modified snippets from previous submissions
template <typename T>
static void run(void (*matmul)(const T *, const T *, T *, unsigned int, unsigned int),
                unsigned int n, unsigned int block_dim, unsigned int seed) {
    size_t count = (size_t)n * n;
    size_t bytes = count * sizeof(T);

    T *A;
    T *B;
    T *C;
    cudaMallocManaged((void **)&A, bytes);
    cudaMallocManaged((void **)&B, bytes);
    cudaMallocManaged((void **)&C, bytes);

    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> dist(-10, 10);
    for (size_t i = 0; i < count; i++) {
        A[i] = (T)dist(gen);
        B[i] = (T)dist(gen);
        C[i] = 0;
    }

    prefetch_to_gpu(A, bytes);
    prefetch_to_gpu(B, bytes);
    prefetch_to_gpu(C, bytes);
    cudaDeviceSynchronize();

    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    matmul(A, B, C, n, block_dim);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    // A failed launch (for example block_dim > 32) would otherwise print wrong results silently
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "CUDA error: " << cudaGetErrorString(err) << "\n";
        std::exit(1);
    }

    std::cout << C[0] << "\n";
    std::cout << C[count - 1] << "\n";
    std::cout << ms << "\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
}

int main(int argc, char *argv[]) {
    unsigned int n = std::stoul(argv[1]);
    unsigned int block_dim = std::stoul(argv[2]);

    unsigned int seed = std::random_device{}();

    run<int>(matmul_1, n, block_dim, seed);
    run<float>(matmul_2, n, block_dim, seed);
    run<double>(matmul_3, n, block_dim, seed);

    return 0;
}
