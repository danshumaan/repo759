#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>
#include <string>

#include "matmul.cuh"

int main(int argc, char *argv[]) {
    size_t n = std::stoul(argv[1]);
    unsigned int threads_per_block = std::stoul(argv[2]);

    // Random numbers in [-1.0, 1.0].
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-1.0f, std::nextafter(1.0f, 2.0f));

    // n x n matrices
    float *A = new float[n * n];
    float *B = new float[n * n];
    float *C = new float[n * n];
    for (size_t i = 0; i < n * n; i++) {
        A[i] = dist(gen);
        B[i] = dist(gen);
    }

    float *dA;
    float *dB;
    float *dC;
    cudaMalloc((void **)&dA, n * n * sizeof(float));
    cudaMalloc((void **)&dB, n * n * sizeof(float));
    cudaMalloc((void **)&dC, n * n * sizeof(float));
    cudaMemcpy(dA, A, n * n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B, n * n * sizeof(float), cudaMemcpyHostToDevice);

    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    matmul(dA, dB, dC, n, threads_per_block);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(C, dC, n * n * sizeof(float), cudaMemcpyDeviceToHost);

    std::cout << C[n * n - 1] << "\n";
    std::cout << ms << "\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    delete[] A;
    delete[] B;
    delete[] C;

    return 0;
}
