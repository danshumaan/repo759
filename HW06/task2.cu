#include <cmath>
#include <iostream>
#include <random>
#include <string>

#include "stencil.cuh"

int main(int argc, char *argv[]) {
    unsigned int n = std::stoul(argv[1]);
    unsigned int R = std::stoul(argv[2]);
    unsigned int threads_per_block = std::stoul(argv[3]);
    unsigned int mask_length = 2 * R + 1;

    // Random numbers in [-1.0, 1.0].
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-1.0f, std::nextafter(1.0f, 2.0f));

    float *image = new float[n];
    float *output = new float[n];
    float *mask = new float[mask_length];
    for (unsigned int i = 0; i < n; i++) {
        image[i] = dist(gen);
    }
    for (unsigned int i = 0; i < mask_length; i++) {
        mask[i] = dist(gen);
    }

    float *dImage;
    float *dMask;
    float *dOutput;
    cudaMalloc((void **)&dImage, n * sizeof(float));
    cudaMalloc((void **)&dMask, mask_length * sizeof(float));
    cudaMalloc((void **)&dOutput, n * sizeof(float));
    cudaMemcpy(dImage, image, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dMask, mask, mask_length * sizeof(float), cudaMemcpyHostToDevice);

    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    stencil(dImage, dMask, dOutput, n, R, threads_per_block);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    cudaMemcpy(output, dOutput, n * sizeof(float), cudaMemcpyDeviceToHost);

    std::cout << output[n - 1] << "\n";
    std::cout << ms << "\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(dImage);
    cudaFree(dMask);
    cudaFree(dOutput);
    delete[] image;
    delete[] output;
    delete[] mask;

    return 0;
}
