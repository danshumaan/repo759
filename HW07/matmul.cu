#include "matmul.cuh"

// Minor editing and proof-reading by Claude.
// Tiled matrix multiplication C = A B for n x n row-major matrices.
template <typename T>
__global__ void matmul_kernel(const T *A, const T *B, T *C, unsigned int n) {
    extern __shared__ __align__(8) unsigned char shared_bytes[];
    T *tile_A = reinterpret_cast<T *>(shared_bytes);
    T *tile_B = tile_A + blockDim.x * blockDim.y;

    unsigned int bd = blockDim.x; // block_dim
    unsigned int tx = threadIdx.x;
    unsigned int ty = threadIdx.y;
    unsigned int row = blockIdx.y * bd + ty;
    unsigned int col = blockIdx.x * bd + tx;

    T sum = 0;
    unsigned int num_tiles = (n + bd - 1) / bd;
    for (unsigned int t = 0; t < num_tiles; t++) {
        unsigned int a_col = t * bd + tx;
        unsigned int b_row = t * bd + ty;
        tile_A[ty * bd + tx] = (row < n && a_col < n) ? A[(size_t)row * n + a_col] : T(0);
        tile_B[ty * bd + tx] = (b_row < n && col < n) ? B[(size_t)b_row * n + col] : T(0);

        // All tiles must be complete first
        __syncthreads();

        for (unsigned int k = 0; k < bd; k++) {
            sum += tile_A[ty * bd + k] * tile_B[k * bd + tx];
        }

        __syncthreads();
    }

    if (row < n && col < n) {
        C[(size_t)row * n + col] = sum;
    }
}

template <typename T>
static void matmul_template(const T *A, const T *B, T *C, unsigned int n, unsigned int block_dim) {
    dim3 block(block_dim, block_dim);
    unsigned int tiles_per_side = (n + block_dim - 1) / block_dim;
    dim3 grid(tiles_per_side, tiles_per_side);
    size_t shared_size = 2 * block_dim * block_dim * sizeof(T); // one tile of A, one of B

    matmul_kernel<T><<<grid, block, shared_size>>>(A, B, C, n);
    cudaDeviceSynchronize();
}

__host__ void matmul_1(const int *A, const int *B, int *C, unsigned int n, unsigned int block_dim) {
    matmul_template<int>(A, B, C, n, block_dim);
}

__host__ void matmul_2(const float *A, const float *B, float *C, unsigned int n,
                       unsigned int block_dim) {
    matmul_template<float>(A, B, C, n, block_dim);
}

__host__ void matmul_3(const double *A, const double *B, double *C, unsigned int n,
                       unsigned int block_dim) {
    matmul_template<double>(A, B, C, n, block_dim);
}
