//g++ gemm.cpp -O2 -std=c++17 -mfma -m64 -lm -o gemm_nativ

#include <immintrin.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <algorithm>

namespace GEMM {
    class Kernel {
    public:
        static void gemm_naive(
            int M, int N, int K,
            const float* A,
            const float* B,
            float* C
        ) {
            for (int i = 0; i < M; i++) {
                for (int j = 0; j < N; j++) {
                    float sum = 0.0f;
                    for (int k = 0; k < K; k++) {
                        sum += A[i * K + k] * B[k * N + j];
                    }
                    C[i * N + j] = sum;
                }
            }
        }
    };
}

int main() {
    using namespace std::chrono;
    
    const int M = 2048;
    const int N = 2048;
    const int K = 2048;
    
    float* A = (float*)aligned_alloc(32, M * K * sizeof(float));
    float* B = (float*)aligned_alloc(32, K * N * sizeof(float));
    float* C1 = (float*)aligned_alloc(32, M * N * sizeof(float));
    float* C2 = (float*)aligned_alloc(32, M * N * sizeof(float));
    float* C3 = (float*)aligned_alloc(32, M * N * sizeof(float));
    
    for (int i = 0; i < M * K; i++) A[i] = (float)(rand() % 100) / 100.0f;
    for (int i = 0; i < K * N; i++) B[i] = (float)(rand() % 100) / 100.0f;
    
    printf("Matrix dimensions: M=%d, N=%d, K=%d\n\n", M, N, K);
    auto start = high_resolution_clock::now();
    GEMM::Kernel::gemm_naive(M, N, K, A, B, C1);
    auto end = high_resolution_clock::now();
    double time_naive = duration<double>(end - start).count();
    double gflops_naive = (2.0 * M * N * K) / (time_naive * 1e9);
    printf("Naive GEMM:      %.4f ms  (%.2f GFLOPS)\n", time_naive * 1000, gflops_naive);

    printf("A: %A, B: %A, C1: %A, C2: %A\n",*A,*B,*C1,*C2);
    return 0;
}
