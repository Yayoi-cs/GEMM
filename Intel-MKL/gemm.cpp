//g++ gemm.cpp -O3 -std=c++17 -m64 -lmkl_intel_lp64 -lmkl_sequential -lmkl_core -lpthread -lm -ldl -o gemm_mkl

#include <mkl.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>

int main() {
    using namespace std::chrono;
    const int M = 2048;
    const int N = 2048;
    const int K = 2048;
    
    float* A = (float*)mkl_malloc(M * K * sizeof(float), 64);
    float* B = (float*)mkl_malloc(K * N * sizeof(float), 64);
    float* C = (float*)mkl_malloc(M * N * sizeof(float), 64);
    
    for (int i = 0; i < M * K; i++) A[i] = (float)(rand() % 100) / 100.0f;
    for (int i = 0; i < K * N; i++) B[i] = (float)(rand() % 100) / 100.0f;
    for (int i = 0; i < M * N; i++) C[i] = 0.0f;
    
    printf("Matrix dimensions: M=%d, N=%d, K=%d\n", M, N, K);
    printf("Using Intel MKL version: %d.%d.%d\n\n", 
           __INTEL_MKL__, __INTEL_MKL_MINOR__, __INTEL_MKL_UPDATE__);
    
    auto start = high_resolution_clock::now();
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    M, N, K, 1.0f, A, K, B, N, 0.0f, C, N);
    auto end = high_resolution_clock::now();
    
    double time_mkl = duration<double>(end - start).count() / 5.0;
    double gflops_mkl = (2.0 * M * N * K) / (time_mkl * 1e9);
    
    printf("MKL GEMM:        %.4f ms  (%.2f GFLOPS)\n", 
           time_mkl * 1000, gflops_mkl);
    printf("C result: %A\n", C[0]);
    
    mkl_free(A);
    mkl_free(B);
    mkl_free(C);
    
    return 0;
}
