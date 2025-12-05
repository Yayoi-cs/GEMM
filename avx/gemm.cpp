//g++ gemm.cpp -O2 -std=c++17 -mavx -mavx2 -mfma -m64 -lm -o gemm_avx

#include <immintrin.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <algorithm>

namespace GEMM {
    
    inline void microkernel_4x8(
        int K,
        const float* A,
        const float* B,
        float* C,      
        int lda,       
        int ldb,       
        int ldc        
    ) {
        __m256 c0 = _mm256_loadu_ps(&C[0 * ldc]);
        __m256 c1 = _mm256_loadu_ps(&C[1 * ldc]);
        __m256 c2 = _mm256_loadu_ps(&C[2 * ldc]);
        __m256 c3 = _mm256_loadu_ps(&C[3 * ldc]);
        
        for (int k = 0; k < K; k++) {
            __m256 b = _mm256_loadu_ps(&B[k * ldb]);
            __m256 a0 = _mm256_broadcast_ss(&A[0 * lda + k]);
            __m256 a1 = _mm256_broadcast_ss(&A[1 * lda + k]);
            __m256 a2 = _mm256_broadcast_ss(&A[2 * lda + k]);
            __m256 a3 = _mm256_broadcast_ss(&A[3 * lda + k]);
            
            c0 = _mm256_fmadd_ps(a0, b, c0);
            c1 = _mm256_fmadd_ps(a1, b, c1);
            c2 = _mm256_fmadd_ps(a2, b, c2);
            c3 = _mm256_fmadd_ps(a3, b, c3);
        }
        
        _mm256_storeu_ps(&C[0 * ldc], c0);
        _mm256_storeu_ps(&C[1 * ldc], c1);
        _mm256_storeu_ps(&C[2 * ldc], c2);
        _mm256_storeu_ps(&C[3 * ldc], c3);
    }
    
    inline void microkernel_edge(
        int mr, int nr, int kc,
        const float* A,
        const float* B,
        float* C,
        int lda, int ldb, int ldc,
        float alpha
    ) {
        for (int i = 0; i < mr; i++) {
            const float* a_row = &A[i * lda];
            float* c_row = &C[i * ldc];
            
            int j = 0;
            
            for (; j + 8 <= nr; j += 8) {
                __m256 sum = _mm256_setzero_ps();
                
                for (int k = 0; k < kc; k++) {
                    __m256 b_vec = _mm256_loadu_ps(&B[k * ldb + j]);
                    __m256 a_broadcast = _mm256_broadcast_ss(&a_row[k]);
                    sum = _mm256_fmadd_ps(a_broadcast, b_vec, sum);
                }
                
                if (alpha != 1.0f) {
                    sum = _mm256_mul_ps(sum, _mm256_set1_ps(alpha));
                }
                __m256 c_vec = _mm256_loadu_ps(&c_row[j]);
                c_vec = _mm256_add_ps(c_vec, sum);
                _mm256_storeu_ps(&c_row[j], c_vec);
            }
            
            for (; j + 4 <= nr; j += 4) {
                __m128 sum = _mm_setzero_ps();
                
                for (int k = 0; k < kc; k++) {
                    __m128 b_vec = _mm_loadu_ps(&B[k * ldb + j]);
                    __m128 a_broadcast = _mm_set1_ps(a_row[k]);
                    sum = _mm_fmadd_ps(a_broadcast, b_vec, sum);
                }
                
                if (alpha != 1.0f) {
                    sum = _mm_mul_ps(sum, _mm_set1_ps(alpha));
                }
                __m128 c_vec = _mm_loadu_ps(&c_row[j]);
                c_vec = _mm_add_ps(c_vec, sum);
                _mm_storeu_ps(&c_row[j], c_vec);
            }
            
            for (; j < nr; j++) {
                float sum = 0.0f;
                for (int k = 0; k < kc; k++) {
                    sum += a_row[k] * B[k * ldb + j];
                }
                c_row[j] += alpha * sum;
            }
        }
    }
    
    class Kernel {
    public:
        static void gemm_blocked(
            int M, int N, int K,
            const float* A,
            const float* B,
            float* C,      
            float alpha = 1.0f,
            float beta = 0.0f
        ) {
            constexpr int MC = 256; 
            constexpr int NC = 4096;
            constexpr int KC = 256; 
            
            constexpr int MR = 4;
            constexpr int NR = 8;
            
            if (beta == 0.0f) {
                memset(C, 0, M * N * sizeof(float));
            } else if (beta != 1.0f) {
                for (int i = 0; i < M * N; i++) {
                    C[i] *= beta;
                }
            }
            
            for (int jc = 0; jc < N; jc += NC) {
                int nc = std::min(NC, N - jc);
                
                for (int pc = 0; pc < K; pc += KC) {
                    int kc = std::min(KC, K - pc);
                    
                    for (int ic = 0; ic < M; ic += MC) {
                        int mc = std::min(MC, M - ic);
                        
                        for (int jr = 0; jr < nc; jr += NR) {
                            int nr = std::min(NR, nc - jr);
                            
                            for (int ir = 0; ir < mc; ir += MR) {
                                int mr = std::min(MR, mc - ir);
                                
                                if (mr == MR && nr == NR) {
                                    microkernel_4x8(
                                        kc,
                                        &A[(ic + ir) * K + pc],
                                        &B[(pc) * N + (jc + jr)],
                                        &C[(ic + ir) * N + (jc + jr)],
                                        K, N, N
                                    );
                                } else {
                                    microkernel_edge(
                                        mr, nr, kc,
                                        &A[(ic + ir) * K + pc],
                                        &B[(pc) * N + (jc + jr)],
                                        &C[(ic + ir) * N + (jc + jr)],
                                        K, N, N,
                                        alpha
                                    );
                                }
                            }
                        }
                    }
                }
            }
            
            if (alpha != 1.0f) {
                __m256 alpha_vec = _mm256_set1_ps(alpha);
                int i = 0;
                for (; i <= M * N - 8; i += 8) {
                    __m256 c = _mm256_loadu_ps(&C[i]);
                    c = _mm256_mul_ps(c, alpha_vec);
                    _mm256_storeu_ps(&C[i], c);
                }
                for (; i < M * N; i++) {
                    C[i] *= alpha;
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
    
    for (int i = 0; i < M * K; i++) A[i] = (float)(rand() % 100) / 100.0f;
    for (int i = 0; i < K * N; i++) B[i] = (float)(rand() % 100) / 100.0f;
    
    printf("Matrix dimensions: M=%d, N=%d, K=%d\n\n", M, N, K);
    
    auto start = high_resolution_clock::now();
    GEMM::Kernel::gemm_blocked(M, N, K, A, B, C1);
    auto end = high_resolution_clock::now();
    double time_blocked = duration<double>(end - start).count();
    double gflops_blocked = (2.0 * M * N * K) / (time_blocked * 1e9);
    printf("Blocked GEMM:    %.4f ms  (%.2f GFLOPS)\n", 
           time_blocked * 1000, gflops_blocked);
    
    printf("A: %A, B: %A, C1: %A, C2: %A\n",*A,*B,*C1,*C2);
    free(A); free(B); free(C1); free(C2);
    return 0;
}