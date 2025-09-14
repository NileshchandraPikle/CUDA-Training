/*
   Program name: 2_cudaMemcheck.cu
    Author name: Dr. Nileshchandra Pikle
           Email: nilesh.pikle@gmail.com
  Contact Number: 7276834418   
         Webpage: https://piklenileshchandra.wixsite.com/personal  

    Purpose: To perform memory check like invalid memory access/ leaks cuda-memcheck can be used

    Description: This is a simple vector addition program computes addition of vectors A and B and stored in vector C
                 Intentionally out of bound access created to catch this memory leak issue using cuda-memcheck tool
				 Following kernel there are 5 threads (5,6,7,8,9) try to write invalid memory location can be seen in output of cuda-memcheck  
				 
	Steps to use cuda-memcheck
	1. Compile and create executable: nvcc -o memcheck 2_cudaMemcheck.cu
	2. Pass executable to memcheck: cuda-memcheck ./memcheck
*/

#include <cuda_runtime.h>
#include <stdio.h>

#define N 10

__global__ void vectorAdd(const int *A, const int *B, int *C) {
    int i = threadIdx.x;
    if (i < N) {
        C[i*2] = A[i] + B[i]; // Intentionally placed i*2 to create out of bound access 
    }
}

int main() {
    int h_A[N], h_B[N], h_C[N];
    int *d_A, *d_B, *d_C;
    int size = N * sizeof(int);

    // Initialize host arrays
    for (int i = 0; i < N; i++) {
        h_A[i] = i;
        h_B[i] = i * i;
    }

    // Allocate device memory incorrectly on purpose
    cudaMalloc((void **)&d_A, size);
    cudaMalloc((void **)&d_B, size);
    cudaMalloc((void **)&d_C, size); // Correct allocation

    // Copy data from host to device
    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

    // Launch kernel
    vectorAdd<<<1, N>>>(d_A, d_B, d_C);

    // Copy result from device to host
    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);

    // Check result
    for (int i = 0; i < N; i++) {
        printf("C[%d] = %d\n", i, h_C[i]);
    }

    // Free device memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}
