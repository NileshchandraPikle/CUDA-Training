/*
   Program name: 1_OddEvenSort.cu
    Author name: Dr. Nileshchandra Pikle
           Email: nilesh.pikle@gmail.com
  Contact Number: 7276834418   
         Webpage: https://piklenileshchandra.wixsite.com/personal
    
        Purpose: To perform a sort on an array using odd even sort
    Description: There are two phases of this sorting method
	              Odd Phase: In this phase odd palced elements are compared with even placed elements and swapped if required
				             Note that only odd placed elements are updated so there are not race conditions hence NO explicit synchronization required.
				 Even Phase: In this phase Even palced elements are compared with odd placed elements and swapped if required
				             Note that only Even placed elements are updated so there are not race conditions hence NO explicit synchronization required.
                 Implicit synchronization will be between odd pahse and even phase Kernels as one of it is executing at any point in time
*/
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define N 20000  // Size of the array
#define BLOCK_SIZE 256

__global__ void oddEvenSortKernel(int *d_arr, int n, int phase) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int i = idx * 2 + phase;

    if (i + 1 < n && d_arr[i] > d_arr[i + 1]) {
        int temp = d_arr[i];
        d_arr[i] = d_arr[i + 1];
        d_arr[i + 1] = temp;
    }
}

void sequentialOddEvenSort(int *arr, int n) {
    int sorted = 0;
    while (!sorted) {
        sorted = 1;
        for (int i = 1; i < n - 1; i += 2) {
            if (arr[i] > arr[i + 1]) {
                int temp = arr[i];
                arr[i] = arr[i + 1];
                arr[i + 1] = temp;
                sorted = 0;
            }
        }
        for (int i = 0; i < n - 1; i += 2) {
            if (arr[i] > arr[i + 1]) {
                int temp = arr[i];
                arr[i] = arr[i + 1];
                arr[i + 1] = temp;
                sorted = 0;
            }
        }
    }
}

void checkResults(int *arr1, int *arr2, int n) {
    for (int i = 0; i < n; ++i) {
        if (arr1[i] != arr2[i]) {
            printf("Results do not match at index %d: %d != %d\n", i, arr1[i], arr2[i]);
            return;
        }
    }
    printf("Results match.\n");
}

int main() {
    int h_arr[N], h_arr_seq[N], h_arr_parallel[N];
    int *d_arr;
    size_t size = N * sizeof(int);

    // Initialize the host array with random values
    srand(time(NULL));
    for (int i = 0; i < N; ++i) {
        h_arr[i] = rand() % 100;
        h_arr_seq[i] = h_arr[i];
        h_arr_parallel[i] = h_arr[i];
    }

    // Allocate device memory
    cudaMalloc((void **)&d_arr, size);
    cudaMemcpy(d_arr, h_arr_parallel, size, cudaMemcpyHostToDevice);

    // Sequential Odd-Even Sort
    clock_t start_seq = clock();
    sequentialOddEvenSort(h_arr_seq, N);
    clock_t end_seq = clock();
    double seq_time = (double)(end_seq - start_seq) / CLOCKS_PER_SEC;

    // CUDA Odd-Even Sort
    cudaEvent_t start_parallel, stop_parallel;
    cudaEventCreate(&start_parallel);
    cudaEventCreate(&stop_parallel);

    cudaEventRecord(start_parallel, 0);
    for (int phase = 0; phase < N; ++phase) {
        oddEvenSortKernel<<<(N / 2 + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(d_arr, N, phase % 2);
        cudaDeviceSynchronize();
    }
    cudaEventRecord(stop_parallel, 0);
    cudaEventSynchronize(stop_parallel);

    float parallel_time;
    cudaEventElapsedTime(&parallel_time, start_parallel, stop_parallel);
    parallel_time /= 1000.0;  // Convert milliseconds to seconds

    // Copy result back to host
    cudaMemcpy(h_arr_parallel, d_arr, size, cudaMemcpyDeviceToHost);

    // Check if results match
    checkResults(h_arr_seq, h_arr_parallel, N);

    // Print timings
    printf("Sequential Time: %f seconds\n", seq_time);
    printf("Parallel Time: %f seconds\n", parallel_time);

    // Free device memory
    cudaFree(d_arr);
    cudaEventDestroy(start_parallel);
    cudaEventDestroy(stop_parallel);

    return 0;
}
