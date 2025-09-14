#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <cuda.h>

#define N 200000  // Size of the array
#define THREADS_PER_BLOCK 512

// CUDA error checking macro
#define cudaCheckError() { \
    cudaError_t e=cudaGetLastError(); \
    if(e!=cudaSuccess) { \
        printf("Cuda failure %s:%d: '%s'\n",__FILE__,__LINE__,cudaGetErrorString(e)); \
        exit(EXIT_FAILURE); \
    } \
}

// Get the maximum value in an array
int getMax(int *arr, int n) {
    int mx = arr[0];
    for (int i = 1; i < n; i++)
        if (arr[i] > mx)
            mx = arr[i];
    return mx;
}

// Perform counting sort
void countSort(int *arr, int n, int exp) {
    int *output = (int *)malloc(n * sizeof(int)); // output array
    int i, count[10] = {0};

    // Store count of occurrences in count[]
    for (i = 0; i < n; i++)
        count[(arr[i] / exp) % 10]++;

    // Change count[i] so that count[i] now contains actual
    // position of this digit in output[]
    for (i = 1; i < 10; i++)
        count[i] += count[i - 1];

    // Build the output array
    for (i = n - 1; i >= 0; i--) {
        output[count[(arr[i] / exp) % 10] - 1] = arr[i];
        count[(arr[i] / exp) % 10]--;
    }

    // Copy the output array to arr[], so that arr[] now
    // contains sorted numbers according to the current digit
    for (i = 0; i < n; i++)
        arr[i] = output[i];

    free(output);
}

// The main function to that sorts arr[] of size n using
// Radix Sort
void radixsort(int *arr, int n) {
    // Find the maximum number to know the number of digits
    int m = getMax(arr, n);

    // Do counting sort for every digit. Note that instead
    // of passing digit number, exp is passed. exp is 10^i
    // where i is the current digit number
    for (int exp = 1; m / exp > 0; exp *= 10)
        countSort(arr, n, exp);
}

// CUDA kernels and functions
__global__ void countSortKernel(int *d_arr, int *d_output, int n, int exp) {
    __shared__ int count[10];
    if (threadIdx.x < 10) count[threadIdx.x] = 0;
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        atomicAdd(&count[(d_arr[idx] / exp) % 10], 1);
    }
    __syncthreads();

    if (threadIdx.x < 10) {
        for (int i = 1; i < 10; i++)
            count[i] += count[i - 1];
    }
    __syncthreads();

    if (idx < n) {
        int pos = --count[(d_arr[idx] / exp) % 10];
        d_output[pos] = d_arr[idx];
    }
}

void radixSortCUDA(int *arr, int n) {
    int *d_arr, *d_output;
    size_t size = n * sizeof(int);

    cudaMalloc((void **)&d_arr, size);
    cudaMalloc((void **)&d_output, size);
    cudaMemcpy(d_arr, arr, size, cudaMemcpyHostToDevice);

    int max = getMax(arr, n);

    for (int exp = 1; max / exp > 0; exp *= 10) {
        countSortKernel<<<(n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK>>>(d_arr, d_output, n, exp);
        cudaCheckError();
        cudaMemcpy(d_arr, d_output, size, cudaMemcpyDeviceToDevice);
        cudaCheckError();
    }

    cudaMemcpy(arr, d_arr, size, cudaMemcpyDeviceToHost);
    cudaFree(d_arr);
    cudaFree(d_output);
}

int main() {
    int *arr_seq = (int *)malloc(N * sizeof(int));
    int *arr_cuda = (int *)malloc(N * sizeof(int));

    srand(time(NULL));
    for (int i = 0; i < N; ++i) {
        arr_seq[i] = rand() % 1000;
        arr_cuda[i] = arr_seq[i];
    }

    // Timing for sequential Radix Sort
    clock_t start_seq = clock();
    radixsort(arr_seq, N);
    clock_t end_seq = clock();
    printf("Sequential Radix Sort Execution Time: %f seconds\n", (double)(end_seq - start_seq) / CLOCKS_PER_SEC);

    // Timing for CUDA Radix Sort
    cudaEvent_t start_cuda, stop_cuda;
    cudaEventCreate(&start_cuda);
    cudaEventCreate(&stop_cuda);
    
    cudaEventRecord(start_cuda);
    radixSortCUDA(arr_cuda, N);
    cudaEventRecord(stop_cuda);
    
    cudaEventSynchronize(stop_cuda);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start_cuda, stop_cuda);
    
    printf("CUDA Radix Sort Execution Time: %f seconds\n", milliseconds / 1000);

    free(arr_seq);
    free(arr_cuda);

    return 0;
}
