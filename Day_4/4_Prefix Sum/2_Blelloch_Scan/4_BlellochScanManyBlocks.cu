/*
   Program name: 4_BlellochScanManyBlock.cu
    Author name: Dr. Nileshchandra Pikle
           Email: nilesh.pikle@gmail.com
  Contact Number: 7276834418
         Webpage: https://piklenileshchandra.wixsite.com/personal

    Purpose: To perform Prefix sum using many block - Blelloch Algorithm

    Description: Prefix sum is computed for the arbitrary array size.
                 This program works for any number of thread blocks.
                 This is a work efficient approach
                 The algorithm performs O(k * n) addition operations
*/
#include <stdio.h>
#include <time.h>
#include <stdlib.h>

#define N 167772160  // Size of the array (must be a power of 2)

// Initialize the array with the given value
void initialize(int *input, int val) {
    for (int i = 0; i < N; i++) {
        input[i] = val;
    }
}

// Perform sequential scan on the CPU
void serialScan(int *in, int *out) {
    out[0] = 0;
    for (int i = 1; i < N; i++) {
        out[i] = out[i - 1] + in[i - 1];
    }
}

// Print the result array
void printResult(int *array) {
    for (int i = 0; i < N; i++) {
        printf("\n a[%d] = %d", i, array[i]);
    }
}

// Check if the result of the scan is correct
int checkResult(int *array) {
    for (int i = 0; i < N; i++) {
        if (array[i] != i) {
            return 0;
        }
    }
    return 1;
}

// Kernel to perform the Blelloch scan
__global__ void blelloch_scan(int *g_idata, int *g_odata, int *d_partial) {
    extern __shared__ int temp[];  // Allocated on invocation
    int thid = threadIdx.x;
    int gid = 2 * (threadIdx.x + blockIdx.x * blockDim.x); // Each thread processes two elements
    int offset = 1;
    int M = blockDim.x * 2; // Number of elements per block

    if (gid < N) {
        temp[2 * thid] = g_idata[gid];  // Load input into shared memory
        temp[2 * thid + 1] = g_idata[gid + 1];
    } else {
        temp[2 * thid] = 0;  // If out of bounds, set to 0
        temp[2 * thid + 1] = 0;
    }

    // Build sum in place up the tree
    for (int d = M >> 1; d > 0; d >>= 1) {
        __syncthreads();
        if (thid < d) {
            int ai = offset * (2 * thid + 1) - 1;
            int bi = offset * (2 * thid + 2) - 1;
            temp[bi] += temp[ai];
        }
        offset *= 2;
    }

    // Clear the last element
    if (thid == 0) {
        d_partial[blockIdx.x] = temp[M - 1];
        temp[M - 1] = 0;
    }

    // Traverse down tree & build scan
    for (int d = 1; d < M; d *= 2) {
        offset >>= 1;
        __syncthreads();
        if (thid < d) {
            int ai = offset * (2 * thid + 1) - 1;
            int bi = offset * (2 * thid + 2) - 1;
            int t = temp[ai];
            temp[ai] = temp[bi];
            temp[bi] += t;
        }
    }
    __syncthreads();

    // Write results to device memory
    if (gid < N) {
        g_odata[gid] = temp[2 * thid];
        g_odata[gid + 1] = temp[2 * thid + 1];
    }
}

void partialScan(int *partial, int size) {
    for (int i = 1; i < size; i++) {
        partial[i] += partial[i - 1];
    }
}

__global__ void additionPhase(int *output, int *partial) {
    int gid = 2 * (threadIdx.x + blockIdx.x * blockDim.x); // Each thread processes two elements
    if (blockIdx.x > 0 && gid < N) {
        output[gid] += partial[blockIdx.x - 1];
        if (gid + 1 < N) {
            output[gid + 1] += partial[blockIdx.x - 1];
        }
    }
}

int main() {
    int *inputArray = (int *)malloc(N * sizeof(int));
    int *outputArray = (int *)malloc(N * sizeof(int));
    int *seqOutputArray = (int *)malloc(N * sizeof(int));

    if (!inputArray || !outputArray || !seqOutputArray) {
        printf("\n Error while allocating memory to input or output arrays!");
        return -1;
    }

    initialize(inputArray, 1);

    // Perform sequential scan
    clock_t begin = clock();
    serialScan(inputArray, seqOutputArray);
    clock_t end = clock();
    double CPUtime_taken = double(end - begin) / CLOCKS_PER_SEC;

    int flag = checkResult(seqOutputArray);
    if (flag == 0) {
        printf("\n Sequential results are not matching!");
    } else {
        printf("\n Sequential execution Successful!");
    }

    initialize(outputArray, 0);
     int numThreads = 256;
    int numBlocks = (N + 2 * numThreads - 1) / (2 * numThreads);
    // Perform parallel scan
    int *d_input, *d_output, *d_partial;
    cudaMalloc((void **)&d_input, N * sizeof(int));
    cudaMalloc((void **)&d_output, N * sizeof(int));
    cudaMalloc((void **)&d_partial, (N / (2 * numThreads)) * sizeof(int));

    cudaMemcpy(d_input, inputArray, N * sizeof(int), cudaMemcpyHostToDevice);

    int *partial = (int *)malloc(numBlocks * sizeof(int));

    float GPUelapsed = 0.0;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start, 0);

    blelloch_scan<<<numBlocks, numThreads, numThreads * 2 * sizeof(int)>>>(d_input, d_output, d_partial);
    cudaMemcpy(partial, d_partial, numBlocks * sizeof(int), cudaMemcpyDeviceToHost);
    partialScan(partial, numBlocks);
    cudaMemcpy(d_partial, partial, numBlocks * sizeof(int), cudaMemcpyHostToDevice);
    additionPhase<<<numBlocks, numThreads>>>(d_output, d_partial);

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&GPUelapsed, start, stop);

    cudaMemcpy(outputArray, d_output, N * sizeof(int), cudaMemcpyDeviceToHost);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    flag = checkResult(outputArray);
    if (flag == 0) {
        printf("\n Parallel results are not matching!");
    } else {
        printf("\n Parallel execution Successful!");
    }

    printf("\n*****************************************************************************\n");
    printf("\nParallel Prefix Sum using Blelloch Scan with multiple blocks");
    printf("\nArray size = %d   # threads = %d  # blocks = %d", N, numThreads, numBlocks);
    printf("\nElapsed Time on CPU is %f ms", CPUtime_taken * 1000);
    printf("\nElapsed Time on GPU is %0.10f ms", GPUelapsed);
    printf("\nSpeedup = (CPU time)/(GPU time) = %f", (CPUtime_taken * 1000) / GPUelapsed);
    printf("\n*****************************************************************************\n");

    free(inputArray);
    free(outputArray);
    free(seqOutputArray);
    free(partial);
    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_partial);

    return 0;
}
