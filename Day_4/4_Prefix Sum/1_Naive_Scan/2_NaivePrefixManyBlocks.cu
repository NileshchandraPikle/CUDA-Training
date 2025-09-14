/*
   Program name: 2_NaivePrefixManyBlocks.cu
    Author name: Dr. Nileshchandra Pikle
           Email: nilesh.pikle@gmail.com
  Contact Number: 7276834418   
         Webpage: https://piklenileshchandra.wixsite.com/personal  

    Purpose: To perform Prefix sum using many blocks

    Description: Prefix sum is computed for the arbitrary array size but power of 2.
                 This program works for any numner of thread blocks (Max block size = 1024)
                 This is a Naive approach which is not work efficient
                 The algorithm performs O(n log2 n) addition operations 
                 Due to smaller size of input you will not observe the performance improvement
                 MAKE SURE TO INITIALIZE VALUE OF N IS PERFECTLY DIVISIBLE BY NUMBER OF THREADS PER BLOCK
*/

#include <stdio.h>
#include <time.h>
#include <math.h>
#define N 167772160

void initialize(int *input, int val) {
    for(int i = 0; i < N; i++) {
        input[i] = val;
    }
}

void serialScan(int *in, int *out) {
    out[0] = in[0];
    for(int i = 1; i < N; i++) {
        out[i] = out[i-1] + in[i];
    }
}

int checkResult(int *array) {
    for(int i = 0; i < N; i++) {
        if(array[i] != (i+1)) {
            return 0;
        }
    }
    return 1;
}

__global__ void naiveScanManyBlocks(int *input, int *output, int *partial) {
    extern __shared__ int temp[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int pout = 0, pin = 1;
    int M = blockDim.x;

    if (gid < N) {
        temp[pout * M + tid] = input[gid];
    } else {
        temp[pout * M + tid] = 0;
    }
    __syncthreads();

    for(int offset = 1; offset < M; offset *= 2) {
        pout = 1 - pout;
        pin  = 1 - pout;

        if (tid >= offset) {
            temp[pout * M + tid] = temp[pin * M + tid] + temp[pin * M + tid - offset];
        } else {
            temp[pout * M + tid] = temp[pin * M + tid];
        }
        __syncthreads();
    }

    if (gid < N) {
        output[gid] = temp[pout * M + tid];
    }

    if (tid == M - 1) {
        partial[blockIdx.x] = output[gid];
    }
}

void partialScan(int *partial, int size) {
    for(int i = 1; i < size; i++) {
        partial[i] += partial[i-1];
    }
}

__global__ void additionPhase(int *output, int *partial) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIdx.x > 0 && gid < N) {
        output[gid] += partial[blockIdx.x - 1];
    }
}

int main() {
    int *inputArray = (int *)malloc(N * sizeof(int));
    int *outputArray = (int *)malloc(N * sizeof(int));

    initialize(inputArray, 1);

    clock_t begin = clock();
    serialScan(inputArray, outputArray);
    clock_t end = clock();
    double CPUtime_taken = (double)(end - begin) / CLOCKS_PER_SEC;

    int flag = checkResult(outputArray);
    if(flag == 0) {
        printf("\n Sequential results are not matching!");
    } else {
        printf("\n Sequential execution Successful!");
    }

    initialize(outputArray, 0);
    int *d_input, *d_output, *d_partial;
    cudaMalloc((void **)&d_input, N * sizeof(int));
    cudaMalloc((void **)&d_output, N * sizeof(int));

    cudaMemcpy(d_input, inputArray, N * sizeof(int), cudaMemcpyHostToDevice);

    int numThreads = 256;
    int numBlocks = (N + numThreads - 1) / numThreads;

    cudaMalloc((void **)&d_partial, numBlocks * sizeof(int));
    int *partial = (int *)malloc(numBlocks * sizeof(int));

    float GPUelapsed = 0.0;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start, 0);

    naiveScanManyBlocks<<<numBlocks, numThreads, numThreads * 2 * sizeof(int)>>>(d_input, d_output, d_partial);
    cudaMemcpy(partial, d_partial, numBlocks * sizeof(int), cudaMemcpyDeviceToHost);
    partialScan(partial, numBlocks);
    cudaMemcpy(d_partial, partial, numBlocks * sizeof(int), cudaMemcpyHostToDevice);
    additionPhase<<<numBlocks, numThreads>>>(d_output, d_partial);

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&GPUelapsed, start, stop);

    cudaMemcpy(outputArray, d_output, N * sizeof(int), cudaMemcpyDeviceToHost);

    int flag1 = checkResult(outputArray);
    if(flag1 == 0) {
        printf("\n Parallel results are not matching!");
    } else {
        printf("\n Parallel execution Successful!");
    }

    printf("\n *****************************************************************************\n");
    printf("\n Parallel Prefix Sum using Many block");
    printf("\n Array size = %d   # threads = %d  #blocks = %d", N, numThreads, numBlocks);
    printf("\n Elapsed Time on CPU is %f ms", CPUtime_taken * 1000);
    printf("\n Elapsed Time on GPU is %0.10f ms", GPUelapsed);
    printf("\n Speedup = (CPU time)/(GPU time) = %f", (CPUtime_taken * 1000) / GPUelapsed);
    printf("\n *****************************************************************************\n");

    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_partial);
    free(inputArray);
    free(outputArray);
    free(partial);
    return 0;
}

