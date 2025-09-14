/*
   Program name: NaivePrefixSingleBlock.cu
    Author name: Dr. Nileshchandra Pikle
           Email: nilesh.pikle@gmail.com
  Contact Number: 7276834418   
         Webpage: https://piklenileshchandra.wixsite.com/personal  

    Purpose: To perform Prefix sum using single block

    Description: Prefix sum is computed for the array size 1024.
                 This program works for only one thread block (Max block size = 1024)
                 This is a Naive approach which is not work efficient
                 The algorithm performs O(n log2 n) addition operations 
                 Due to smaller size of input you will not observe the performance improvement
                 MAKE SURE TO INITIALIZE VALUE OF N IS PERFECTLY DIVISIBLE BY NUMBER OF THREADS PER BLOCK
*/
#include<stdio.h>
#include<time.h>
#include<math.h>
#define N 32

void initialize(int *input, int val){
    for(int i = 0; i < N; i++)
    {
        input[i] = val;
    }
}

void serialScan(int *in, int *out)
{
    out[0] = in [0];
    for(int i = 1; i < N; i++)
    {
        out[i] = out[i-1] + in[i-1];
    }
}

void printResult(int *array)
{
    for(int i = 0; i < N; i++)
    {
        printf("\n%d ", array[i]);
    }
}
int checkResult(int *array)
{
    for(int i = 0; i < N; i++)
    {
        if(array[i] != (i+1))
        {
            return 0;
        }
    }
    return 1;
}

__global__ void naiveScanOneBlock(int *input, int *output)
{
    extern __shared__ int temp[];

    int tid = threadIdx.x;
    int pout = 0, pin = 1;

    temp[pout*N+tid] =  input[tid];
    temp[pin*N+tid] =  input[tid];
     __syncthreads();
    
    for(int offset = 1; offset < N; offset *= 2)
    {
       pout = 1 - pout;
       pin  = 1 - pout;

       if(tid >= offset)
       {
        temp[pout*N+tid] = temp[pout*N+tid] + temp[pin*N+tid - offset];
       }else{
        temp[pout*N+tid] = temp[pin*N+tid];
       }
       
       __syncthreads();
    }
    output[tid] = temp[pout*N+tid]; 
    //printf("\n output[%d] = %d", tid, output[tid]);
}
int main(){

    int *inputArray = (int *)malloc(N*sizeof(int));
    if(!inputArray)
    {
        printf("\n Error while allocating memory to inputArray!");
    }

    int *outputArray = (int *)malloc(N*sizeof(int));
    if(!outputArray)
    {
        printf("\n Error while allocating memory to inputArray!");
    }
    initialize(inputArray, 1);
    initialize(outputArray, 0);
    clock_t begin =  clock();
    serialScan(inputArray,outputArray);
    clock_t end =  clock();
    double CPUtime_taken = (double)(end - begin)/CLOCKS_PER_SEC;
    
    int flag = checkResult(outputArray);
    if(flag == 0)
    {
        printf("\n Sequential results are not matching!");
    }else{
        printf("\n Sequential execution Successful!");
    }
    initialize(outputArray, 0);
    int *d_input, *d_output;

    cudaMalloc((void **)&d_input, N*sizeof(int));
    cudaMalloc((void **)&d_output, N*sizeof(int));

    cudaMemcpy(d_input,inputArray,N*sizeof(int),cudaMemcpyHostToDevice);
    
  float GPUelapsed = 0.0;  // To store final kernel execution time 
  cudaEvent_t start, stop; // Variables to record start and stop of kernel
  cudaEventCreate(&start); // Event create start
  cudaEventCreate(&stop);  // Event create stop

  cudaEventRecord(start, 0); // Record time at start variables

    naiveScanOneBlock<<<1, N, N*2*sizeof(int)>>>(d_input, d_output);
    cudaDeviceSynchronize();
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&GPUelapsed, start, stop);

    cudaEventDestroy(start); // Event destroy start
    cudaEventDestroy(stop);  // Event destroy stop

    cudaMemcpy(outputArray,d_output,N*sizeof(int),cudaMemcpyDeviceToHost);
    //printResult(outputArray);
    int flag1 = checkResult(outputArray);
    if(flag1 == 0)
    {
        printf("\n Parallel results are not matching!");
    }else{
        printf("\n Parallel execution Successful!");
    }
    printf("\n *****************************************************************************\n");
     printf("\n Parallel Prefix Sum using one block");
     printf("\n N = 1024   # threads = 1024");
    printf("\n Elapsed Time on CPU is %f ms", CPUtime_taken*1000);
    printf("\n Elapsed Time on GPU is %0.10f ms",GPUelapsed);
    printf("\n Speedup = (CPU time)/(GPU time) = %f", (CPUtime_taken*1000)/GPUelapsed);
    printf("\n *****************************************************************************\n");
}