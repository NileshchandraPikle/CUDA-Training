/*
 Program name: CoalescedUncoalesced.cu
    Author name: Dr. Nileshchandra Pikle
           Email: nilesh.pikle@gmail.com
  Contact Number: 7276834418   
         Webpage: https://piklenileshchandra.wixsite.com/personal  

    Purpose: To demostrate the effect of Coalesced & Uncoalesced memory access to global memory.
    
    Change flag variable as per the requirement 
    flag = 0 Coalesced memory access
    flag = 1 Uncoalesced memory access
    STEP determines the distance between consucative threads data access
    
    NOTE THAT THERE IS A DUMMY COMPUTATION "experimentAccess" KERNEL FOR DEMONSTRATION OF MEMORY ACCESS PATTERN
*/

#include <stdio.h>
#include <math.h>

#define N 1024*1024
#define STEP 4

__global__ void initializeArray(int *Array, int val)
{
  int gid = threadIdx.x + blockIdx.x * blockDim.x;
  if(gid < N)
  {
    Array[gid] = val;
  }
}

void printArray(int *A_array)
{
  for(int i = 0; i < N; i++)
  {
    printf("\n A_array[%d] = %d", i, A_array[i]);
  }
}

__global__ void experimentAccess(int *A_array, int *B_array, int *C_array, int flag)
{
  int gid = threadIdx.x + blockIdx.x * blockDim.x;
  if(gid < N)
  {
    if(flag == 0)//coalesced
    {
      C_array[gid] = A_array[gid] + B_array[gid];
    }else if(flag == 1) // Uncoalesced
    {
      C_array[gid] = A_array[STEP * gid] + B_array[STEP * gid];
    }
  }
}

int main(int argc, char** argv)
{

    int *A_array, *B_array, *C_array;
    
    cudaMallocManaged(&A_array, STEP*N*sizeof(int));
    cudaMallocManaged(&B_array, STEP*N*sizeof(int));
    cudaMallocManaged(&C_array, STEP*N*sizeof(int));
    
    int initThreads, initBlocks;
    
    initThreads = 1024;
    initBlocks = ceil(N/(float)initThreads);
    
    initializeArray<<<initBlocks, initThreads>>>(A_array, 2);
    initializeArray<<<initBlocks, initThreads>>>(B_array, 2);
    initializeArray<<<initBlocks, initThreads>>>(C_array, 0);
    cudaDeviceSynchronize();
    
    int threads_per_block = 1024;
    int blocks = ceil(N / (float)threads_per_block);
    int flag = 1; // 0 - coalesced  1 - Uncoalesced
    
    float GPUelapsed = 0.0;  // To store final kernel execution time 
    cudaEvent_t start, stop; // Variables to record start and stop of kernel
    cudaEventCreate(&start); // Event create start
    cudaEventCreate(&stop);  // Event create stop

    cudaEventRecord(start, 0); // Record time at start variables
    experimentAccess<<<blocks, threads_per_block>>>(A_array, B_array, C_array,flag);
    
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&GPUelapsed, start, stop);

    cudaEventDestroy(start); // Event destroy start
    cudaEventDestroy(stop);  // Event destroy stop
  
    printf("\n *****************************************************************************");
    if(flag == 0)
    {
     printf("\n Elapsed Time on GPU for Coalesced access is %0.10f ms",GPUelapsed);
    }else{
      printf("\n Elapsed Time on GPU for Uncoalesced access is %0.10f ms",GPUelapsed);
    }
    cudaDeviceSynchronize();
    
   
   //printArray(A_array);
    cudaFree(A_array);
    cudaFree(B_array);
    cudaFree(C_array);
    
    return 0;
}