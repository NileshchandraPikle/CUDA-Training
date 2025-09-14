/*
   Program name: MatrixTranspose.cu
    Author name: Dr. Nileshchandra Pikle
           Email: nilesh.pikle@gmail.com
  Contact Number: 7276834418   
         Webpage: https://piklenileshchandra.wixsite.com/personal
    
        Purpose: To perform a Matrix Transpose computation
    Description: There are 4 variants of Matrix Transpose
	             1. copy Kernel: This is not actually transpose kernel it is just a copy kernel to benchmark and compare 
				                 its performance with other variants of Transpose kernels
				 2. Naive Method: Simply by switcing row and column ids transpose is performed. Only global memory used here.
				                  AT[idx+idy*N] = A[idy+idx*N];
								  Read to array A is Un-coalesced and Write to array AT is coalesced.
				 3. Using shared memory: Here shared memory used to load & store data both in coalesced fashion.
				                         However this suffers from shared memory bank conflicts while writing into global memory.
										 
				 4. Avoiding bank-conflicts: To avoid bank conflicts padding is used.
				                             __shared__ float s_A[BDIM][BDIM+1];
*/

#include <stdio.h>
#include <stdlib.h>
#include "cuda.h"

// to compile:
// nvcc -O0 -o transpose transpose.cu -lm
// 
// to run:
// ./transpose 1024

// assume going forward 32x32 threads in each thread-block
#define BDIM 32

// reference "copy" kernel
__global__ void copy(int N, const float *  __restrict__ A, float * __restrict__ AT){
	   
  int idx = threadIdx.x + blockDim.x*blockIdx.x;
  int idy = threadIdx.y + blockDim.y*blockIdx.y;

  // output
  if(idx<N && idy<N){
    AT[idx+idy*N] = A[idx+idy*N];
  }
}

// naive CUDA transpose kernel
__global__ void transposeV1(int N, const float * __restrict__ A, float * __restrict__ AT){
	   
  const int idx = threadIdx.x + blockDim.x*blockIdx.x;
  const int idy = threadIdx.y + blockDim.y*blockIdx.y;

  // output
  if(idx<N && idy<N){
    AT[idx+idy*N] = A[idy+idx*N]; // read A non-coalesced, write AT as coalesced
  }
}


// shared memory CUDA transpose kernel
__global__ void transposeV2(int N, const float *  __restrict__ A, float * __restrict__ AT){
	   
  const int idx = threadIdx.x + blockDim.x*blockIdx.x;
  const int idy = threadIdx.y + blockDim.y*blockIdx.y;

  __shared__ float s_A[BDIM][BDIM];

  // check this is a legal matrix entry
  if(idx<N && idy<N){
    s_A[threadIdx.y][threadIdx.x] = A[idx+idy*N]; // coalesced reads 
  }

  // make sure all threads in this thread-block
  // have read into shared
  __syncthreads();

  // find coordinates of thread in transposed block
  const int idxT = threadIdx.x + blockDim.y*blockIdx.y;
  const int idyT = threadIdx.y + blockDim.x*blockIdx.x;

  // output
  if(idxT<N && idyT<N){
    AT[idxT+idyT*N] = s_A[threadIdx.x][threadIdx.y];
  }
}

// shared memory CUDA transpose kernel with padding to avoid smem bank conflicts
__global__ void transposeV3(int N, const float *  __restrict__ A, float * __restrict__ AT){
	   
  const int idx = threadIdx.x + blockDim.x*blockIdx.x;
  const int idy = threadIdx.y + blockDim.y*blockIdx.y;

  // pad by 1 to avoid 32-width bank-conflicts
  __shared__ float s_A[BDIM][BDIM+1];

  // check this is a legal matrix entry
  if(idx<N && idy<N){
    s_A[threadIdx.y][threadIdx.x] = A[idx+idy*N];
  }

  // ensure all threads in thread-block finish
  __syncthreads();

  // find coordinates of thread in transposed block
  const int idxT = threadIdx.x + blockDim.y*blockIdx.y;
  const int idyT = threadIdx.y + blockDim.x*blockIdx.x;

  // output
  if(idxT<N && idyT<N){
    AT[idxT+idyT*N] = s_A[threadIdx.x][threadIdx.y];    
  }
}


int main(int argc, char **argv){
  
  int N = 2048;
  float *A  = (float*) calloc(N*N, sizeof(float));
  float *AT = (float*) calloc(N*N, sizeof(float));

  printf("N=%d\n", N);

  for(int i=0;i<N;++i){
    for(int j=0;j<N;++j){
      A[j+i*N] = j;
    }
  }

  float *c_A, *c_AT;
  size_t sz = N*N*sizeof(float); // size of matrix
  cudaMalloc(&c_A, sz);
  cudaMalloc(&c_AT, sz);
  cudaMemcpy(c_A, A, sz, cudaMemcpyHostToDevice);

  int Nblocks = (N+BDIM-1)/BDIM; // nearest Nblocks such that Nblocks * BDIM > N
  dim3 threadsPerBlock(BDIM,BDIM,1);
  dim3 blocks(Nblocks,Nblocks,1);
  
  /* Declaring Time variables to measure GPU time*/
  float GPUelapsed1 = 0.0;  // To store final kernel execution time 
  cudaEvent_t start1, stop1; // Variables to record start and stop of kernel
  cudaEventCreate(&start1); // Event create start
  cudaEventCreate(&stop1);  // Event create stop

  cudaEventRecord(start1, 0); // Record time at start variables
  
  copy <<< blocks,threadsPerBlock >>> (N,c_A,c_AT);
  
  cudaEventRecord(stop1, 0);
  cudaEventSynchronize(stop1);
  cudaEventElapsedTime(&GPUelapsed1, start1, stop1);

  cudaEventDestroy(start1); // Event destroy start
  cudaEventDestroy(stop1);  // Event destroy stop
  printf("\n *****************************************************************************\n");
  printf("\n Elapsed Time on GPU COPY KERNEL is %0.10f ms",GPUelapsed1);
  printf("\n *****************************************************************************\n");
  
  
  
  
  /* Declaring Time variables to measure GPU time*/
  float GPUelapsed2 = 0.0;  // To store final kernel execution time 
  cudaEvent_t start2, stop2; // Variables to record start and stop of kernel
  cudaEventCreate(&start2); // Event create start
  cudaEventCreate(&stop2);  // Event create stop

  cudaEventRecord(start2, 0); // Record time at start variables
  
  
  transposeV1 <<< blocks, threadsPerBlock >>> (N, c_A, c_AT);
  
  cudaEventRecord(stop2, 0);
  cudaEventSynchronize(stop2);
  cudaEventElapsedTime(&GPUelapsed2, start2, stop2);

  cudaEventDestroy(start2); // Event destroy start
  cudaEventDestroy(stop2);  // Event destroy stop
  printf("\n *****************************************************************************\n");
  printf("\n Elapsed Time on GPU V1 read A non-coalesced, write AT as coalesced KERNEL is %0.10f ms",GPUelapsed2);
  printf("\n *****************************************************************************\n");
  
  
  
  /* Declaring Time variables to measure GPU time*/
  float GPUelapsed3 = 0.0;  // To store final kernel execution time 
  cudaEvent_t start3, stop3; // Variables to record start and stop of kernel
  cudaEventCreate(&start3); // Event create start
  cudaEventCreate(&stop3);  // Event create stop

  cudaEventRecord(start3, 0); // Record time at start variables
  
  transposeV2 <<< blocks, threadsPerBlock >>> (N, c_A, c_AT);
  
  cudaEventRecord(stop3, 0);
  cudaEventSynchronize(stop3);
  cudaEventElapsedTime(&GPUelapsed3, start3, stop3);

  cudaEventDestroy(start3); // Event destroy start
  cudaEventDestroy(stop3);  // Event destroy stop
  printf("\n *****************************************************************************\n");
  printf("\n Elapsed Time on GPU V2 shared memory CUDA transpose kernel KERNEL is %0.10f ms",GPUelapsed3);
  printf("\n *****************************************************************************\n");
  
   /* Declaring Time variables to measure GPU time*/
  float GPUelapsed4 = 0.0;  // To store final kernel execution time 
  cudaEvent_t start4, stop4; // Variables to record start and stop of kernel
  cudaEventCreate(&start4); // Event create start
  cudaEventCreate(&stop4);  // Event create stop

  cudaEventRecord(start4, 0); // Record time at start variables
  transposeV3 <<< blocks, threadsPerBlock >>> (N, c_A, c_AT);
  cudaEventRecord(stop4, 0);
  cudaEventSynchronize(stop4);
  cudaEventElapsedTime(&GPUelapsed4, start4, stop4);

  cudaEventDestroy(start4); // Event destroy start
  cudaEventDestroy(stop4);  // Event destroy stop
  printf("\n *****************************************************************************\n");
  printf("\n Elapsed Time on GPU V3 shared memory CUDA transpose kernel Bank COnflicts KERNEL is %0.10f ms",GPUelapsed4);
  printf("\n *****************************************************************************\n");

  cudaMemcpy(AT, c_AT, sz, cudaMemcpyDeviceToHost);
  
  // --------------------------------------------------------------------------------

  cudaError_t err = cudaGetLastError();
  if(err != cudaSuccess){
    fprintf(stderr, "CUDA ERROR: %s\n", 
	    cudaGetErrorString(err));
  }  

}