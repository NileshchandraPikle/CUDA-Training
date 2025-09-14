/*
   Program name: ReductionGlobalMemory.cu
    Author name: Dr. Nileshchandra Pikle
           Email: nilesh.pikle@gmail.com
  Contact Number: 7276834418   
         Webpage: https://piklenileshchandra.wixsite.com/personal

        Purpose: To perform sum of array (reduction) using CUDA 
    Description: In this program variuos reduction kernels are mentioned which uses only global memory
	              1. ReductionInterleaved(): Problem is highly divergent warps are very inefficient, and % operator is very slow
				  2. reductionNonDivergent(): Here problem of thread divergence avoided and mod % operator also repalced
				  3. reductionSequentialAddressing(): This kernel uses sequential addressing based reduction to leverage benefits of global memory 
				                                      coalesced access.
				  4. reductionUnrollFinalWarp(): gets benefit of lock based execution in warp  by avoiding loop arithmetic overheads.
*/

#include<stdio.h>
#include<stdlib.h>
#include <cuda_runtime.h>
#define SIZE 16777216

#define CHECK(call)                                                     \
{									\
  const cudaError_t error = call;					\
  if(error != cudaSuccess)						\
  {									\
    printf("Error %s %d", __FILE__, __LINE__);				\
    printf("\n Code %d Reason %s \n",error, cudaGetErrorString(error));	\
    exit(1);								\
  }									\
}	

 __global__ void ReductionInterleaved(double *d_a, double *d_part)
 {
   int gid = blockIdx.x * blockDim.x + threadIdx.x;
   int stride;
   
   double *idata = d_a + blockIdx.x * blockDim.x;
   if(gid >= SIZE)
   {
     return;
   }   
    for(stride = 1; stride < blockDim.x; stride *= 2)
    {
       if(threadIdx.x % (2 * stride) == 0)
       {
         idata[threadIdx.x] += idata[threadIdx.x + stride];
       }
    __syncthreads();
    }
   if(threadIdx.x == 0)
   {
    d_part[blockIdx.x] = idata[0];
   }
 }
 
 __global__ void reductionNonDivergent(double *d_a, double *d_part)
 {
   int gid = blockIdx.x * blockDim.x + threadIdx.x;
   int stride; 
   double *idata = d_a + blockIdx.x * blockDim.x;
   if(gid >= SIZE)
   return;

   for(stride = 1; stride < blockDim.x; stride *=2)
   {
    int index = stride * 2 * threadIdx.x;
    if(index < blockDim.x) 
    {
      idata[index] += idata[index + stride];
    }
    __syncthreads();
   }
   if(threadIdx.x == 0)
   {
    d_part[blockIdx.x] = idata[0];
   }
 } 
 
 
__global__ void reductionSequentialAddressing(double *d_a, double *d_part)
 {
  int gid = threadIdx.x + blockIdx.x * blockDim.x;
  int stride;
  
  double *idata = d_a + blockIdx.x * blockDim.x;

  if(gid >= SIZE)
  return;

  for(stride = blockDim.x / 2; stride >= 1; stride /= 2)
  {
    if(threadIdx.x < stride)
    {
     idata[threadIdx.x] += idata[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if(threadIdx.x == 0)
  {
   d_part[blockIdx.x] = idata[0];
  }
 }
 
  __global__ void reductionUnrollFinalWarp(double *d_a, double *d_part)
 {
   int gid = blockIdx.x * blockDim.x + threadIdx.x;
   int stride;
   double *idata = d_a + blockIdx.x * blockDim.x;
   
   if(gid >= SIZE)
   {
    return;
   }
 
   for(stride = blockDim.x/2; stride >= 32; stride /= 2)
   {
     if(threadIdx.x < stride)
     {
       idata[threadIdx.x] += idata[threadIdx.x + stride]; 
     }
     __syncthreads();
   }

   if(threadIdx.x < 16)idata[threadIdx.x] += idata[threadIdx.x + 16];  
   if(threadIdx.x < 8)idata[threadIdx.x]  += idata[threadIdx.x + 8];
   if(threadIdx.x < 4)idata[threadIdx.x]  += idata[threadIdx.x + 4];
   if(threadIdx.x < 2)idata[threadIdx.x]  += idata[threadIdx.x + 2];
   if(threadIdx.x < 1)idata[threadIdx.x]  += idata[threadIdx.x + 1];

   if(threadIdx.x == 0)
   { 
     d_part[blockIdx.x] = idata[0];
   }
 }


 void initFunc(double *h_part, int numB)
 {
  for(int i = 0; i < numB; i++)
  {
    h_part[i] = 0.0;
  }
 } 
 __global__ void InitKernel(double *d_a)
 {
  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  if(gid < SIZE)
  {
    d_a[gid] = 1.0;
  }
 }


 int main()
 {
   int i;
   double *h_a = (double *)malloc(SIZE * sizeof(double));

   for(i = 0; i < SIZE; i++)
   {
     h_a[i] = 1.0;
   }

   double *d_a, *d_part;
   CHECK(cudaMalloc((void **)&d_a, SIZE*sizeof(double)));
   CHECK(cudaMemcpy(d_a, h_a, SIZE*sizeof(double), cudaMemcpyHostToDevice));
   
   int numB, numT;
   numT = 128;
   numB = SIZE/(float)numT + 1;
   double *h_part = (double *)malloc(numB * sizeof(double));
   CHECK(cudaMalloc((void **)&d_part, numB*sizeof(double)));
  //******************************* Reduction with Interleaved Addressing **************************
  float milliseconds = 0; 
  cudaEvent_t start1, stop1;
  cudaEventCreate(&start1);
  cudaEventCreate(&stop1);
  cudaEventRecord(start1);
   
  ReductionInterleaved<<<numB, numT>>>(d_a,d_part);//<=======================================KERNEL
   
  cudaEventRecord(stop1);
  cudaEventSynchronize(stop1);  
  cudaEventElapsedTime(&milliseconds, start1, stop1);
  printf("\n 1. Parallel execution time Reduction with Interleaved Addressing = %f\n",milliseconds);

   CHECK(cudaMemcpy(h_part, d_part, numB*sizeof(double), cudaMemcpyDeviceToHost));
   double redSum = 0.0;
   for(i = 0; i < numB; i++)
   {
     redSum += h_part[i];
   }
   printf("\n Final Sum = %f\n",redSum);
  
   InitKernel<<<numB,numT>>>(d_a);
   initFunc(h_part, numB);
   redSum = 0.0;
 
 
 //******************************* Reduction with Interleaved Addressing NO Divergence **************************
   
  cudaEventRecord(start1);
 
  reductionNonDivergent<<<numB, numT>>>(d_a, d_part); //<=======================================KERNEL
 
  cudaEventRecord(stop1);
  cudaEventSynchronize(stop1);  
  cudaEventElapsedTime(&milliseconds, start1, stop1);
  printf("\n 2. Parallel execution time Reduction with Interleaved Addressing NO Divergence = %f\n",milliseconds);

   CHECK(cudaMemcpy(h_part, d_part, numB*sizeof(double), cudaMemcpyDeviceToHost));

   for(i = 0; i < numB; i++)
   {
     redSum += h_part[i];
   }
   printf("\n Final Sum = %f\n",redSum);
   InitKernel<<<numB,numT>>>(d_a);
   initFunc(h_part, numB);
   redSum = 0.0;
    
 
 //******************************* Reduction with Sequential Addressing **************************
 
  cudaEventRecord(start1);
  
  reductionSequentialAddressing<<<numB, numT>>>(d_a,d_part);//<=======================================KERNEL   
  
  cudaEventRecord(stop1);
  cudaEventSynchronize(stop1);  
  cudaEventElapsedTime(&milliseconds, start1, stop1);
  printf("\n 3. Parallel execution time Reduction with Sequential addressing = %f\n",milliseconds);

   CHECK(cudaMemcpy(h_part, d_part, numB*sizeof(double), cudaMemcpyDeviceToHost));

   for(i = 0; i < numB; i++)
   {
     redSum += h_part[i];
   }
   printf("\n Final Sum = %f\n",redSum);
   InitKernel<<<numB,numT>>>(d_a);
   initFunc(h_part, numB);
   redSum = 0.0;
   

  //******************************* Reduction with Unrolling Final Warp ******************************
  
  cudaEventRecord(start1);
  
  reductionUnrollFinalWarp<<<numB, numT>>>(d_a, d_part);//<===============================================KERNEL
  
  cudaEventRecord(stop1);
  cudaEventSynchronize(stop1);  
  cudaEventElapsedTime(&milliseconds, start1, stop1);
  printf("\n 4. Parallel execution time reductionUnrollFinalWarp = %f\n",milliseconds);

   CHECK(cudaMemcpy(h_part, d_part, numB*sizeof(double), cudaMemcpyDeviceToHost));

   for(i = 0; i < numB; i++)
   {
     redSum += h_part[i];
   }
   printf("\n Final Sum = %f \n NumThreads = %d numB = %d", redSum,numT,numB);
   InitKernel<<<numB,numT>>>(d_a);
   initFunc(h_part, numB);
   redSum = 0.0;
  
   free(h_a);
   free(h_part);
   cudaFree(d_a);
   cudaFree(d_part);

   return(0);
 }
