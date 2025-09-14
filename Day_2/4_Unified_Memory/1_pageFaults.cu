/*
   Program name: 1_pageFaults.cu
    Author name: Dr. Nileshchandra Pikle
           Email: nilesh.pikle@gmail.com
  Contact Number: 7276834418   
         Webpage: https://piklenileshchandra.wixsite.com/personal  

    Purpose: To understand unified memory behaviour

    Description: A simple host and device functions are executed in specific order to understand pagefault pattern 
*/

/*
  Answer the below questions and then check your understanding by executing the functions as mentioned
  Is there evidence of memory migration and/or page faulting when unified memory is accessed only by the CPU?
  Is there evidence of memory migration and/or page faulting when unified memory is accessed only by the GPU?
  Is there evidence of memory migration and/or page faulting when unified memory is accessed first by the CPU then the GPU?
  Is there evidence of memory migration and/or page faulting when unified memory is accessed first by the GPU then the CPU?
*/

__global__ void deviceKernel(int *a, int N)
{
  int idx = threadIdx.x + blockIdx.x * blockDim.x;
  int stride = blockDim.x * gridDim.x;

  for (int i = idx; i < N; i += stride)
  {
    a[i] = 1;
  }
}

void hostFunction(int *a, int N)
{
  for (int i = 0; i < N; ++i)
  {
    a[i] = 1;
  }
}

int main()
{
  int N = 2<<24;
  size_t size = N * sizeof(int);
  int *a;
  cudaMallocManaged(&a, size);
  hostFunction(a, N);
  cudaFree(a);
}
