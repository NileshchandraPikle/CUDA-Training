/*
   Program name: HelloGPU.cu
    Author name: Dr. Nileshchandra Pikle
           Email: nilesh.pikle@gmail.com
  Contact Number: 7276834418  
         Webpage: https://piklenileshchandra.wixsite.com/personal
    
    Purpose: To demonstarte 
             1. How to write a simple CUDA program
             2. Calling CUDA kernel  
             3. How to compile & run CUDA program

    Discrition: Given two functions helloCPU() and helloGPU()
                helloCPU() function is executed on CPU and prints message
                "Hello from the CPU."
                
                helloGPU() function is executed on GPU and prints message
                "Hello from the GPU." 

                 To compile nvcc -arch=sm_35 1_HelloGPU.cu
                 To Run     ./a.out
*/
#include <stdio.h>

void helloCPU()
{
  printf("Hello from the CPU.\n");
}
__global__ void helloGPU()
{
  if(threadIdx.x==1011 && blockIdx.x==298)
    {
        printf("Hello also from the GPU.\n");
    }
}

int main()
{

  helloCPU();
  // First #thread blocks Second = # threads per block 
  /*
    Task 1: Refactor the kernel launch to print "Hello also from the GPU." exactly once.
            You can modify the number of blocks and threads per block.
            Hint: Total number of threads = Number of blocks * Threads per block
    Task 2: Use cudaDeviceSynchronize() to ensure that the CPU waits for the GPU to finish before exiting the program.
  */
   helloGPU<<<FIXME,FIXME>>>();// Numbe of blocks and Threads per block
   
  return 0;
}



