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
  printf("Hello also from the GPU.\n");
}
/*
   Task 1: hypothesize about the output of the program
   a. if helloCPU() called first and then helloGPU()
   b. if helloGPU() called first and then helloCPU()
   c. verify your hypothesis by running the program
*/
int main()
{
  helloCPU();
  // First #thread blocks Second = # threads per block 
   helloGPU<<<3,2>>>();// Numbe of blocks and Threads per block
   cudaDeviceSynchronize();
  return 0;
}



