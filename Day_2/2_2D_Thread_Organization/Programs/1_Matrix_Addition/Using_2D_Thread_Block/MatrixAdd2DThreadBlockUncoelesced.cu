/*
   Program name: MatAdd.cu
    Author name: Dr. Nileshchandra Pikle
           Email: nilesh.pikle@gmail.com
  Contact Number: 7276834418   
         Webpage: https://piklenileshchandra.wixsite.com/personal  

    Purpose: To perform Matrix addition using CUDA using 1D thead blocks

    Description: Matrix addition using multiple 2D thread blocks Uncoalesced memroy access
    Here we will first understand how to handle 2D data structure such as Matrix using 2D thread blocks and 2 D grid size.
    Computation is [C] = [A] + [B] where all matrices are of same dimension. 
    Assuming matrices dimension of M x N we will launch M number of threads where each thread is responsible to complete
    corresponding row addition. 
*/
#include <stdio.h>
#include<time.h>
#include<math.h>


__global__ void Matrix_Add_using2DBlocks(double *A, double *B, double *C, int M, int N)
{
  
  int col = threadIdx.x + blockIdx.x * blockDim.x; // Global thread Id
  int row = threadIdx.y + blockIdx.y * blockDim.y; // Global thread Id
  int stride = blockDim.x*gridDim.x;
   if(row < M && col < N)  // To avoid out of order memory access when  " # threads > M "
   {   
    C[col*M + row] = A[col*M + row] + B[col*M + row]; // Uncoalesced Memory access

   }
}
void matAddCPU(double *A, double *B, double *C, int M, int N)
{
  
  for(int i = 0; i < M; i++)
  {
    for(int j = 0; j < N; j++)
    {
      C[i*N + j] = A[i*N + j] + B[i*N + j];
    }
  }
}

int main()
{
 int i,j,M = 1000, N = 1000; 
  
  /*********************** Memory Allocation on CPU **********************************/
  
  double *h_A = (double *)malloc(M*N * sizeof(double)); // Memory allocation on CPU for vector h_A  input
  double *h_B = (double *)malloc(M*N * sizeof(double)); // Memory allocation on CPU for vector h_B  input
  double *h_C = (double *)malloc(M*N * sizeof(double)); // Memory allocation on CPU for vector h_C  output
  double *hr_C = (double *)malloc(M*N * sizeof(double));// Memory allocation on CPU for vector hr_C  output from GPU

  double *d_A, *d_B, *d_C; // Decleration of GPU variables
   
  /****************************** Error Handling ***********************************/
   if(!h_A)
   {
    printf("\n CPU: Error occured while allocating memory to h_A!");
   }
   if(!h_B)
   {
    printf("\n CPU: Error occured while allocating memory to h_B!");
   }
   if(!h_C)
   {
    printf("\n CPU: Error occured while allocating memory to h_C!");
   }

  /************************** Data initialization on CPU *****************************/

   for(i = 0; i < M; i++)
   {
    for(j = 0; j < N; j++ )
    {
     h_A[i*N+j] = 2;
     h_B[i*N+j] = 2;
     h_C[i*N+j] = 0;
     hr_C[i*N+j] = 0;
     }
   }   
  /************************** Vector addition on CPU *********************************/
   clock_t begin =  clock();
   
   matAddCPU(h_A, h_B, h_C,M,N);
   clock_t end =  clock();
   double CPUtime_taken = (double)(end - begin)/CLOCKS_PER_SEC;

   
   for(i = 0; i < M; i++)
   { 
     for(j = 0; j < N; j++ )
     {
      // printf("\n h_C[%d][%d] = %f",i,h_C[i*N+j]);
     }
     //printf("\n");
   }
   

  /*
    1. To perform matrix addition on GPU first we have to declare variables on GPU.
       These vaiables have been already declared as d_A, d_B, d_C where d_ stands for
       these varaibles are declared on device. Note that d_ is NOT a keyword it used 
       to separate device and host variables.

    2. As program will be executed on GPU, memory should be allocated for device variables as well
       The memory is allocated using cudaMalloc() function which takes two arguments address of device
       variable and size of memory.

    3. Once memory is allocated om GPU, data should be initialized. Either you can initialize data by 
       using separate kernel or transfer it from host to device. In this assignment we will use
       data transfer because it is often used in real life applications.
       
       To transfer data cudaMemcpy() function is used which has 4 parameters as follows
       
       cudaMemcpy(dest_addr, src_addr, size, direction_of_copy);
  
       a. dest_addr = Destination variable address
       b. src_addr  = Source variable address
       c. size      = Size of memory to be transfered
       b. direction_of_copy = data can be transfered from Host to Device of Device to Host

    4. Kernel lauch is similar to C-programming function. Only difference is thread configuraion is added.
 
       Matrix_Add_using2DBlocks<<<NumberOfThreadBlocks, NumberOfThreadsPerBlock>>>(d_A, d_B, d_C, N);

       NumberOfThreadBlocks   : Integer value determines number of thread blocks to be launched
       NumberOfThreadsPerBlock: Integer value determines number of threads per block to be launched

    5. Data is copied back from device to host using cudaMemcpy() function 
  
    6. Finally both CPU and GPU memories are freed     
  */

 
  /************************** 2. Memory allocation on GPU ******************************/

   cudaMalloc((void **)&d_A, M*N*sizeof(double)); // Allocate memory on GPU for variable d_a  input
   cudaMalloc((void **)&d_B, M*N*sizeof(double)); // Allocate memory on GPU for variable d_b  input
   cudaMalloc((void **)&d_C, M*N*sizeof(double)); // Allocate memory on GPU for variable d_c  output

  /******************** 3. Transfer data from Host to Device ***************************/

  cudaMemcpy(d_A, h_A, M*N*sizeof(double), cudaMemcpyHostToDevice); // Copy data from Host to Device for vector a
  cudaMemcpy(d_B, h_B, M*N*sizeof(double), cudaMemcpyHostToDevice); // Copy data from Host to Device for vector b
  cudaMemcpy(d_C, hr_C, M*N*sizeof(double), cudaMemcpyHostToDevice); // Copy data from Host to Device for vector c

  /******************* 4. Kernel lauch to execute Matrix addition using 2D blocks on Device **********************/
  
  dim3 threads(16,16,1);
  dim3 blocks( ceil(M/(double)threads.x), ceil(N/(double)threads.y),1);
  
  /* Declaring Time variables to measure GPU time*/
  float GPUelapsed = 0.0;  // To store final kernel execution time 
  cudaEvent_t start, stop; // Variables to record start and stop of kernel
  cudaEventCreate(&start); // Event create start
  cudaEventCreate(&stop);  // Event create stop

  cudaEventRecord(start, 0); // Record time at start variables

  /*Matrix Addition using 1D thread blocks*/
 
  Matrix_Add_using2DBlocks<<<blocks, threads>>>(d_A, d_B, d_C,M, N);

  cudaEventRecord(stop, 0);
  cudaEventSynchronize(stop);
  cudaEventElapsedTime(&GPUelapsed, start, stop);

  cudaEventDestroy(start); // Event destroy start
  cudaEventDestroy(stop);  // Event destroy stop
  

  printf("\n *****************************************************************************\n");
  printf("\n Matrix addition using 2D blocks ");
  printf("\n N = %d   # threads = %d",N,threads.x*threads.y*blocks.x*blocks.y);
  printf("\n Elapsed Time on CPU is %f ms", CPUtime_taken*1000);
  printf("\n Elapsed Time on GPU is %0.10f ms",GPUelapsed);
  printf("\n Speedup = (CPU time)/(GPU time) = %f", (CPUtime_taken*1000)/GPUelapsed);
  printf("\n *****************************************************************************\n");
  /********************* 5. Copy results back from GPU to CPU************************************/
  cudaMemcpy(hr_C, d_C, M*N*sizeof(double), cudaMemcpyDeviceToHost); // Copy data from Device to Host for vector c
  
  /************* Validate whether CPU and GPU results are matching or NOT ***********************/
 int flag = 0;
 for(i = 0; i < M; i++)
  {
    for(j = 0; j < N; j++ )
     {
       if(hr_C[i*N+j] != h_C[i*N+j])
       {
       printf("\n Results are wrong!!!\n");
       printf("\n hr_C[%d][%d] = %f",i,j,hr_C[i*N+j]);
       flag = 1;
       break;
       // 
       } 
     }
   }
   if(flag == 1)
   {
    printf("\n Results are wrong!!!\n");
   }
   
  /* 6. Free CPU memory*/
  free(h_A); 
  free(h_B);
  free(h_C);
  free(hr_C);
  /* 7. Free GPU memory*/
  cudaFree(d_A); 
  cudaFree(d_B);
  cudaFree(d_C);
return(0);
}


