/*
   Program name: TiledMatrixMultiplication.cu
    Author name: Dr. Nileshchandra Pikle
           Email: nilesh.pikle@gmail.com
  Contact Number: 7276834418   
         Webpage: https://piklenileshchandra.wixsite.com/personal  

    Purpose: To perform Tiled Matrix multiplication using CUDA using 2D thead blocks

    Description: Matrix multiplication using multiple 2D thread blocks
    Here we will first understand how to handle 2D data structure such as Matrix using 2D thread blocks and 2 D grid size.
    Computation is [C] = [A] * [B] where all matrices are of same dimension. 
    Assuming matrices dimension of M x N we will launch M number of threads where each thread is responsible to complete
    corresponding row addition. 
	
	1. The shared memory of size TILE_WIDTH x TILE_WIDTH is allocated for two matrices
	2. Thread block dimension is also of TILE_WIDTH x TILE_WIDTH
	3. Each block loads corrsponding elements from Input matrices and stores in shared memory
	4. Each thread performs partial compuations and stores in sum variable
	5. Finally all threads write result to global memory
*/
#include <stdio.h>
#include<time.h>
#include<math.h>
#define TILE_WIDTH 32

__global__ void TiledMatrix_Mul_using2DBlocks(float *A, float *B, float *C, int M)
{
  
  int tx = threadIdx.x;
  int ty = threadIdx.y;
  int bx = blockIdx.x;
  int by = blockIdx.y;
  
  int row = ty + by * blockDim.y; // Global thread Id
  int col = tx + bx * blockDim.x; // Global thread Id
  
  __shared__ float ATile[TILE_WIDTH][TILE_WIDTH];
  __shared__ float BTile[TILE_WIDTH][TILE_WIDTH];
  float sum = 0.0;
  for(int p = 0; p < M/TILE_WIDTH; p++)
  {
    ATile[ty][tx] = A[row*M + (p*TILE_WIDTH + tx)];
	BTile[ty][tx] = B[(p*TILE_WIDTH + ty)*M + col];
	__syncthreads();
	 
	for(int i = 0; i < TILE_WIDTH; i++)
	{
	  sum += ATile[ty][i] *  BTile[i][tx];
	}
	__syncthreads();	
  }
  C[row * M + col] = sum;
}
void matMulCPU(float *A, float *B, float *C, int M)
{
int i,j,k;
  
   float sum = 0.0;
   for(i = 0; i < M; i++)
   { 
    
     for(j = 0; j < M; j++ )
     {
        sum = 0.0; 
       for(k = 0; k < M; k++)
       {
          sum += A[i*M+k]*B[k*M+j];
       }
       C[i*M+j] = sum;
       //printf("%f ", C[i*M+j]);
     }
     //printf("\n");
   }
}

int main()
{
 int i,j,M = 1024; 
  
  /*********************** Memory Allocation on CPU **********************************/
  
  float *h_A = (float *)malloc(M*M * sizeof(float)); // Memory allocation on CPU for vector h_A  input
  float *h_B = (float *)malloc(M*M * sizeof(float)); // Memory allocation on CPU for vector h_B  input
  float *h_C = (float *)malloc(M*M * sizeof(float)); // Memory allocation on CPU for vector h_C  output
  float *hr_C = (float *)malloc(M*M * sizeof(float));// Memory allocation on CPU for vector hr_C  output from GPU

  float *d_A, *d_B, *d_C; // Decleration of GPU variables
   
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
    for(j = 0; j < M; j++ )
    {
     h_A[i*M+j] = i;
     h_B[i*M+j] = j;
     h_C[i*M+j] = 0;
     hr_C[i*M+j] = 0;
     }
   }   
  /************************** Matrix Multiplication on CPU *********************************/
   clock_t begin =  clock();
   
   matMulCPU(h_A, h_B, h_C,M);
   clock_t end =  clock();
   float CPUtime_taken = (float)(end - begin)/CLOCKS_PER_SEC;

    /*
    1. To perform matrix multiplication on GPU first we have to declare variables on GPU.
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
 
       Matrix_Mul_using2DBlocks<<<NumberOfThreadBlocks, NumberOfThreadsPerBlock>>>(d_A, d_B, d_C, M);

       NumberOfThreadBlocks   : Integer value determines number of thread blocks to be launched
       NumberOfThreadsPerBlock: Integer value determines number of threads per block to be launched

    5. Data is copied back from device to host using cudaMemcpy() function 
  
    6. Finally both CPU and GPU memories are freed     
  */

 
  /************************** 2. Memory allocation on GPU ******************************/

   cudaMalloc((void **)&d_A, M*M*sizeof(float)); // Allocate memory on GPU for variable d_a  input
   cudaMalloc((void **)&d_B, M*M*sizeof(float)); // Allocate memory on GPU for variable d_b  input
   cudaMalloc((void **)&d_C, M*M*sizeof(float)); // Allocate memory on GPU for variable d_c  output

  /******************** 3. Transfer data from Host to Device ***************************/

  cudaMemcpy(d_A, h_A, M*M*sizeof(float), cudaMemcpyHostToDevice); // Copy data from Host to Device for vector a
  cudaMemcpy(d_B, h_B, M*M*sizeof(float), cudaMemcpyHostToDevice); // Copy data from Host to Device for vector b
  cudaMemcpy(d_C, hr_C, M*M*sizeof(float), cudaMemcpyHostToDevice); // Copy data from Host to Device for vector c

  /******************* 4. Kernel lauch to execute Matrix Multiplication on Device **********************/
  
  dim3 threads(TILE_WIDTH,TILE_WIDTH,1);
  dim3 blocks( ceil(M/(float)threads.x), ceil(M/(float)threads.y),1);

  
  /* Declaring Time variables to measure GPU time*/
  float GPUelapsed = 0.0;  // To store final kernel execution time 
  cudaEvent_t start, stop; // Variables to record start and stop of kernel
  cudaEventCreate(&start); // Event create start
  cudaEventCreate(&stop);  // Event create stop

  cudaEventRecord(start, 0); // Record time at start variables

  /*Tiled Matrix Addition using 2D thread blocks*/
 
  TiledMatrix_Mul_using2DBlocks<<<blocks, threads>>>(d_A, d_B, d_C,M);
  cudaDeviceSynchronize();
  cudaEventRecord(stop, 0);
  cudaEventSynchronize(stop);
  cudaEventElapsedTime(&GPUelapsed, start, stop);

  cudaEventDestroy(start); // Event destroy start
  cudaEventDestroy(stop);  // Event destroy stop
  

  printf("\n *****************************************************************************\n");
  printf("\n Tiled Matrix Multiplication using many 2D blocks ");
  printf("\n M = %d   # threads = %d",M,blocks.x*blocks.y*threads.x*threads.y);
  printf("\n Elapsed Time on CPU is %f ms", CPUtime_taken*1000);
  printf("\n Elapsed Time on GPU is %0.10f ms",GPUelapsed);
  printf("\n Speedup = (CPU time)/(GPU time) = %f", (CPUtime_taken*1000)/GPUelapsed);
  printf("\n *****************************************************************************\n");
  /********************* 5. Copy results back from GPU to CPU************************************/
  cudaMemcpy(hr_C, d_C, M*M*sizeof(float), cudaMemcpyDeviceToHost); // Copy data from Device to Host for vector c
  
  /************* Validate whether CPU and GPU results are matching or NOT ***********************/
 int flag = 0;
 for(i = 0; i < M; i++)
  {
    for(j = 0; j < M; j++ )
     {
       if(hr_C[i*M+j] != h_C[i*M+j])
       {
      // printf("\n Results are wrong!!!\n");
       //printf("\n hr_C[%d][%d] = %f",i,j,hr_C[i*M+j]);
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


