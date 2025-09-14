/*
   Program name: Histogram.cu
    Author name: Dr. Nileshchandra Pikle
           Email: nilesh.pikle@gmail.com
  Contact Number: 7276834418   
         Webpage: https://piklenileshchandra.wixsite.com/personal
    
        Purpose: To perform a 2D convolution operation on an input image using constant memory 
    Description: A 2D convolution operation is a common image processing operation used for various tasks such as blurring, edge detection, and feature extraction.
                 It involves applying a filter or kernel to an input image to obtain a transformed output image. 
                 The filter is a small matrix of weights or coefficients that is convolved with the corresponding pixels in the image.
                 In this program, we will --
                 1. generate an input image of size M*M with random values for each pixel
                 2. use constant memory for storing the 3*3 filter
                 3. thread block dimension is 16*16
                 4. each thread is responsible for applying a filter or to an input image to obtain a transformed output image


*/
#include <stdio.h>
#include<time.h>
#include<math.h>

#define M 8192

#define FILTER_SIZE 3


// Filter
     /*********************** Filter creation on constant memory **********************************/
__constant__ float constantFilter[FILTER_SIZE][FILTER_SIZE];


__global__ void convolution_global(float* inputImage, float* outputImage, float * filter)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col < M && row < M) {
        float sum = 0.0f;
        for (int i = 0; i < FILTER_SIZE; ++i) {
            for (int j = 0; j < FILTER_SIZE; ++j) {
                int x = col + i - FILTER_SIZE / 2;
                int y = row + j - FILTER_SIZE / 2;
                if (x >= 0 && x < M && y >= 0 && y < M) {
                    sum += filter[i*FILTER_SIZE+j] * inputImage[y * M + x];
                }
            }
        }
        outputImage[row * M + col] = sum;
    }

}

__global__ void convolution(float* inputImage, float* outputImage)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col < M && row < M) {
        float sum = 0.0f;
        for (int i = 0; i < FILTER_SIZE; ++i) {
            for (int j = 0; j < FILTER_SIZE; ++j) {
                int x = col + i - FILTER_SIZE / 2;
                int y = row + j - FILTER_SIZE / 2;
                if (x >= 0 && x < M && y >= 0 && y < M) {
                    sum += constantFilter[i][j] * inputImage[y * M + x];
                }
            }
        }
        // Output Image
     /***each thread is responsible for applying a filter or to an input image to obtain a transformed output image ***/
        outputImage[row * M + col] = sum;
    }
}

void Sequential_convolution(float* inputImage, float* outputImage, float *hostFilter)
{
   
    for(int row = 0; row< M; row++)
    {
      for(int col = 0; col < M; col++)
      {
       float sum = 0.0f;
        for (int i = 0; i < FILTER_SIZE; ++i) {
            for (int j = 0; j < FILTER_SIZE; ++j) {
                int x = col + i - FILTER_SIZE / 2;
                int y = row + j - FILTER_SIZE / 2;
                if (x >= 0 && x < M && y >= 0 && y < M) {
                    sum += hostFilter[i*FILTER_SIZE+j] * inputImage[y * M + x];
                }
            }
        }    
        outputImage[row * M + col] = sum;
      
      }
    
    }
}
void verifyResults(float *hr_OutputImage, float *h_OutputImage)
{
 int flag = 0;
 for(int i = 0; i < M; i++)
 {
   for(int j = 0; j < M; j++)
   {
    if(hr_OutputImage[i*M+j] != h_OutputImage[i*M+j])
    {
      flag = 1;
      break;
    }
   }
 }
 if(flag == 1)
 {
   printf("\n Busted! Results are wrong!!!");
 }else{
   printf("\n Awesome! Results are Correct!!!");
 }
}

int main()
{
    // Input image
     /*********************** Memory Allocation on CPU **********************************/
  
  float *h_InputImage = (float *)malloc(M*M * sizeof(float)); // Memory allocation on CPU for vector h_A  input
  float *h_OutputImage = (float *)malloc(M*M * sizeof(float)); // Memory allocation on CPU for vector h_B  input
  float *hr_OutputImage = (float *)malloc(M*M * sizeof(float)); // Memory allocation on CPU for vector h_B  input
  
  /****************************** Error Handling ***********************************/
   cudaError_t err = cudaSuccess;

   if(!h_InputImage)
   {
    printf("\n CPU: Error occured while allocating memory to h_InputImage!");
   }
   if(!h_OutputImage)
   {
    printf("\n CPU: Error occured while allocating memory to h_OutputImage!");
   }
   if(!hr_OutputImage)
   {
    printf("\n CPU: Error occured while allocating memory to hr_OutputImage!");
   }

   /************************** Data initialization on CPU *****************************/

   int upper = 5, lower = 0;
    for(int i = 0; i < M*M; i++)
    {
          h_InputImage[i] = (rand() % (upper - lower + 1)) + lower;
          hr_OutputImage[i] = 0.0;
          h_OutputImage[i] = 0.0;
    }

    // Filter
    /************************** Filter initialization on CPU *****************************/
    float *hostFilter = (float *)malloc(FILTER_SIZE*FILTER_SIZE * sizeof(float));
    hostFilter[0] = 1;
    hostFilter[1] = 2;
    hostFilter[2] = 1;
    hostFilter[3] = 0;
    hostFilter[4] = 0;
    hostFilter[5] = 0;
    hostFilter[6] = -1;
    hostFilter[7] = -2;
    hostFilter[8] = -1;                                              
    /******************************* Sequential Function Call *********************************/
    
    clock_t t;       // C programming clock functions
    t = clock();     // Record start time 
    Sequential_convolution(h_InputImage, h_OutputImage, hostFilter);
    t = clock() - t;  // Record end time and find difference
    double CPUtime_taken = ((double)t)/CLOCKS_PER_SEC;
    
    
    /************************** Copy Filter to constant memory of device *****************************/
    cudaMemcpyToSymbol(constantFilter, hostFilter, sizeof(float) * FILTER_SIZE * FILTER_SIZE);

     /**************************Memory allocation on GPU for input, output images and filter ******************************/
    float* deviceInputImage;
    float* deviceOutputImage;
    float *device_filter;
    cudaMalloc((void**)&deviceInputImage, sizeof(float) * M * M);
    cudaMalloc((void**)&deviceOutputImage, sizeof(float) * M * M);
    cudaMalloc((void**)&device_filter, sizeof(float) * FILTER_SIZE * FILTER_SIZE);
     /************************** Copy input image to device memory ******************************/
    cudaMemcpy(deviceInputImage, h_InputImage, sizeof(float) * M * M, cudaMemcpyHostToDevice);
    cudaMemcpy(device_filter, hostFilter, sizeof(float) * FILTER_SIZE * FILTER_SIZE, cudaMemcpyHostToDevice);

    /************************** Define grid and block dimensions ******************************/
    dim3 blockDim(16, 16);
    dim3 gridDim((M + blockDim.x - 1) / blockDim.x, (M + blockDim.y - 1) / blockDim.y);

    /************************** Launch the convolution using constant memory kernel ******************************/
    const int ITERS = 10;
    // Warm-up
    convolution<<<gridDim, blockDim>>>(deviceInputImage, deviceOutputImage);
    cudaDeviceSynchronize();

    // Measure kernel-only times
    float kernel_ms[ITERS];
    for (int it = 0; it < ITERS; ++it) {
        cudaEvent_t kstart, kstop;
        cudaEventCreate(&kstart);
        cudaEventCreate(&kstop);
        cudaEventRecord(kstart, 0);
        convolution<<<gridDim, blockDim>>>(deviceInputImage, deviceOutputImage);
        cudaEventRecord(kstop, 0);
        cudaEventSynchronize(kstop);
        cudaEventElapsedTime(&kernel_ms[it], kstart, kstop);
        cudaEventDestroy(kstart);
        cudaEventDestroy(kstop);
    }
    // Compute kernel mean
    double kernel_sum = 0.0;
    for (int i = 0; i < ITERS; ++i) kernel_sum += kernel_ms[i];
    double kernel_mean = kernel_sum / ITERS;

    // Measure host->device and device->host transfer times separately
    float htod_ms = 0.0f, dtoh_ms = 0.0f;
    // HtoD
    {
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0);
        cudaEventCreate(&t1);
        cudaEventRecord(t0, 0);
        cudaMemcpy(deviceInputImage, h_InputImage, sizeof(float) * M * M, cudaMemcpyHostToDevice);
        cudaEventRecord(t1, 0);
        cudaEventSynchronize(t1);
        cudaEventElapsedTime(&htod_ms, t0, t1);
        cudaEventDestroy(t0);
        cudaEventDestroy(t1);
    }
    // DtoH
    {
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0);
        cudaEventCreate(&t1);
        cudaEventRecord(t0, 0);
        cudaMemcpy(hr_OutputImage, deviceOutputImage, sizeof(float) * M * M, cudaMemcpyDeviceToHost);
        cudaEventRecord(t1, 0);
        cudaEventSynchronize(t1);
        cudaEventElapsedTime(&dtoh_ms, t0, t1);
        cudaEventDestroy(t0);
        cudaEventDestroy(t1);
    }

    // Store kernel_mean into GPUelapsed for backward-compatible prints
    float GPUelapsed = (float)kernel_mean;
    // Ensure host sees latest output
    cudaMemcpy(hr_OutputImage, deviceOutputImage, sizeof(float) * M * M, cudaMemcpyDeviceToHost);
    verifyResults(hr_OutputImage, h_OutputImage);
    
    
    /************************** Launch the convolution WITHOUT using constant memory kernel ******************************/
    const int ITERS2 = 10;
    // Warm-up
    convolution_global<<<gridDim, blockDim>>>(deviceInputImage, deviceOutputImage, device_filter);
    cudaDeviceSynchronize();
    float kernel_ms_g[ITERS2];
    for (int it = 0; it < ITERS2; ++it) {
        cudaEvent_t kstart, kstop;
        cudaEventCreate(&kstart);
        cudaEventCreate(&kstop);
        cudaEventRecord(kstart, 0);
        convolution_global<<<gridDim, blockDim>>>(deviceInputImage, deviceOutputImage, device_filter);
        cudaEventRecord(kstop, 0);
        cudaEventSynchronize(kstop);
        cudaEventElapsedTime(&kernel_ms_g[it], kstart, kstop);
        cudaEventDestroy(kstart);
        cudaEventDestroy(kstop);
    }
    double kernel_sum_g = 0.0;
    for (int i = 0; i < ITERS2; ++i) kernel_sum_g += kernel_ms_g[i];
    double kernel_mean_g = kernel_sum_g / ITERS2;
    float GPUelapsed1 = (float)kernel_mean_g;
    // measure HtoD and DtoH for global version as well (reuse buffers)
    float htod_ms_g = 0.0f, dtoh_ms_g = 0.0f;
    {
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0);
        cudaEventCreate(&t1);
        cudaEventRecord(t0, 0);
        cudaMemcpy(deviceInputImage, h_InputImage, sizeof(float) * M * M, cudaMemcpyHostToDevice);
        cudaEventRecord(t1, 0);
        cudaEventSynchronize(t1);
        cudaEventElapsedTime(&htod_ms_g, t0, t1);
        cudaEventDestroy(t0);
        cudaEventDestroy(t1);
    }
    {
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0);
        cudaEventCreate(&t1);
        cudaEventRecord(t0, 0);
        cudaMemcpy(hr_OutputImage, deviceOutputImage, sizeof(float) * M * M, cudaMemcpyDeviceToHost);
        cudaEventRecord(t1, 0);
        cudaEventSynchronize(t1);
        cudaEventElapsedTime(&dtoh_ms_g, t0, t1);
        cudaEventDestroy(t0);
        cudaEventDestroy(t1);
    }
    printf("\n Done!");
    verifyResults(hr_OutputImage, h_OutputImage);

    // Compute basic operation count: each output pixel does FILTER_SIZE*FILTER_SIZE multiply-adds
    double ops_per_pixel = (double)FILTER_SIZE * (double)FILTER_SIZE * 2.0; // multiply + add
    double total_ops = ops_per_pixel * (double)M * (double)M;
    double gflops_const = (total_ops / 1e9) / (kernel_mean / 1000.0);
    double gflops_global = (total_ops / 1e9) / (kernel_mean_g / 1000.0);

    printf("\n Detailed timings:\n");
    printf(" Kernel (const) mean ms over %d runs = %0.6f ms\n", ITERS, kernel_mean);
    printf(" Kernel (global) mean ms over %d runs = %0.6f ms\n", ITERS2, kernel_mean_g);
    printf(" HtoD (const) ms = %0.6f ms, DtoH (const) ms = %0.6f ms\n", htod_ms, dtoh_ms);
    printf(" HtoD (global) ms = %0.6f ms, DtoH (global) ms = %0.6f ms\n", htod_ms_g, dtoh_ms_g);
    printf(" GFLOPS (const kernel) = %0.2f GFLOPS\n", gflops_const);
    printf(" GFLOPS (global kernel) = %0.2f GFLOPS\n", gflops_global);
    
    
    
    printf("\n *****************************************************************************\n");
    printf("\n use of constant memory to perform a 2D convolution operation on an input image ");
    printf("\n Image Size = %d * %d  # threads = %d",M,M,gridDim.x*gridDim.y*blockDim.x*blockDim.y);
    printf("\n Elapsed Time on CPU is %0.10f ms",CPUtime_taken*1000);
    printf("\n Elapsed Time on GPU with constant memory is %0.10f ms",GPUelapsed);
    printf("\n Elapsed Time on GPU WITHOUT constant memory is %0.10f ms",GPUelapsed1);
    printf("\n Speedup with constant memory is %0.10f ms",(CPUtime_taken*1000)/GPUelapsed);
    printf("\n Speedup WITHOUT constant memory is %0.10f ms",(CPUtime_taken*1000)/GPUelapsed1);
    
    
    
    printf("\n *****************************************************************************\n");
     err = cudaGetLastError();

        if (err != cudaSuccess)
        {
            fprintf(stderr, "Failed to launch convolutional kernel (error code %s)!\n", cudaGetErrorString(err));
            exit(EXIT_FAILURE);
        }
    /************************** Copy the result back to the host ******************************/
    
    
    
    /*printf("Output Image:\n");
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < M; ++j) {
            printf("%f ",h_OutputImage[i*M+j]);
        }
        printf("\n");
    }*/

    // Free device memory
    cudaFree(deviceInputImage);
    cudaFree(deviceOutputImage);

    return 0;
}
