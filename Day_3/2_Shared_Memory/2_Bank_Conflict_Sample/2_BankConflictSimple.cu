/*
   Program name: 2_BankConflictSimple.cu
    Author name: Dr. Nileshchandra Pikle
           Email: nilesh.pikle@gmail.com
  Contact Number: 7276834418   
         Webpage: https://piklenileshchandra.wixsite.com/personal

        Purpose: To demonstrate concept of shared memory bank conflict
	         
    Description: Two kernel are created rowMajorAccess() & columnMajorAccess()
	             Check bank size - It can be of 4 byte or 8 byte width
	             Row-major access has no bank conflicts as threads in a warp (consider threads fastest changing dimension) access different bank
				 tile[threadIdx.y][threadIdx.x] = input[y * width + x]; 
	             Column-major access has bank conflicts as threads in a warp (consider threads fastest changing dimension) access same bank
				 tile[threadIdx.y][threadIdx.x] = input[y * width + x];
				  
*/

#include <stdio.h>
#include <cuda_runtime.h>

#define TILE_DIM 32  // Tile dimension (must be a power of 2)
#define SIZE 1024  // Total matrix size (must be a multiple of TILE_DIM)

__global__ void rowMajorAccess(float *input, float *output, int width) {
    __shared__ float tile[TILE_DIM][TILE_DIM];
    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;

    if (x < width && y < width) {
        tile[threadIdx.y][threadIdx.x] = input[y * width + x];
        __syncthreads();

        // Row-major access (no bank conflict)
        output[y * width + x] = tile[threadIdx.y][threadIdx.x];
    }
}

__global__ void columnMajorAccess(float *input, float *output, int width) {
    __shared__ float tile[TILE_DIM][TILE_DIM];
    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;

    if (x < width && y < width) {
        tile[threadIdx.y][threadIdx.x] = input[y * width + x];
        __syncthreads();

        // Column-major access (bank conflict)
        output[y * width + x] = tile[threadIdx.x][threadIdx.y];
    }
}

void initializeMatrix(float *matrix, int size) {
    for (int i = 0; i < size * size; i++) {
        matrix[i] = (float)(rand() % 100);
    }
}

void printMatrix(float *matrix, int size) {
    for (int i = 0; i < size; i++) {
        for (int j = 0; j < size; j++) {
            printf("%2.0f ", matrix[i * size + j]);
        }
        printf("\n");
    }
}

int main() {
    int size = SIZE;
    int mem_size = size * size * sizeof(float);

    float *h_input = (float *)malloc(mem_size);
    float *h_output = (float *)malloc(mem_size);

    initializeMatrix(h_input, size);

    float *d_input, *d_output;
    cudaMalloc((void **)&d_input, mem_size);
    cudaMalloc((void **)&d_output, mem_size);

    cudaMemcpy(d_input, h_input, mem_size, cudaMemcpyHostToDevice);

    dim3 dimBlock(TILE_DIM, TILE_DIM);
    dim3 dimGrid(size / TILE_DIM, size / TILE_DIM);

    printf("Performing row-major access...\n");
    float GPUelapsed = 0.0;  // To store final kernel execution time 
    cudaEvent_t start, stop; // Variables to record start and stop of kernel
    cudaEventCreate(&start); // Event create start
    cudaEventCreate(&stop);  // Event create stop

    cudaEventRecord(start, 0);
    rowMajorAccess<<<dimGrid, dimBlock>>>(d_input, d_output, size); // Conflict Free
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&GPUelapsed, start, stop);

    cudaEventDestroy(start); // Event destroy start
    cudaEventDestroy(stop);  // Event destroy stop
    printf("\n Elapsed Time on GPU for Row Major Access is %0.10f ms",GPUelapsed);
    cudaMemcpy(h_output, d_output, mem_size, cudaMemcpyDeviceToHost);
    // Uncomment to print the matrix (for debugging)
    // printMatrix(h_output, size);

    printf("Performing column-major access...\n");
    float GPUelapsed1 = 0.0;  // To store final kernel execution time 
    cudaEvent_t start1, stop1; // Variables to record start and stop of kernel
    cudaEventCreate(&start1); // Event create start
    cudaEventCreate(&stop1);  // Event create stop

    cudaEventRecord(start1, 0);
    columnMajorAccess<<<dimGrid, dimBlock>>>(d_input, d_output, size);
    // record the stop event for the second kernel (use stop1)
    cudaEventRecord(stop1, 0);
    // synchronize on stop1 to ensure kernel completed
    cudaEventSynchronize(stop1);
    // check for kernel launch errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error after columnMajorAccess kernel: %s\n", cudaGetErrorString(err));
    }
    cudaEventElapsedTime(&GPUelapsed1, start1, stop1);

    cudaEventDestroy(start1); // Event destroy start
    cudaEventDestroy(stop1);  // Event destroy stop
    printf("\n Elapsed Time on GPU for Column Major Access is %0.10f ms",GPUelapsed1);
    
    cudaMemcpy(h_output, d_output, mem_size, cudaMemcpyDeviceToHost);
    // Uncomment to print the matrix (for debugging)
    // printMatrix(h_output, size);

    free(h_input);
    free(h_output);
    cudaFree(d_input);
    cudaFree(d_output);

    return 0;
}
