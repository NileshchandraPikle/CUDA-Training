/*
   Program name: 1_GetSHMConfig.cu
    Author name: Dr. Nileshchandra Pikle
           Email: nilesh.pikle@gmail.com
  Contact Number: 7276834418 
    
    Purpose: Program to read shared memory configuration

    Description: cudaDeviceGetAttribute() function is used to fetch the device properties. 
                 cudaDevAttrMaxSharedMemoryPerBlock - Gives maximum permissible shared memory allocation per block
				 cudaDevAttrMaxSharedMemoryPerMultiprocessor - Gives maximum available shared memory allocation per SM
				 cudaDeviceGetSharedMemConfig() - Function to get specifics about the shared memory
                 cudaSharedMemBankSizeEightByte - Indicates shared memory bank is of size 8 bytes	
				 cudaSharedMemBankSizeFourByte  - Indicates shared memory bank is of size 4 bytes				 
*/   

#include <stdio.h>
#include <cuda_runtime.h>

void checkCudaError(cudaError_t err, const char* func, const char* file, int line) {
    if (err != cudaSuccess) {
        printf("CUDA Runtime Error at: %s:%d\n", file, line);
        printf("%s %s\n", cudaGetErrorString(err), func);
        exit(1);
    }
}

#define CHECK_CUDA_ERROR(val) checkCudaError((val), #val, __FILE__, __LINE__)

int main() {
    int device;
    CHECK_CUDA_ERROR(cudaGetDevice(&device));

    int sharedMemPerBlock;
    CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&sharedMemPerBlock, cudaDevAttrMaxSharedMemoryPerBlock, device));
    printf("Maximum shared memory per block: %d bytes\n", sharedMemPerBlock);

    int sharedMemPerMultiprocessor;
    CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&sharedMemPerMultiprocessor, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device));
    printf("Maximum shared memory per multiprocessor: %d bytes\n", sharedMemPerMultiprocessor);

    cudaSharedMemConfig pConfig;
    CHECK_CUDA_ERROR(cudaDeviceGetSharedMemConfig(&pConfig));
    printf("Shared memory configuration (bank size): ");
    if (pConfig == cudaSharedMemBankSizeFourByte) {
        printf("4 bytes\n");
    } else if (pConfig == cudaSharedMemBankSizeEightByte) {
        printf("8 bytes\n");
    } else {
        printf("Unknown\n");
    }

    return 0;
}
