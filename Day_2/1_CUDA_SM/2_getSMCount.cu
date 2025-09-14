#include <stdio.h>
#include <cuda_runtime.h>

int main() {
    cudaDeviceProp prop;
    int count;

    // Get the number of CUDA-capable devices
    cudaGetDeviceCount(&count);

    for (int i = 0; i < count; i++) {
        // Get properties of the ith device
        cudaGetDeviceProperties(&prop, i);

        // Print the number of streaming multiprocessors
        printf("Device %d has %d Streaming Multiprocessors.\n", i, prop.multiProcessorCount);
    }

    return 0;
}
