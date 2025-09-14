/*
   Program name: 3_BlellochScanSingleBlock.cu
    Author name: Dr. Nileshchandra Pikle
           Email: nilesh.pikle@gmail.com
  Contact Number: 7276834418
         Webpage: https://piklenileshchandra.wixsite.com/personal

    Purpose: To perform Prefix sum using single block - Blelloch Algorithm

    Description: Prefix sum is computed for the array size maximum 1024.
                 This program works for only one thread block
                 This is a work efficient approach
                 The algorithm performs O(k * n) addition operations
*/
#include<stdio.h>
#include<time.h>
#include<math.h>
#define N 1024

void initialize(int *input, int val){
    for(int i = 0; i < N; i++)
    {
        input[i] = val;
    }
}

void serialScan(int *in, int *out)
{
    out[0] = 0;
    for(int i = 1; i < N; i++)
    {
        out[i] = out[i-1] + in[i-1];
    }
}

void printResult(int *array)
{
    for(int i = 0; i < N; i++)
    {
        printf("\n a[%d] = %d",i, array[i]);
    }
}
int checkResult(int *array)
{
    for(int i = 0; i < N; i++)
    {
        if(array[i] != i)
        {
            return 0;
        }
    }
    return 1;
}

__global__ void upSweep(int *g_idata, int *g_odata)
{
    extern __shared__ float temp[];  // allocated on invocation 
    int thid = threadIdx.x; int offset = 1;
    temp[2*thid] = g_idata[2*thid]; // load input into shared memory 
    temp[2*thid+1] = g_idata[2*thid+1]; 
    for (int d = N>>1; d > 0; d >>= 1) // build sum in place up the tree 
    { 
        __syncthreads();    
         if (thid < d)    
         {
            int ai = offset*(2*thid+1)-1;     
            int bi = offset*(2*thid+2)-1;  
             temp[bi] += temp[ai];    
        }    
        offset *= 2; 
    }
    if (thid == 0) 
    { 
        temp[N - 1] = 0; 
    } // clear the last element
    for (int d = 1; d < N; d *= 2) // traverse down tree & build scan 
    {      
        offset >>= 1;      
        __syncthreads();      
        if (thid < d)      
        {    
            int ai = offset*(2*thid+1)-1;     
            int bi = offset*(2*thid+2)-1; 
            float t = temp[ai]; 
            temp[ai] = temp[bi]; 
            temp[bi] += t;       
        } 
    }  
    __syncthreads();
    g_odata[2*thid] = temp[2*thid]; // write results to device memory      
    g_odata[2*thid+1] = temp[2*thid+1];  
}
void partialScan(int *partial, int size)
{
    for(int i = 1; i < size; i++)
    {
        partial[i] += partial[i-1];
    }
}
int main(){

    int *inputArray = (int *)malloc(N*sizeof(int));
    if(!inputArray)
    {
        printf("\n Error while allocating memory to inputArray!");
    }

    int *outputArray = (int *)malloc(N*sizeof(int));
    if(!outputArray)
    {
        printf("\n Error while allocating memory to inputArray!");
    }
    initialize(inputArray, 1);
    initialize(outputArray, 0);
    clock_t begin =  clock();
    serialScan(inputArray,outputArray);
    clock_t end =  clock();
    double CPUtime_taken = (double)(end - begin)/CLOCKS_PER_SEC;
    //printResult(outputArray);
    int flag = checkResult(outputArray);
    if(flag == 0)
    {
        printf("\n Sequential results are not matching!");
    }else{
        printf("\n Sequential execution Successful!");
    }
    initialize(outputArray, 0);
    int *d_input, *d_output;
    

    cudaMalloc((void **)&d_input, N*sizeof(int));
    cudaMalloc((void **)&d_output, N*sizeof(int));

    cudaMemcpy(d_input,inputArray,N*sizeof(int),cudaMemcpyHostToDevice);      

    float GPUelapsed = 0.0;  // To store final kernel execution time
    cudaEvent_t start, stop; // Variables to record start and stop of kernel
    cudaEventCreate(&start); // Event create start
    cudaEventCreate(&stop);  // Event create stop

    cudaEventRecord(start, 0); // Record time at start variables

    upSweep<<<1, N/2, N*sizeof(int)>>>(d_input, d_output);
       
    cudaDeviceSynchronize();
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&GPUelapsed, start, stop);

    cudaEventDestroy(start); // Event destroy start
    cudaEventDestroy(stop);  // Event destroy stop

    cudaMemcpy(outputArray,d_output,N*sizeof(int),cudaMemcpyDeviceToHost);
    //printResult(outputArray);
    int flag1 = checkResult(outputArray);
    if(flag1 == 0)
    {
        printf("\n Parallel results are not matching!");
    }else{
        printf("\n Parallel execution Successful!");
    }
    printf("\n *****************************************************************************\n");
    printf("\n Parallel Prefix Sum using Blelloch Scan using one block");
    printf("\n Array size = %d   # threads = %d  #blocks = %d",N,(N/2),1);
    printf("\n Elapsed Time on CPU is %f ms", CPUtime_taken*1000);
    printf("\n Elapsed Time on GPU is %0.10f ms",GPUelapsed);
    printf("\n Speedup = (CPU time)/(GPU time) = %f", (CPUtime_taken*1000)/GPUelapsed);
    printf("\n *****************************************************************************\n");
}