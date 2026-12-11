#include "reduce.cuh"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = call;                                                \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA Error at %s:%d - %s\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(err));                                  \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

__global__ void reduce_v0(float *input, float *output) {
    extern __shared__ float sdata[];
    unsigned int i = threadIdx.x + blockDim.x * blockIdx.x;
    unsigned int tid = threadIdx.x;
    sdata[tid] = input[i];

    __syncthreads();

    for (unsigned int s = 1; s < blockDim.x; s *= 2) {
        
        if (tid % (2*s)) {
            sdata[index] += sdata[index + s];
        }
        __syncthreads();
    }
    if (tid == 0) output[blockIdx.x] = sdata[tid];
}

//消除warp divergence : 给线程号做一个映射，尽量让连续的线程工作
__global__ void reduce_v1(float *input, float *output){
    extern __shared__ float sdata[];
    // 先搬数据
    unsigned int tid = threadIdx.x;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    sdata[tid] = input[gid];
    __syncthreads();

    // 然后做规约运算，这里要尽量让连续的线程号对应的线程工作
    for(unsigned int s = 1; s<blockDim.x; s*=2){
        unsigned int index = tid * 2 * s;
        if(index < blcokDim.x){
            sdata[index] += sdata[index+s];
        }
        __syncthreads();
    }
    if(tid == 0) output[blockIdx.x] = sdata[tid];
}

//消除bank conflict : 尽量让同一线程访问的数据地址是连续的，不要跳着访问
__global__ void reduce_v2(float *input, float *output){
    extern __shared__ float sdata[];
    // 先搬数据
    unsigned int tid = threadIdx.x;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    sdata[tid] = input[gid];
    __syncthreads();
    for(unsigned int s = blockDim.x/2; s > 0; s >>= 1){
        if(tid < s){
            sdata[tid] +=  sdata[tid+s];
        }
        __syncthreads();
    }
    if(tid == 0) output[blockIdx.x] = sdata[tid];
}

//解决Idle线程：让一个线程负责两个数
__global__ void reduce_v3(float *input, float *output){
    unsigned int tid = threadIdx.x;
    unsigned int i   = blockIdx.x * (blockDim.x * 2) + threadIdx.x;
    sdata[tid] = input[i] + input[i + blockDim.x];
    __syncthreads();

    for(unsigned int s = blockDim.x/2; s > 0; s >>= 1){
        if(tid < s){
            sdata[tid] +=  sdata[tid+s];
        }
        __syncthreads();
    }
    }
    if(tid == 0) output[blockIdx.x] = sdata[tid];
}
//展开最后一个warp: 当s进入到32的时候，这是32个工作线程都是同一个warp中的了，不需要在进行手动同步了
__device__ void warpReduce(volatile float *sdata, unsigned int tid){
    float v = sdata[tid];
    v += sdata[tid + 32]; __syncwarp(); sdata[tid] = v; __syncwarp();
    v += sdata[tid + 16]; __syncwarp(); sdata[tid] = v; __syncwarp();
    v += sdata[tid + 8];  __syncwarp(); sdata[tid] = v; __syncwarp();
    v += sdata[tid + 4];  __syncwarp(); sdata[tid] = v; __syncwarp();
    v += sdata[tid + 2];  __syncwarp(); sdata[tid] = v; __syncwarp();
    v += sdata[tid + 1];  __syncwarp(); sdata[tid] = v;
}

__global__ void reduce_v4(float *input, float *output){
    unsigned int tid = threadIdx.x;
    unsigned int i   = blockIdx.x * (blockDim.x * 2) + threadIdx.x;
    sdata[tid] = input[i] + input[i + blockDim.x];
    __syncthreads();
    for(unsigned int s = blockDim.x/2; s > 32; s >>= 1){
        if(tid < s){
            sdata[tid] +=  sdata[tid+s];
        }
        __syncthreads();
    }
    if(tid < 32) warpReduce(sdata, tid);
    if(tid == 0) output[blockIdx.x] = sdata[tid];
}


// Host 端封装函数：显存管理 + 启动 Kernel + 测速
float launch_reduce_v0(const float* h_input, int n) {
    const int blockSize = 256;
    const int gridSize  = n / blockSize; // 注意：你的核函数未做越界判断，这里要求 n 是 blockSize 的整数倍
    size_t inBytes  = static_cast<size_t>(n) * sizeof(float);
    size_t outBytes = static_cast<size_t>(gridSize) * sizeof(float);
    size_t smemSize = blockSize * sizeof(float); // 动态共享内存大小（单位：字节）

    float *d_input = nullptr, *d_output = nullptr;
    CUDA_CHECK(cudaMalloc(&d_input, inBytes));
    CUDA_CHECK(cudaMalloc(&d_output, outBytes));
    CUDA_CHECK(cudaMemcpy(d_input, h_input, inBytes, cudaMemcpyHostToDevice));

    // 1. 预热 1 次，避开首次启动冷启动开销
    reduce_v0<<<gridSize, blockSize, smemSize>>>(d_input, d_output);
    CUDA_CHECK(cudaDeviceSynchronize());

    // 2. 使用 cudaEvent 精确测速（跑 10 次取平均）
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    const int repeat = 10;
    CUDA_CHECK(cudaEventRecord(start));
    for (int r = 0; r < repeat; ++r) {
        reduce_v0<<<gridSize, blockSize, smemSize>>>(d_input, d_output);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float totalMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&totalMs, start, stop));
    float avgMs = totalMs / repeat;

    // 计算有效显存带宽 (GB/s)
    double bwGBs = (static_cast<double>(inBytes) / (avgMs / 1000.0)) / 1e9;
    printf("[reduce_v0] Avg Time: %.3f ms | Effective Bandwidth: %.2f GB/s\n", avgMs, bwGBs);

    // 3. 将每个 Block 的局部和拷回 CPU，汇总成最终 1 个数
    std::vector<float> h_partial(gridSize);
    CUDA_CHECK(cudaMemcpy(h_partial.data(), d_output, outBytes, cudaMemcpyDeviceToHost));

    double finalSum = 0.0;
    for (int i = 0; i < gridSize; ++i) {
        finalSum += h_partial[i];
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));

    return static_cast<float>(finalSum);
}