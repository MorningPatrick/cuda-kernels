#include "reduce.cuh"
#include <cmath>
#include <iostream>
#include <vector>

int main() {
    // 1 << 24 = 16,777,216 (256 的整数倍，且在 FP32 精确整数表示范围内)
    const int n = 1 << 24;
    std::vector<float> h_input(n, 1.0f);

    // 运行 GPU 规约
    float gpuSum = launch_reduce_v0(h_input.data(), n);

    // CPU 参考值
    float cpuSum = static_cast<float>(n);

    std::cout << "CPU Sum: " << cpuSum << "\n";
    std::cout << "GPU Sum: " << gpuSum << "\n";

    if (std::fabs(gpuSum - cpuSum) < 1e-3f) {
        std::cout << "Result Check: PASSED!" << std::endl;
        return 0;
    } else {
        std::cerr << "Result Check: FAILED!" << std::endl;
        return 1;
    }
}