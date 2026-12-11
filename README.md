# cuda-kernels

手写 CUDA 算子优化记录与性能剖析（测试平台：NVIDIA RTX 3090, `sm_86`, 理论显存带宽 936 GB/s）。

## 01. Parallel Reduction (`N = 1 << 24`, FP32)

| 版本 | 核心优化策略 | 平均耗时 (ms) | 有效带宽 (GB/s) | 带宽利用率 |
| :--- | :--- | :---: | :---: | :---: |
| `v0_naive` | 交错寻址基准 (Baseline) | 0.373 | 179.90 | 19.2% |
| `v1_strided` | 跨步索引消除 Warp Divergence | - | - | - |
| `v2_sequential` | 顺序寻址消除 Shared Memory Bank Conflict | - | - | - |
| `v3_first_add` | 加载阶段相加减少空闲线程 | - | - | - |
| `v4_unroll_warp` | 展开最后一个 Warp 省去块级同步 | - | - | - |
| `v5_unroll_all` | 模板编译期完全循环展开 | - | - | - |
| `v6_warp_shuffle` | 两级 `__shfl_down_sync` + `float4` 向量化 | - | - | - |
