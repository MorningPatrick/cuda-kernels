#pragma once

// 对外暴露的接口：输入主机端数组 h_input 和长度 n，返回归约总和
float launch_reduce_v0(const float* h_input, int n);