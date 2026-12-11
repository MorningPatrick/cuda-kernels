cmake_minimum_required(VERSION 3.18)
project(reduce_demo LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# 默认按 RTX 3090 (sm_86) 编译，可在命令行通过 -DCMAKE_CUDA_ARCHITECTURES=... 覆盖
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

add_executable(reduce_demo
    main.cpp
    reduce_v0.cu
)
target_compile_options(reduce_demo PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
)