# 顶层 CMake: 25 个 (21 参数, M7 拆 5 子) μbench, KernelLaunch 直调模式
#
# 编法对齐官方样例 (ascend/samples .../3_add_kernellaunch/AddKernelInvocationNeo):
#   - device 侧 kernel (benchmarks/*/*_kernel.cpp, 含 __global__ __aicore__ + xxx_do 包装)
#     交给 CANN 自带 cmake helper ascendc_library() 编进一个 .so —— 它内部才会进 AICORE 模式。
#     (手搓 ccec + --cce-aicore-arch 会被忽略、退化成 host 编译, 报 __gm__ unknown, 此路不通。)
#   - host 侧 main (benchmarks/*/*_host.cpp) 用普通 g++ 编, 通过 extern 的 xxx_do(...) 调 kernel,
#     不写 <<<>>>; 链接 kernel .so + host_intf_pub。
#
# 用法 (见 scripts/build.sh):
#   cmake -B build -DRUN_MODE=npu -DSOC_VERSION=Ascend910B3 -DASCEND_CANN_PACKAGE_PATH=$ASCEND_HOME_PATH
#   cmake --build build -j
#   (在 310P 上验证管道时 -DSOC_VERSION=Ascend310P3)

cmake_minimum_required(VERSION 3.16)
project(ascend_mubench LANGUAGES CXX)

set(RUN_MODE "npu" CACHE STRING "cpu/sim/npu")
set(SOC_VERSION "Ascend910B3" CACHE STRING "system on chip type")
set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest"
    CACHE STRING "ASCEND CANN package installation directory")

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Release/Debug" FORCE)
endif()

# ---- ascendc_kernel_cmake helper (提供 ascendc_library / host_intf_pub) ----
if(EXISTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)
    set(ASCENDC_CMAKE_DIR ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)
elseif(EXISTS ${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake)
    set(ASCENDC_CMAKE_DIR ${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake)
else()
    message(FATAL_ERROR "ascendc_kernel_cmake 不存在, 请检查 CANN 是否安装在 ${ASCEND_CANN_PACKAGE_PATH}")
endif()
include(${ASCENDC_CMAKE_DIR}/ascendc.cmake)

# ---- cube C1-C5 + M5 用 Fixpipe/PIPE_FIX, 是 910B(dav_c220) 的 API; 在 310P(dav_m200) 上编不过 ----
#      故 SOC 含 "310P" 时跳过这 6 个(其余 19 个验证编法+管道); SOC=910B 则全编 25 个(含 cube)。
set(_FIXPIPE_SKIP OFF)
string(FIND "${SOC_VERSION}" "310P" _soc_is_310p)
if(NOT _soc_is_310p EQUAL -1)
    set(_FIXPIPE_SKIP ON)
    message(STATUS "SOC=${SOC_VERSION} (dav_m200): 跳过 cube C1-C5 + M5 (910B/Fixpipe 专属), 仅编 19 个 bench")
endif()

# ---- 所有 device kernel → 一个 shared lib (ascendc_library 自动按 SOC 编 AIC/AIV) ----
file(GLOB KERNEL_FILES ${CMAKE_SOURCE_DIR}/benchmarks/*/*_kernel.cpp)
if(_FIXPIPE_SKIP)
    list(FILTER KERNEL_FILES EXCLUDE REGEX "/(c[1-5]_|m5_l0c_bw)")
endif()
ascendc_library(mubench_kernels SHARED ${KERNEL_FILES})

# ---- 每个 bench: host main → 可执行, 链 kernel lib + host_intf_pub + runner ----
function(add_mubench exe_name host_src)
    add_executable(${exe_name}
        ${CMAKE_SOURCE_DIR}/${host_src}
        ${CMAKE_SOURCE_DIR}/common/runner.cpp)
    target_compile_options(${exe_name} PRIVATE
        -O2 -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=0 -Wall)
    target_include_directories(${exe_name} PRIVATE
        ${CMAKE_SOURCE_DIR}/common
        ${ASCEND_CANN_PACKAGE_PATH}/include)
    target_link_directories(${exe_name} PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
    target_link_libraries(${exe_name} PRIVATE
        mubench_kernels
        $<$<OR:$<STREQUAL:${RUN_MODE},npu>,$<STREQUAL:${RUN_MODE},sim>>:host_intf_pub>
        ascendcl)
    set_target_properties(${exe_name} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
endfunction()

# ---- Timer probe (诊断: GetSystemCycle 是否走表, 两卡都编/都跑) ----
add_mubench(ubench_timer_probe             benchmarks/probe/timer_probe_host.cpp)

# ---- Scalar (S1-S3) ----
add_mubench(ubench_s1_scalar_add_lat       benchmarks/scalar/s1_scalar_add_lat_host.cpp)
add_mubench(ubench_s2_scalar_throughput    benchmarks/scalar/s2_scalar_throughput_host.cpp)
add_mubench(ubench_s3_scalar_loadstore_lat benchmarks/scalar/s3_scalar_loadstore_lat_host.cpp)

# ---- Vector (V1-V5) ----
add_mubench(ubench_v1_vec_fp32_add_lat     benchmarks/vector/v1_vec_fp32_add_lat_host.cpp)
add_mubench(ubench_v2_vec_fp32_mul_lat     benchmarks/vector/v2_vec_fp32_mul_lat_host.cpp)
add_mubench(ubench_v3_vec_throughput       benchmarks/vector/v3_vec_throughput_host.cpp)
add_mubench(ubench_v4_vec_pipeline_depth   benchmarks/vector/v4_vec_pipeline_depth_host.cpp)
add_mubench(ubench_v5_vec_reg_lat          benchmarks/vector/v5_vec_reg_lat_host.cpp)

# ---- Cube (C1-C5)  ＊910B 专属, SOC=310P 时跳过＊ ----
if(NOT _FIXPIPE_SKIP)
    add_mubench(ubench_c1_cube_tile_lat        benchmarks/cube/c1_cube_tile_lat_host.cpp)
    add_mubench(ubench_c2_cube_throughput      benchmarks/cube/c2_cube_throughput_host.cpp)
    add_mubench(ubench_c3_cube_pipeline_depth  benchmarks/cube/c3_cube_pipeline_depth_host.cpp)
    add_mubench(ubench_c4_l0_lat               benchmarks/cube/c4_l0_lat_host.cpp)
    add_mubench(ubench_c5_cube_scaling         benchmarks/cube/c5_cube_scaling_host.cpp)
endif()

# ---- MTE (M1-M6, M8) ----
add_mubench(ubench_m1_l1_read_bw           benchmarks/mte/m1_l1_read_bw_host.cpp)
add_mubench(ubench_m2_l1_write_bw          benchmarks/mte/m2_l1_write_bw_host.cpp)
add_mubench(ubench_m3_l0a_bw               benchmarks/mte/m3_l0a_bw_host.cpp)
add_mubench(ubench_m4_l0b_bw               benchmarks/mte/m4_l0b_bw_host.cpp)
if(NOT _FIXPIPE_SKIP)   # M5 用 Fixpipe, 910B 专属
    add_mubench(ubench_m5_l0c_bw           benchmarks/mte/m5_l0c_bw_host.cpp)
endif()
add_mubench(ubench_m6_hbm_lat              benchmarks/mte/m6_hbm_lat_host.cpp)
add_mubench(ubench_m8_dma_startup          benchmarks/mte/m8_dma_startup_host.cpp)

# ---- M7 (容量探测, 拆 5 子) ----
add_mubench(ubench_m7_ub_capacity          benchmarks/mte/m7_ub_capacity_host.cpp)
add_mubench(ubench_m7_l1_capacity          benchmarks/mte/m7_l1_capacity_host.cpp)
add_mubench(ubench_m7_l0a_capacity         benchmarks/mte/m7_l0a_capacity_host.cpp)
add_mubench(ubench_m7_l0b_capacity         benchmarks/mte/m7_l0b_capacity_host.cpp)
add_mubench(ubench_m7_l0c_capacity         benchmarks/mte/m7_l0c_capacity_host.cpp)
