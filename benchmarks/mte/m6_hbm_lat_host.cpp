// M6 - DDR / HBM 访存延迟 —— host 侧: 准备数据 / launch / 取回 / 落 CSV
// (用普通 g++ 编, 不含任何 device intrinsic; 通过 m6_do 调 kernel, 不直接写 <<<>>>)
//
// 输出: results/raw/m6_hbm_lat.csv 列 stride_halfs, cycle_total, baseline

#include "../../common/runner.h"
#include <cstdio>
#include <cstdint>
#include <vector>

// kernel 的 launch 包装 (定义在 m6_hbm_lat_kernel.cpp, 经 ascendc_library 编进 .so)
extern void m6_do(uint32_t blockDim, void* stream, uint8_t* srcGm,
                  uint8_t* cyclesOut, uint8_t* baseOut, uint8_t* sinkOut,
                  uint32_t numSamples, uint32_t stride, uint32_t gmHalfs);

namespace {
constexpr uint32_t CHAIN_LEN = 1024;   // 仅用于日志显示 / GM 预算, 与 kernel 内 M6_CHAIN_LEN 同值
}

int main(int argc, char** argv) {
    using namespace mubench;
    const uint32_t numSamples = 64;
    const std::string outDir = argc > 1 ? argv[1] : "results/raw";

    RunnerInit();
    void* stream = CreateStream();

    // stride 单位是 half (2B), 即 STRIDE_BYTES / 2
    // 4KB=2048, 8KB=4096, 16KB=8192, 64KB=32768, 256KB=131072, 512KB=262144
    // 加 512KB 档让 gmHalfs ≈ 537MB > 2× L2 (=384 MB, 因 910B L2 ≈ 192 MB);
    //      random walk window = addrCap × stride ≈ gmHalfs ≈ 537MB ≫ L2 192MB
    const uint32_t strides[] = {2048, 4096, 8192, 32768, 131072, 262144};
    const uint32_t numStrides = sizeof(strides) / sizeof(uint32_t);

    // 给最大 stride 留够 GM: max_stride * CHAIN_LEN + COPY_HALF
    const uint32_t maxStride = strides[numStrides - 1];
    const uint32_t gmHalfs   = maxStride * (CHAIN_LEN + 2);
    const size_t   gmBytes   = (size_t)gmHalfs * sizeof(uint16_t);

    void* devSrc = AllocDevice(gmBytes);
    void* devCycles = AllocDevice(sizeof(uint64_t) * numSamples);
    void* devBase   = AllocDevice(sizeof(uint64_t) * numSamples);
    void* devSink   = AllocDevice(sizeof(uint16_t) * numSamples);
    void* hCycles   = AllocHost(sizeof(uint64_t) * numSamples);
    void* hBase     = AllocHost(sizeof(uint64_t) * numSamples);

    void* hSrc = AllocHost(gmBytes);
    uint16_t* pS = (uint16_t*)hSrc;
    for (uint32_t i = 0; i < gmHalfs; i++) pS[i] = (uint16_t)(0x3C00 + (i & 0x3F));
    MemcpyH2D(devSrc, hSrc, gmBytes);

    std::vector<uint64_t> colStride, colCycle, colBase;
    for (uint32_t si = 0; si < numStrides; si++) {
        uint32_t stride = strides[si];
        m6_do(1, stream, (uint8_t*)devSrc,
              (uint8_t*)devCycles, (uint8_t*)devBase, (uint8_t*)devSink,
              numSamples, stride, gmHalfs);
        SyncStream(stream);

        MemcpyD2H(hCycles, devCycles, sizeof(uint64_t) * numSamples);
        MemcpyD2H(hBase,   devBase,   sizeof(uint64_t) * numSamples);
        uint64_t* pc = (uint64_t*)hCycles;
        uint64_t* pb = (uint64_t*)hBase;
        for (uint32_t s = 0; s < numSamples; s++) {
            colStride.push_back(stride);
            colCycle.push_back(pc[s]);
            colBase.push_back(pb[s]);
        }
        fprintf(stderr, "[M6] stride=%uhalf done\n", stride);
    }

    DumpCSV(outDir + "/m6_hbm_lat.csv",
            {"stride_halfs", "cycle_total", "baseline"},
            {colStride, colCycle, colBase});

    FreeHost(hCycles); FreeHost(hBase); FreeHost(hSrc);
    FreeDevice(devSrc); FreeDevice(devCycles); FreeDevice(devBase); FreeDevice(devSink);
    DestroyStream(stream);
    RunnerFinalize();

    fprintf(stderr, "[M6] %u strides × %u samples chain=%u → %s/m6_hbm_lat.csv\n",
            numStrides, numSamples, CHAIN_LEN, outDir.c_str());
    return 0;
}
