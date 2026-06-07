// S2 - 标量吞吐率 —— host 侧: 准备数据 / launch / 取回 / 落 CSV
// (用普通 g++ 编, 不含任何 device intrinsic; 通过 s2_do 调 kernel, 不直接写 <<<>>>)

#include "../../common/runner.h"
#include <cstdio>
#include <cstdint>
#include <random>
#include <vector>

// kernel 的 launch 包装 (定义在 s2_scalar_throughput_kernel.cpp, 经 ascendc_library 编进 .so)
extern void s2_do(uint32_t blockDim, void* stream, uint8_t* seedGm, uint8_t* cyclesOut,
                  uint8_t* baselineOut, uint8_t* sinkOut, uint32_t numSamples);

namespace {
constexpr uint32_t CHAIN_LEN = 1024;   // 仅用于日志显示, 与 kernel 内 S2_CHAIN_LEN 同值
constexpr uint32_t LANES     = 4;      // 仅用于日志显示, 与 kernel 内 S2_LANES 同值
}

int main(int argc, char** argv) {
    using namespace mubench;
    const uint32_t numSamples = 256;
    const std::string outDir = argc > 1 ? argv[1] : "results/raw";

    RunnerInit();
    void* stream = CreateStream();

    size_t bytes = sizeof(uint64_t) * numSamples;
    void* devSeed   = AllocDevice(sizeof(int32_t) * 16);
    void* devCycles = AllocDevice(bytes);
    void* devBase   = AllocDevice(bytes);
    void* devSink   = AllocDevice(sizeof(int64_t) * numSamples);
    void* hSeed     = AllocHost(sizeof(int32_t) * 16);
    void* hCycles   = AllocHost(bytes);
    void* hBase     = AllocHost(bytes);

    int32_t* pSeed = (int32_t*)hSeed;
    std::random_device rd;
    std::mt19937 rng(rd());
    std::uniform_int_distribution<int32_t> dist(1, 7);
    for (uint32_t i = 0; i < 16; i++) pSeed[i] = dist(rng);
    MemcpyH2D(devSeed, hSeed, sizeof(int32_t) * 16);

    s2_do(1, stream, (uint8_t*)devSeed, (uint8_t*)devCycles,
          (uint8_t*)devBase, (uint8_t*)devSink, numSamples);
    SyncStream(stream);

    MemcpyD2H(hCycles, devCycles, bytes);
    MemcpyD2H(hBase, devBase, bytes);

    std::vector<uint64_t> cycles((uint64_t*)hCycles, (uint64_t*)hCycles + numSamples);
    std::vector<uint64_t> base  ((uint64_t*)hBase,   (uint64_t*)hBase   + numSamples);

    DumpCSV(outDir + "/s2_scalar_throughput.csv",
            {"cycle_total", "baseline"},
            {cycles, base});

    FreeHost(hSeed); FreeHost(hCycles); FreeHost(hBase);
    FreeDevice(devSeed); FreeDevice(devCycles); FreeDevice(devBase); FreeDevice(devSink);
    DestroyStream(stream);
    RunnerFinalize();

    fprintf(stderr, "[S2] %u samples, lanes=%u chain=%u → %s/s2_scalar_throughput.csv\n",
            numSamples, LANES, CHAIN_LEN, outDir.c_str());
    return 0;
}
