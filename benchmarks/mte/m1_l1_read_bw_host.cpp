// M1 - L1 Buffer 读带宽 —— host 侧: 准备数据 / launch / 取回 / 落 CSV
// (用普通 g++ 编, 不含任何 device intrinsic; 通过 m1_do 调 kernel, 不直接写 <<<>>>)

#include "../../common/runner.h"
#include <cstdio>
#include <cstdint>
#include <vector>

// kernel 的 launch 包装 (定义在 m1_l1_read_bw_kernel.cpp, 经 ascendc_library 编进 .so)
extern void m1_do(uint32_t blockDim, void* stream, uint8_t* srcGm,
                  uint8_t* cyclesOut, uint8_t* baseOut, uint8_t* sinkOut,
                  uint32_t numSamples, uint32_t halfCount);

namespace {
constexpr uint32_t REPEATS = 64;   // 仅用于 CSV repeats 列, 与 kernel 内 M1_REPEATS 同值
}

int main(int argc, char** argv) {
    using namespace mubench;
    const uint32_t numSamples = 32;
    const std::string outDir = argc > 1 ? argv[1] : "results/raw";

    RunnerInit();
    void* stream = CreateStream();

    const uint32_t sizes[] = {4*1024, 8*1024, 16*1024, 32*1024, 64*1024};
    const uint32_t numSizes = sizeof(sizes) / sizeof(uint32_t);
    const uint32_t maxBytes = 64 * 1024;
    const uint32_t maxHalf  = maxBytes / 2;

    void* devSrc = AllocDevice(maxBytes);
    void* devCycles = AllocDevice(sizeof(uint64_t) * numSamples);
    void* devBase   = AllocDevice(sizeof(uint64_t) * numSamples);
    void* devSink   = AllocDevice(sizeof(uint16_t) * numSamples);
    void* hCycles   = AllocHost(sizeof(uint64_t) * numSamples);
    void* hBase     = AllocHost(sizeof(uint64_t) * numSamples);

    void* hSrc = AllocHost(maxBytes);
    uint16_t* pS = (uint16_t*)hSrc;
    for (uint32_t i = 0; i < maxHalf; i++) pS[i] = 0x3C00;
    MemcpyH2D(devSrc, hSrc, maxBytes);

    std::vector<uint64_t> colSize, colCycle, colRep, colBase;
    for (uint32_t si = 0; si < numSizes; si++) {
        uint32_t sz = sizes[si];
        uint32_t hc = sz / 2;
        m1_do(1, stream, (uint8_t*)devSrc,
              (uint8_t*)devCycles, (uint8_t*)devBase, (uint8_t*)devSink,
              numSamples, hc);
        SyncStream(stream);

        MemcpyD2H(hCycles, devCycles, sizeof(uint64_t) * numSamples);
        MemcpyD2H(hBase,   devBase,   sizeof(uint64_t) * numSamples);
        uint64_t* pc = (uint64_t*)hCycles;
        uint64_t* pb = (uint64_t*)hBase;
        for (uint32_t s = 0; s < numSamples; s++) {
            colSize.push_back(sz);
            colCycle.push_back(pc[s]);
            colRep.push_back(REPEATS);
            colBase.push_back(pb[s]);
        }
        fprintf(stderr, "[M1] size=%uB done\n", sz);
    }

    DumpCSV(outDir + "/m1_l1_read_bw.csv",
            {"size_bytes", "cycle_total", "repeats", "baseline"},
            {colSize, colCycle, colRep, colBase});

    FreeHost(hCycles); FreeHost(hBase); FreeHost(hSrc);
    FreeDevice(devSrc); FreeDevice(devCycles); FreeDevice(devBase); FreeDevice(devSink);
    DestroyStream(stream);
    RunnerFinalize();

    fprintf(stderr, "[M1] %u sizes × %u samples → %s/m1_l1_read_bw.csv\n",
            numSizes, numSamples, outDir.c_str());
    return 0;
}
