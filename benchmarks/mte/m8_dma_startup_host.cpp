// M8 - DMA 启动开销 —— host 侧: 准备数据 / launch / 取回 / 落 CSV
// (用普通 g++ 编, 不含任何 device intrinsic; 通过 m8_do 调 kernel, 不直接写 <<<>>>)
//
// 输出: results/raw/m8_dma_startup.csv 列 size_halfs, cycle_total, repeats, baseline

#include "../../common/runner.h"
#include <cstdio>
#include <cstdint>
#include <vector>

// kernel 的 launch 包装 (定义在 m8_dma_startup_kernel.cpp, 经 ascendc_library 编进 .so)
extern void m8_do(uint32_t blockDim, void* stream, uint8_t* srcGm,
                  uint8_t* cyclesOut, uint8_t* baseOut, uint8_t* sinkOut,
                  uint32_t numSamples, uint32_t halfCount,
                  uint32_t bufHalfs, uint32_t srcCapHalfs);

namespace {
constexpr uint32_t REPEATS = 64;   // CSV repeats 列, 与 kernel 内 M8_REPEATS 同值
}

int main(int argc, char** argv) {
    using namespace mubench;
    const uint32_t numSamples = 64;
    const std::string outDir = argc > 1 ? argv[1] : "results/raw";

    RunnerInit();
    void* stream = CreateStream();

    // 小 → 大: 1, 2, 4, 8 half (≤ 16B) + 16, 64, 256, 1024, 4096
    const uint32_t halfs[] = {1, 2, 4, 8, 16, 64, 256, 1024, 4096};
    const uint32_t numH = sizeof(halfs) / sizeof(uint32_t);
    // srcCap 拉到 ≥ 2x L2 = 384MB (910B L2≈192MB), 配合 kernel 端 stride = srcCap/REPEATS
    //   = 6MB, walk window = REPEATS * stride = 64*6MB = 384MB ≫ L2 → 真正走遍, 防 L2 命中,
    //   α 才是真 HBM 启动开销
    const uint32_t maxHC = halfs[numH - 1];                   // 4096
    const size_t   srcCapBytes = (size_t)384 * 1024 * 1024;   // 384MB = 2x L2
    const uint32_t srcCapHalfs = (uint32_t)(srcCapBytes / sizeof(uint16_t));  // = 192M half
    (void)maxHC;

    void* devSrc = AllocDevice(srcCapBytes);
    void* devCycles = AllocDevice(sizeof(uint64_t) * numSamples);
    void* devBase   = AllocDevice(sizeof(uint64_t) * numSamples);
    void* devSink   = AllocDevice(sizeof(uint16_t) * numSamples);
    void* hCycles   = AllocHost(sizeof(uint64_t) * numSamples);
    void* hBase     = AllocHost(sizeof(uint64_t) * numSamples);

    void* hSrc = AllocHost(srcCapBytes);
    uint16_t* pS = (uint16_t*)hSrc;
    for (uint32_t i = 0; i < srcCapHalfs; i++) pS[i] = 0x3C00;
    MemcpyH2D(devSrc, hSrc, srcCapBytes);

    std::vector<uint64_t> colSize, colCycle, colRep, colBase;
    for (uint32_t hi = 0; hi < numH; hi++) {
        uint32_t hc = halfs[hi];
        m8_do(1, stream, (uint8_t*)devSrc,
              (uint8_t*)devCycles, (uint8_t*)devBase, (uint8_t*)devSink,
              numSamples, hc, hc, srcCapHalfs);
        SyncStream(stream);
        MemcpyD2H(hCycles, devCycles, sizeof(uint64_t) * numSamples);
        MemcpyD2H(hBase,   devBase,   sizeof(uint64_t) * numSamples);
        uint64_t* pc = (uint64_t*)hCycles;
        uint64_t* pb = (uint64_t*)hBase;
        for (uint32_t s = 0; s < numSamples; s++) {
            colSize.push_back(hc);
            colCycle.push_back(pc[s]);
            colRep.push_back(REPEATS);
            colBase.push_back(pb[s]);
        }
        fprintf(stderr, "[M8] halfCount=%u done\n", hc);
    }

    DumpCSV(outDir + "/m8_dma_startup.csv",
            {"size_halfs", "cycle_total", "repeats", "baseline"},
            {colSize, colCycle, colRep, colBase});

    FreeHost(hCycles); FreeHost(hBase); FreeHost(hSrc);
    FreeDevice(devSrc); FreeDevice(devCycles); FreeDevice(devBase); FreeDevice(devSink);
    DestroyStream(stream);
    RunnerFinalize();

    fprintf(stderr, "[M8] %u sizes × %u samples → %s/m8_dma_startup.csv\n",
            numH, numSamples, outDir.c_str());
    return 0;
}
