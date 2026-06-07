// C4 - MTE1 / Fixpipe 通道 issue interval —— host 侧: 准备数据 / launch / 取回 / 落 CSV
// (用普通 g++ 编, 不含任何 device intrinsic; 通过 c4_do 调 kernel, 不直接写 <<<>>>)

#include "../../common/runner.h"
#include <cstdio>
#include <cstdint>
#include <vector>

// kernel 的 launch 包装 (定义在 c4_l0_lat_kernel.cpp, 经 ascendc_library 编进 .so)
extern void c4_do(uint32_t blockDim, void* stream, uint8_t* aGm, uint8_t* bGm, uint8_t* cGm,
                  uint8_t* cycleL0A, uint8_t* cycleL0B, uint8_t* cycleL0C,
                  uint8_t* baseMte1, uint8_t* baseFix, uint32_t numSamples);

namespace {
constexpr uint32_t TILE_HW   = 16;
constexpr uint32_t TILE_HALF = TILE_HW * TILE_HW;
constexpr uint32_t TILE_FP32 = TILE_HW * TILE_HW;
constexpr uint32_t CHAIN_LEN = 1024;
constexpr uint32_t GM_SLOTS  = 1;
}

int main(int argc, char** argv) {
    using namespace mubench;
    const uint32_t numSamples = 128;
    const std::string outDir = argc > 1 ? argv[1] : "results/raw";

    RunnerInit();
    void* stream = CreateStream();

    void* devA = AllocDevice(TILE_HALF * sizeof(uint16_t));
    void* devB = AllocDevice(TILE_HALF * sizeof(uint16_t));
    void* devC = AllocDevice(TILE_FP32 * GM_SLOTS * sizeof(float));
    void* devA_cy = AllocDevice(sizeof(uint64_t) * numSamples);
    void* devB_cy = AllocDevice(sizeof(uint64_t) * numSamples);
    void* devC_cy = AllocDevice(sizeof(uint64_t) * numSamples);
    void* devBaseMte1 = AllocDevice(sizeof(uint64_t) * numSamples);
    void* devBaseFix  = AllocDevice(sizeof(uint64_t) * numSamples);
    void* hA_cy = AllocHost(sizeof(uint64_t) * numSamples);
    void* hB_cy = AllocHost(sizeof(uint64_t) * numSamples);
    void* hC_cy = AllocHost(sizeof(uint64_t) * numSamples);
    void* hBaseMte1 = AllocHost(sizeof(uint64_t) * numSamples);
    void* hBaseFix  = AllocHost(sizeof(uint64_t) * numSamples);

    void* hA = AllocHost(TILE_HALF * sizeof(uint16_t));
    void* hB = AllocHost(TILE_HALF * sizeof(uint16_t));
    uint16_t* pA = (uint16_t*)hA;
    uint16_t* pB = (uint16_t*)hB;
    for (uint32_t i = 0; i < TILE_HALF; i++) { pA[i] = 0x2C00; pB[i] = 0x2C00; }
    MemcpyH2D(devA, hA, TILE_HALF * sizeof(uint16_t));
    MemcpyH2D(devB, hB, TILE_HALF * sizeof(uint16_t));

    c4_do(1, stream, (uint8_t*)devA, (uint8_t*)devB, (uint8_t*)devC,
          (uint8_t*)devA_cy, (uint8_t*)devB_cy, (uint8_t*)devC_cy,
          (uint8_t*)devBaseMte1, (uint8_t*)devBaseFix, numSamples);
    SyncStream(stream);

    MemcpyD2H(hA_cy, devA_cy, sizeof(uint64_t) * numSamples);
    MemcpyD2H(hB_cy, devB_cy, sizeof(uint64_t) * numSamples);
    MemcpyD2H(hC_cy, devC_cy, sizeof(uint64_t) * numSamples);
    MemcpyD2H(hBaseMte1, devBaseMte1, sizeof(uint64_t) * numSamples);
    MemcpyD2H(hBaseFix,  devBaseFix,  sizeof(uint64_t) * numSamples);

    std::vector<uint64_t> colBuf, colCycle, colBase;
    uint64_t* pA_cy = (uint64_t*)hA_cy;
    uint64_t* pB_cy = (uint64_t*)hB_cy;
    uint64_t* pC_cy = (uint64_t*)hC_cy;
    uint64_t* pbm   = (uint64_t*)hBaseMte1;
    uint64_t* pbf   = (uint64_t*)hBaseFix;
    for (uint32_t s = 0; s < numSamples; s++) {
        colBuf.push_back(0); colCycle.push_back(pA_cy[s]); colBase.push_back(pbm[s]);
        colBuf.push_back(1); colCycle.push_back(pB_cy[s]); colBase.push_back(pbm[s]);
        colBuf.push_back(2); colCycle.push_back(pC_cy[s]); colBase.push_back(pbf[s]);
    }

    DumpCSV(outDir + "/c4_l0_lat.csv",
            {"buf", "cycle", "baseline"},
            {colBuf, colCycle, colBase});

    FreeHost(hA_cy); FreeHost(hB_cy); FreeHost(hC_cy);
    FreeHost(hBaseMte1); FreeHost(hBaseFix); FreeHost(hA); FreeHost(hB);
    FreeDevice(devA); FreeDevice(devB); FreeDevice(devC);
    FreeDevice(devA_cy); FreeDevice(devB_cy); FreeDevice(devC_cy);
    FreeDevice(devBaseMte1); FreeDevice(devBaseFix);
    DestroyStream(stream);
    RunnerFinalize();

    fprintf(stderr, "[C4] %u samples × 3 buf, chain=%u → %s/c4_l0_lat.csv\n",
            numSamples, CHAIN_LEN, outDir.c_str());
    return 0;
}
