// M5 - L0C 写出带宽 —— host 侧: 准备数据 / launch / 取回 / 落 CSV
// (用普通 g++ 编, 不含任何 device intrinsic; 通过 m5_do 调 kernel, 不直接写 <<<>>>)

#include "../../common/runner.h"
#include <cstdio>
#include <cstdint>
#include <vector>

// kernel 的 launch 包装 (定义在 m5_l0c_bw_kernel.cpp, 经 ascendc_library 编进 .so)
extern void m5_do(uint32_t blockDim, void* stream, uint8_t* aGm, uint8_t* bGm, uint8_t* dstGm,
                  uint8_t* cyclesOut, uint8_t* baseOut,
                  uint32_t numSamples, uint32_t M, uint32_t N, uint32_t dstCapElems);

namespace {
constexpr uint32_t REPEATS = 64;  // 仅用于 CSV repeats 列, 与 kernel 内 M5_REPEATS 同值
// A/B 在 GM 上按 cfg 最大覆盖分配 (与 kernel 内 M5_A_MAX_HALFS / M5_B_MAX_HALFS 同值)
constexpr uint32_t A_MAX_HALFS = (128u * 16u * 2u) / 2u;   // 2048 half
constexpr uint32_t B_MAX_HALFS = (16u  * 256u * 2u) / 2u;  // 4096 half
}

int main(int argc, char** argv) {
    using namespace mubench;
    const uint32_t numSamples = 32;
    const std::string outDir = argc > 1 ? argv[1] : "results/raw";

    RunnerInit();
    void* stream = CreateStream();

    struct Cfg { uint32_t sizeB; uint32_t M; uint32_t N; };
    const Cfg cfgs[] = {
        {  4*1024, 16, 64  },
        {  8*1024, 16, 128 },
        { 16*1024, 16, 256 },
        { 32*1024, 32, 256 },
        { 64*1024, 64, 256 },
        {128*1024, 128, 256},
    };
    const uint32_t numCfg = sizeof(cfgs) / sizeof(Cfg);
    // dstCap 拉到 ≥ 2x L2 = 384MB (910B L2≈192MB), kernel 端 stride = dstSlots/REPEATS,
    //   walk window = dstCap ≥ 384MB ≫ L2 → 测真 HBM 写 cap 而非 L2 写.
    const size_t   dstCapBytes = (size_t)384 * 1024 * 1024;  // 384MB = 2x L2
    const uint32_t dstCapElems = (uint32_t)(dstCapBytes / 4);

    void* devA = AllocDevice(A_MAX_HALFS * sizeof(uint16_t));
    void* devB = AllocDevice(B_MAX_HALFS * sizeof(uint16_t));
    void* devDst = AllocDevice(dstCapBytes);
    void* devCycles = AllocDevice(sizeof(uint64_t) * numSamples);
    void* devBase   = AllocDevice(sizeof(uint64_t) * numSamples);
    void* hCycles   = AllocHost(sizeof(uint64_t) * numSamples);
    void* hBase     = AllocHost(sizeof(uint64_t) * numSamples);

    void* hA = AllocHost(A_MAX_HALFS * sizeof(uint16_t));
    void* hB = AllocHost(B_MAX_HALFS * sizeof(uint16_t));
    uint16_t* pA = (uint16_t*)hA;
    uint16_t* pB = (uint16_t*)hB;
    for (uint32_t i = 0; i < A_MAX_HALFS; i++) pA[i] = 0x2C00;
    for (uint32_t i = 0; i < B_MAX_HALFS; i++) pB[i] = 0x2C00;
    MemcpyH2D(devA, hA, A_MAX_HALFS * sizeof(uint16_t));
    MemcpyH2D(devB, hB, B_MAX_HALFS * sizeof(uint16_t));

    std::vector<uint64_t> colSize, colCycle, colRep, colBase;
    for (uint32_t ci = 0; ci < numCfg; ci++) {
        const Cfg& c = cfgs[ci];
        m5_do(1, stream, (uint8_t*)devA, (uint8_t*)devB, (uint8_t*)devDst,
              (uint8_t*)devCycles, (uint8_t*)devBase,
              numSamples, c.M, c.N, dstCapElems);
        SyncStream(stream);
        MemcpyD2H(hCycles, devCycles, sizeof(uint64_t) * numSamples);
        MemcpyD2H(hBase,   devBase,   sizeof(uint64_t) * numSamples);
        uint64_t* pc = (uint64_t*)hCycles;
        uint64_t* pb = (uint64_t*)hBase;
        for (uint32_t s = 0; s < numSamples; s++) {
            colSize.push_back(c.sizeB);
            colCycle.push_back(pc[s]);
            colRep.push_back(REPEATS);
            colBase.push_back(pb[s]);
        }
        fprintf(stderr, "[M5] size=%uB (M=%u N=%u) done\n", c.sizeB, c.M, c.N);
    }

    DumpCSV(outDir + "/m5_l0c_bw.csv",
            {"size_bytes", "cycle_total", "repeats", "baseline"},
            {colSize, colCycle, colRep, colBase});

    FreeHost(hCycles); FreeHost(hBase); FreeHost(hA); FreeHost(hB);
    FreeDevice(devA); FreeDevice(devB); FreeDevice(devDst);
    FreeDevice(devCycles); FreeDevice(devBase);
    DestroyStream(stream);
    RunnerFinalize();

    fprintf(stderr, "[M5] %u sizes × %u samples → %s/m5_l0c_bw.csv\n",
            numCfg, numSamples, outDir.c_str());
    return 0;
}
