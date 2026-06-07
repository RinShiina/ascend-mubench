// M2 - GM → L1 带宽 —— host 侧: 准备数据 / launch / 取回 / 落 CSV
// (用普通 g++ 编, 不含任何 device intrinsic; 通过 m2_do 调 kernel, 不直接写 <<<>>>)

#include "../../common/runner.h"
#include <cstdio>
#include <cstdint>
#include <vector>

// kernel 的 launch 包装 (定义在 m2_l1_write_bw_kernel.cpp, 经 ascendc_library 编进 .so)
extern void m2_do(uint32_t blockDim, void* stream, uint8_t* srcGm,
                  uint8_t* cyclesOut, uint8_t* baseOut, uint8_t* sinkOut,
                  uint32_t numSamples, uint32_t halfCount, uint32_t srcHalfs, uint32_t repeats);

namespace {
constexpr uint32_t REPEATS_MIN = 64;  // 与 M1/M3/M4 对齐, 把 issue overhead 摊薄到 < 10%
}

int main(int argc, char** argv) {
    using namespace mubench;
    const uint32_t numSamples = 32;
    const std::string outDir = argc > 1 ? argv[1] : "results/raw";

    RunnerInit();
    void* stream = CreateStream();

    // chunk size 上限 = L1 (512KB); 关键: srcCap 拉到 ≥ 2x L2 = 384MB,
    //   配合 kernel 端 size-aware REPEATS = max(64, srcCap/size/4), 让 walk window
    //   = REPEATS * stride ≈ srcCap ≥ 384MB ≫ L2(192MB) → 真正测 HBM→L1 而非 L2→L1.
    const uint32_t sizes[] = {4*1024, 16*1024, 64*1024, 128*1024, 256*1024, 512*1024};
    const uint32_t numSizes = sizeof(sizes) / sizeof(uint32_t);
    const size_t srcBytes = (size_t)384 * 1024 * 1024;  // 384MB = 2x L2
    const uint32_t srcHalf  = (uint32_t)(srcBytes / 2);

    void* devSrc = AllocDevice(srcBytes);
    void* devCycles = AllocDevice(sizeof(uint64_t) * numSamples);
    void* devBase   = AllocDevice(sizeof(uint64_t) * numSamples);
    void* devSink   = AllocDevice(sizeof(uint16_t) * numSamples);
    void* hCycles   = AllocHost(sizeof(uint64_t) * numSamples);
    void* hBase     = AllocHost(sizeof(uint64_t) * numSamples);

    void* hSrc = AllocHost(srcBytes);
    uint16_t* pS = (uint16_t*)hSrc;
    for (uint32_t i = 0; i < srcHalf; i++) pS[i] = 0x3C00;
    MemcpyH2D(devSrc, hSrc, srcBytes);

    std::vector<uint64_t> colSize, colCycle, colRep, colBase;
    for (uint32_t si = 0; si < numSizes; si++) {
        uint32_t sz = sizes[si];
        uint32_t hc = sz / 2;
        // size-aware repeats: walk window = repeats * srcStride 必须 ≥ srcHalf = 384MB ≥ 2× L2(192MB)
        //   stride = max(hc, srcHalf/repeats); 这里取 repeats = max(REPEATS_MIN, srcBytes/sz/4)
        //   => walk = repeats*srcStride ≥ srcHalf = 384MB ≥ 2× L2(192MB), 防 L2 命中污染 HBM 带宽量测.
        uint32_t repeatsBySize = (uint32_t)(srcBytes / sz / 4);
        uint32_t repeats = repeatsBySize > REPEATS_MIN ? repeatsBySize : REPEATS_MIN;
        m2_do(1, stream, (uint8_t*)devSrc,
              (uint8_t*)devCycles, (uint8_t*)devBase, (uint8_t*)devSink,
              numSamples, hc, srcHalf, repeats);
        SyncStream(stream);

        MemcpyD2H(hCycles, devCycles, sizeof(uint64_t) * numSamples);
        MemcpyD2H(hBase,   devBase,   sizeof(uint64_t) * numSamples);
        uint64_t* pc = (uint64_t*)hCycles;
        uint64_t* pb = (uint64_t*)hBase;
        for (uint32_t s = 0; s < numSamples; s++) {
            colSize.push_back(sz);
            colCycle.push_back(pc[s]);
            colRep.push_back(repeats);
            colBase.push_back(pb[s]);
        }
        fprintf(stderr, "[M2] size=%uB repeats=%u done\n", sz, repeats);
    }

    DumpCSV(outDir + "/m2_l1_write_bw.csv",
            {"size_bytes", "cycle_total", "repeats", "baseline"},
            {colSize, colCycle, colRep, colBase});

    FreeHost(hCycles); FreeHost(hBase); FreeHost(hSrc);
    FreeDevice(devSrc); FreeDevice(devCycles); FreeDevice(devBase); FreeDevice(devSink);
    DestroyStream(stream);
    RunnerFinalize();

    fprintf(stderr, "[M2] %u sizes × %u samples → %s/m2_l1_write_bw.csv\n",
            numSizes, numSamples, outDir.c_str());
    return 0;
}
