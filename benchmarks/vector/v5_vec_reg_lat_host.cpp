// V5 - 向量寄存器访问延迟 (ROT=1 依赖延迟; ROT sweep 佐证) —— host 侧: 准备数据 / 扫 ROT launch / 取回 / 落 CSV
// (用普通 g++ 编, 不含任何 device intrinsic; 通过 v5_do 调 kernel, 不直接写 <<<>>>)

#include "../../common/runner.h"
#include <cstdio>
#include <cstdint>
#include <vector>

// kernel 的 launch 包装 (定义在 v5_vec_reg_lat_kernel.cpp, 经 ascendc_library 编进 .so)
extern void v5_do(uint32_t blockDim, void* stream, uint8_t* yGm, uint8_t* cyclesOut,
                  uint8_t* baselineOut, uint8_t* sinkOut, uint32_t numSamples, uint32_t rot);

namespace {
constexpr uint32_t SIMD_ELEMS = 64;   // 与 kernel 内 V5_SIMD_ELEMS 同值
constexpr uint32_t MAX_ROT    = 16;   // 与 kernel 内 V5_MAX_ROT 同值
}

int main(int argc, char** argv) {
    using namespace mubench;
    const uint32_t numSamples = 256;
    const std::string outDir = argc > 1 ? argv[1] : "results/raw";

    RunnerInit();
    void* stream = CreateStream();

    size_t bytes = sizeof(uint64_t) * numSamples;
    void* devY      = AllocDevice(SIMD_ELEMS * sizeof(float));
    void* devCycles = AllocDevice(bytes);
    void* devBase   = AllocDevice(bytes);
    void* devSink   = AllocDevice(sizeof(float) * numSamples * MAX_ROT);
    void* hY        = AllocHost(SIMD_ELEMS * sizeof(float));
    void* hCycles   = AllocHost(bytes);
    void* hBase     = AllocHost(bytes);

    float* pY = (float*)hY;
    for (uint32_t i = 0; i < SIMD_ELEMS; i++) pY[i] = 1.0e-6f;
    MemcpyH2D(devY, hY, SIMD_ELEMS * sizeof(float));

    const uint32_t Rots[] = {1, 2, 3, 4, 6, 8, 16};
    const uint32_t numRot = sizeof(Rots) / sizeof(uint32_t);

    std::vector<uint64_t> colRot, colCycle, colBase;
    for (uint32_t ri = 0; ri < numRot; ri++) {
        uint32_t rot = Rots[ri];
        v5_do(1, stream, (uint8_t*)devY, (uint8_t*)devCycles,
              (uint8_t*)devBase, (uint8_t*)devSink, numSamples, rot);
        SyncStream(stream);

        MemcpyD2H(hCycles, devCycles, bytes);
        MemcpyD2H(hBase, devBase, bytes);
        uint64_t* pc = (uint64_t*)hCycles;
        uint64_t* pb = (uint64_t*)hBase;
        for (uint32_t s = 0; s < numSamples; s++) {
            colRot.push_back(rot);
            colCycle.push_back(pc[s]);
            colBase.push_back(pb[s]);
        }
        fprintf(stderr, "[V5] rot=%u done\n", rot);
    }

    DumpCSV(outDir + "/v5_vec_reg_lat.csv",
            {"rot", "cycle_total", "baseline"},
            {colRot, colCycle, colBase});

    FreeHost(hY); FreeHost(hCycles); FreeHost(hBase);
    FreeDevice(devY); FreeDevice(devCycles); FreeDevice(devBase); FreeDevice(devSink);
    DestroyStream(stream);
    RunnerFinalize();

    fprintf(stderr, "[V5] Rots={1,2,3,4,6,8,16}, each %u samples → %s/v5_vec_reg_lat.csv\n",
            numSamples, outDir.c_str());
    return 0;
}
