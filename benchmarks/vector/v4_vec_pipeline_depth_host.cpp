// V4 - 向量流水线深度 —— host 侧: 准备数据 / 扫 K launch / 取回 / 落 CSV
// (用普通 g++ 编, 不含任何 device intrinsic; 通过 v4_do 调 kernel, 不直接写 <<<>>>)

#include "../../common/runner.h"
#include <cstdio>
#include <cstdint>
#include <vector>

// kernel 的 launch 包装 (定义在 v4_vec_pipeline_depth_kernel.cpp, 经 ascendc_library 编进 .so)
extern void v4_do(uint32_t blockDim, void* stream, uint8_t* yGm, uint8_t* cyclesOut,
                  uint8_t* baselineOut, uint8_t* sinkOut, uint32_t numSamples, uint32_t K);

namespace {
constexpr uint32_t SIMD_ELEMS = 64;   // 与 kernel 内 V4_SIMD_ELEMS 同值
constexpr uint32_t MAX_K      = 32;   // 与 kernel 内 V4_MAX_K 同值
}

int main(int argc, char** argv) {
    using namespace mubench;
    const uint32_t numSamples = 64;
    const std::string outDir = argc > 1 ? argv[1] : "results/raw";

    RunnerInit();
    void* stream = CreateStream();

    size_t bytes = sizeof(uint64_t) * numSamples;
    void* devY      = AllocDevice(SIMD_ELEMS * sizeof(float));
    void* devCycles = AllocDevice(bytes);
    void* devBase   = AllocDevice(bytes);
    void* devSink   = AllocDevice(sizeof(float) * numSamples * MAX_K);
    void* hY        = AllocHost(SIMD_ELEMS * sizeof(float));
    void* hCycles   = AllocHost(bytes);
    void* hBase     = AllocHost(bytes);

    float* pY = (float*)hY;
    for (uint32_t i = 0; i < SIMD_ELEMS; i++) pY[i] = 1.0e-6f;
    MemcpyH2D(devY, hY, SIMD_ELEMS * sizeof(float));

    const uint32_t Ks[] = {1, 2, 4, 8, 16, 32};
    const uint32_t numK = sizeof(Ks) / sizeof(uint32_t);

    std::vector<uint64_t> colK, colCycle, colBase;
    for (uint32_t ki = 0; ki < numK; ki++) {
        uint32_t K = Ks[ki];
        v4_do(1, stream, (uint8_t*)devY, (uint8_t*)devCycles,
              (uint8_t*)devBase, (uint8_t*)devSink, numSamples, K);
        SyncStream(stream);

        MemcpyD2H(hCycles, devCycles, bytes);
        MemcpyD2H(hBase, devBase, bytes);
        uint64_t* pc = (uint64_t*)hCycles;
        uint64_t* pb = (uint64_t*)hBase;
        for (uint32_t s = 0; s < numSamples; s++) {
            colK.push_back(K);
            colCycle.push_back(pc[s]);
            colBase.push_back(pb[s]);
        }
        fprintf(stderr, "[V4] K=%u done\n", K);
    }

    DumpCSV(outDir + "/v4_vec_pipeline_depth.csv",
            {"K", "cycle_total", "baseline"},
            {colK, colCycle, colBase});

    FreeHost(hY); FreeHost(hCycles); FreeHost(hBase);
    FreeDevice(devY); FreeDevice(devCycles); FreeDevice(devBase); FreeDevice(devSink);
    DestroyStream(stream);
    RunnerFinalize();

    fprintf(stderr, "[V4] Ks={1,2,4,8,16,32}, each %u samples → %s/v4_vec_pipeline_depth.csv\n",
            numSamples, outDir.c_str());
    return 0;
}
