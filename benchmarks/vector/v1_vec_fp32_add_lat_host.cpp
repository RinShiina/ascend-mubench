// V1 - FP32 向量加法延迟 —— host 侧: 准备数据 / launch / 取回 / 落 CSV
// (用普通 g++ 编, 不含任何 device intrinsic; 通过 v1_do 调 kernel, 不直接写 <<<>>>)

#include "../../common/runner.h"
#include <cstdio>
#include <cstdint>
#include <vector>

// kernel 的 launch 包装 (定义在 v1_vec_fp32_add_lat_kernel.cpp, 经 ascendc_library 编进 .so)
extern void v1_do(uint32_t blockDim, void* stream, uint8_t* yGm, uint8_t* cyclesOut,
                  uint8_t* baselineOut, uint8_t* sinkOut, uint32_t numSamples);

namespace {
constexpr uint32_t SIMD_ELEMS = 64;     // 与 kernel 内 V1_SIMD_ELEMS 同值
constexpr uint32_t CHAIN_LEN  = 1024;   // 仅用于日志显示, 与 kernel 内 V1_CHAIN_LEN 同值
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
    void* devSink   = AllocDevice(sizeof(float) * numSamples);
    void* hY        = AllocHost(SIMD_ELEMS * sizeof(float));
    void* hCycles   = AllocHost(bytes);
    void* hBase     = AllocHost(bytes);

    float* pY = (float*)hY;
    for (uint32_t i = 0; i < SIMD_ELEMS; i++) pY[i] = 1.0e-6f;   // 小值防 overflow
    MemcpyH2D(devY, hY, SIMD_ELEMS * sizeof(float));

    v1_do(1, stream, (uint8_t*)devY, (uint8_t*)devCycles,
          (uint8_t*)devBase, (uint8_t*)devSink, numSamples);
    SyncStream(stream);

    MemcpyD2H(hCycles, devCycles, bytes);
    MemcpyD2H(hBase, devBase, bytes);

    std::vector<uint64_t> cycles((uint64_t*)hCycles, (uint64_t*)hCycles + numSamples);
    std::vector<uint64_t> base  ((uint64_t*)hBase,   (uint64_t*)hBase   + numSamples);

    DumpCSV(outDir + "/v1_vec_fp32_add_lat.csv",
            {"cycle_total", "baseline"},
            {cycles, base});

    FreeHost(hY); FreeHost(hCycles); FreeHost(hBase);
    FreeDevice(devY); FreeDevice(devCycles); FreeDevice(devBase); FreeDevice(devSink);
    DestroyStream(stream);
    RunnerFinalize();

    fprintf(stderr, "[V1] %u samples, chain=%u simd=%u → %s/v1_vec_fp32_add_lat.csv\n",
            numSamples, CHAIN_LEN, SIMD_ELEMS, outDir.c_str());
    return 0;
}
