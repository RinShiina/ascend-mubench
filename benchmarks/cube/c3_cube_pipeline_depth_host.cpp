// C3 - Cube 流水线深度 —— host 侧: 准备数据 / 扫 K 多次 launch / 取回 / 落 CSV
// (用普通 g++ 编, 不含任何 device intrinsic; 通过 c3_do 调 kernel, 不直接写 <<<>>>)

#include "../../common/runner.h"
#include <cstdio>
#include <cstdint>
#include <vector>

// kernel 的 launch 包装 (定义在 c3_cube_pipeline_depth_kernel.cpp, 经 ascendc_library 编进 .so)
extern void c3_do(uint32_t blockDim, void* stream, uint8_t* aGm, uint8_t* bGm, uint8_t* cGm,
                  uint8_t* cyclesOut, uint8_t* baseOut, uint32_t numSamples, uint32_t K);

namespace {
constexpr uint32_t M_TILE = 16;
constexpr uint32_t N_TILE = 16;
constexpr uint32_t K_TILE = 16;
constexpr uint32_t A_ELEMS = M_TILE * K_TILE;
constexpr uint32_t B_ELEMS = K_TILE * N_TILE;
constexpr uint32_t C_ELEMS = M_TILE * N_TILE;
constexpr uint32_t MAX_K   = 16;
}

int main(int argc, char** argv) {
    using namespace mubench;
    const uint32_t numSamples = 32;
    const std::string outDir = argc > 1 ? argv[1] : "results/raw";

    RunnerInit();
    void* stream = CreateStream();

    void* devA = AllocDevice(A_ELEMS * sizeof(uint16_t));
    void* devB = AllocDevice(B_ELEMS * sizeof(uint16_t));
    void* devC = AllocDevice(C_ELEMS * MAX_K * sizeof(float));
    void* devCycles = AllocDevice(sizeof(uint64_t) * numSamples);
    void* devBase   = AllocDevice(sizeof(uint64_t) * numSamples);
    void* hCycles   = AllocHost(sizeof(uint64_t) * numSamples);
    void* hBase     = AllocHost(sizeof(uint64_t) * numSamples);

    void* hA = AllocHost(A_ELEMS * sizeof(uint16_t));
    void* hB = AllocHost(B_ELEMS * sizeof(uint16_t));
    uint16_t* pA = (uint16_t*)hA;
    uint16_t* pB = (uint16_t*)hB;
    for (uint32_t i = 0; i < A_ELEMS; i++) pA[i] = 0x2C00;
    for (uint32_t i = 0; i < B_ELEMS; i++) pB[i] = 0x2C00;
    MemcpyH2D(devA, hA, A_ELEMS * sizeof(uint16_t));
    MemcpyH2D(devB, hB, B_ELEMS * sizeof(uint16_t));

    const uint32_t Ks[] = {1, 2, 4, 8, 16};
    const uint32_t numK = sizeof(Ks) / sizeof(uint32_t);

    std::vector<uint64_t> colK, colCycle, colBase;
    for (uint32_t ki = 0; ki < numK; ki++) {
        uint32_t K = Ks[ki];
        c3_do(1, stream, (uint8_t*)devA, (uint8_t*)devB, (uint8_t*)devC,
              (uint8_t*)devCycles, (uint8_t*)devBase, numSamples, K);
        SyncStream(stream);

        MemcpyD2H(hCycles, devCycles, sizeof(uint64_t) * numSamples);
        MemcpyD2H(hBase,   devBase,   sizeof(uint64_t) * numSamples);
        uint64_t* pc = (uint64_t*)hCycles;
        uint64_t* pb = (uint64_t*)hBase;
        for (uint32_t s = 0; s < numSamples; s++) {
            colK.push_back(K);
            colCycle.push_back(pc[s]);
            colBase.push_back(pb[s]);
        }
        fprintf(stderr, "[C3] K=%u done\n", K);
    }

    DumpCSV(outDir + "/c3_cube_pipeline_depth.csv",
            {"K", "cycle_total", "baseline"},
            {colK, colCycle, colBase});

    FreeHost(hCycles); FreeHost(hBase); FreeHost(hA); FreeHost(hB);
    FreeDevice(devA); FreeDevice(devB); FreeDevice(devC);
    FreeDevice(devCycles); FreeDevice(devBase);
    DestroyStream(stream);
    RunnerFinalize();

    fprintf(stderr, "[C3] Ks={1,2,4,8,16} each %u samples → %s/c3_cube_pipeline_depth.csv\n",
            numSamples, outDir.c_str());
    return 0;
}
