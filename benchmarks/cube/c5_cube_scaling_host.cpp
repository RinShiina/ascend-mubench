// C5 - Cube Mmad 规模缩放 —— host 侧: 准备数据 / 扫 M·N·K 多次 launch / 取回 / 落 CSV
// (用普通 g++ 编, 不含任何 device intrinsic; 通过 c5_do 调 kernel, 不直接写 <<<>>>)

#include "../../common/runner.h"
#include <cstdio>
#include <cstdint>
#include <vector>

// kernel 的 launch 包装 (定义在 c5_cube_scaling_kernel.cpp, 经 ascendc_library 编进 .so)
extern void c5_do(uint32_t blockDim, void* stream, uint8_t* aGm, uint8_t* bGm, uint8_t* cGm,
                  uint8_t* cyclesOut, uint8_t* baseOut, uint32_t numSamples,
                  uint32_t M, uint32_t N, uint32_t K);

namespace {
constexpr uint32_t MAX_DIM     = 256;
constexpr uint32_t A_MAX_ELEMS = MAX_DIM * MAX_DIM;
constexpr uint32_t B_MAX_ELEMS = MAX_DIM * MAX_DIM;
constexpr uint32_t C_MAX_ELEMS = MAX_DIM * MAX_DIM;
constexpr uint32_t CHAIN_LEN   = 1024;
}

int main(int argc, char** argv) {
    using namespace mubench;
    const uint32_t numSamples = 32;  // 16 在 16-256 区间下界, 中位数置信度低 → 提 32
    const std::string outDir = argc > 1 ? argv[1] : "results/raw";

    RunnerInit();
    void* stream = CreateStream();

    void* devA = AllocDevice(A_MAX_ELEMS * sizeof(uint16_t));
    void* devB = AllocDevice(B_MAX_ELEMS * sizeof(uint16_t));
    void* devC = AllocDevice(C_MAX_ELEMS * sizeof(float));
    void* devCycles = AllocDevice(sizeof(uint64_t) * numSamples);
    void* devBase   = AllocDevice(sizeof(uint64_t) * numSamples);
    void* hCycles   = AllocHost(sizeof(uint64_t) * numSamples);
    void* hBase     = AllocHost(sizeof(uint64_t) * numSamples);

    void* hA = AllocHost(A_MAX_ELEMS * sizeof(uint16_t));
    void* hB = AllocHost(B_MAX_ELEMS * sizeof(uint16_t));
    uint16_t* pA = (uint16_t*)hA;
    uint16_t* pB = (uint16_t*)hB;
    for (uint32_t i = 0; i < A_MAX_ELEMS; i++) pA[i] = 0x2C00;
    for (uint32_t i = 0; i < B_MAX_ELEMS; i++) pB[i] = 0x2C00;
    MemcpyH2D(devA, hA, A_MAX_ELEMS * sizeof(uint16_t));
    MemcpyH2D(devB, hB, B_MAX_ELEMS * sizeof(uint16_t));

    struct Cfg { uint32_t dim; uint32_t M, N, K; };
    std::vector<Cfg> cfgs;
    for (uint32_t v : {16u, 32u, 64u, 128u, 256u}) cfgs.push_back({0, v, 16, 16});
    for (uint32_t v : {16u, 32u, 64u, 128u, 256u}) cfgs.push_back({1, 16, v, 16});
    for (uint32_t v : {16u, 32u, 64u, 128u, 256u}) cfgs.push_back({2, 16, 16, v});

    std::vector<uint64_t> colDim, colSize, colCycle, colBase;
    for (const auto& cfg : cfgs) {
        size_t bytesA = (size_t)cfg.M * cfg.K * 2;
        size_t bytesB = (size_t)cfg.K * cfg.N * 2;
        size_t bytesC = (size_t)cfg.M * cfg.N * 4;
        if (bytesA > 64*1024 || bytesB > 64*1024 || bytesC > 128*1024) {
            fprintf(stderr, "[C5] skip M=%u N=%u K=%u (L0 over)\n", cfg.M, cfg.N, cfg.K);
            continue;
        }
        c5_do(1, stream, (uint8_t*)devA, (uint8_t*)devB, (uint8_t*)devC,
              (uint8_t*)devCycles, (uint8_t*)devBase,
              numSamples, cfg.M, cfg.N, cfg.K);
        SyncStream(stream);

        MemcpyD2H(hCycles, devCycles, sizeof(uint64_t) * numSamples);
        MemcpyD2H(hBase,   devBase,   sizeof(uint64_t) * numSamples);
        uint64_t* pc = (uint64_t*)hCycles;
        uint64_t* pb = (uint64_t*)hBase;
        uint32_t size = (cfg.dim == 0) ? cfg.M : (cfg.dim == 1 ? cfg.N : cfg.K);
        for (uint32_t s = 0; s < numSamples; s++) {
            colDim.push_back(cfg.dim);
            colSize.push_back(size);
            colCycle.push_back(pc[s]);
            colBase.push_back(pb[s]);
        }
        fprintf(stderr, "[C5] M=%u N=%u K=%u done\n", cfg.M, cfg.N, cfg.K);
    }

    DumpCSV(outDir + "/c5_cube_scaling.csv",
            {"dim", "size", "cycle", "baseline"},
            {colDim, colSize, colCycle, colBase});

    FreeHost(hCycles); FreeHost(hBase); FreeHost(hA); FreeHost(hB);
    FreeDevice(devA); FreeDevice(devB); FreeDevice(devC);
    FreeDevice(devCycles); FreeDevice(devBase);
    DestroyStream(stream);
    RunnerFinalize();

    fprintf(stderr, "[C5] %zu configs × %u samples chain=%u → %s/c5_cube_scaling.csv\n",
            cfgs.size(), numSamples, CHAIN_LEN, outDir.c_str());
    return 0;
}
