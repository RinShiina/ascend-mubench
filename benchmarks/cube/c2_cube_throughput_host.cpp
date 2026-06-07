// C2 - Cube Mmad 吞吐率 —— host 侧: 准备数据 / launch / 取回 / 落 CSV
// (用普通 g++ 编, 不含任何 device intrinsic; 通过 c2_do 调 kernel, 不直接写 <<<>>>)

#include "../../common/runner.h"
#include <cstdio>
#include <cstdint>
#include <vector>

// kernel 的 launch 包装 (定义在 c2_cube_throughput_kernel.cpp, 经 ascendc_library 编进 .so)
extern void c2_do(uint32_t blockDim, void* stream, uint8_t* aGm, uint8_t* bGm, uint8_t* cGm,
                  uint8_t* cyclesOut, uint8_t* baseOut, uint32_t numSamples);

namespace {
constexpr uint32_t M_TILE = 16;
constexpr uint32_t N_TILE = 16;
constexpr uint32_t K_TILE = 16;
constexpr uint32_t A_ELEMS = M_TILE * K_TILE;
constexpr uint32_t B_ELEMS = K_TILE * N_TILE;
constexpr uint32_t C_ELEMS = M_TILE * N_TILE;
constexpr uint32_t LANES   = 4;
constexpr uint32_t CHAIN_LEN = 1024;
}

int main(int argc, char** argv) {
    using namespace mubench;
    const uint32_t numSamples = 256;
    const std::string outDir = argc > 1 ? argv[1] : "results/raw";

    RunnerInit();
    void* stream = CreateStream();

    void* devA = AllocDevice(A_ELEMS * sizeof(uint16_t));
    void* devB = AllocDevice(B_ELEMS * sizeof(uint16_t));
    void* devC = AllocDevice(C_ELEMS * LANES * sizeof(float));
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

    c2_do(1, stream, (uint8_t*)devA, (uint8_t*)devB, (uint8_t*)devC,
          (uint8_t*)devCycles, (uint8_t*)devBase, numSamples);
    SyncStream(stream);

    MemcpyD2H(hCycles, devCycles, sizeof(uint64_t) * numSamples);
    MemcpyD2H(hBase,   devBase,   sizeof(uint64_t) * numSamples);

    std::vector<uint64_t> cycles((uint64_t*)hCycles, (uint64_t*)hCycles + numSamples);
    std::vector<uint64_t> base  ((uint64_t*)hBase,   (uint64_t*)hBase   + numSamples);

    DumpCSV(outDir + "/c2_cube_throughput.csv",
            {"cycle_total", "baseline"},
            {cycles, base});

    FreeHost(hCycles); FreeHost(hBase); FreeHost(hA); FreeHost(hB);
    FreeDevice(devA); FreeDevice(devB); FreeDevice(devC);
    FreeDevice(devCycles); FreeDevice(devBase);
    DestroyStream(stream);
    RunnerFinalize();

    fprintf(stderr, "[C2] %u samples lanes=%u chain=%u → %s/c2_cube_throughput.csv\n",
            numSamples, LANES, CHAIN_LEN, outDir.c_str());
    return 0;
}
