// S3 - 标量访存 (UB) 延迟 —— host 侧: 准备数据 / launch / 取回 / 落 CSV
// (用普通 g++ 编, 不含任何 device intrinsic; 通过 s3_do 调 kernel, 不直接写 <<<>>>)

#include "../../common/runner.h"
#include <cstdio>
#include <cstdint>
#include <random>
#include <vector>

// kernel 的 launch 包装 (定义在 s3_scalar_loadstore_lat_kernel.cpp, 经 ascendc_library 编进 .so)
extern void s3_do(uint32_t blockDim, void* stream, uint8_t* seedGm, uint8_t* loadOut, uint8_t* storeOut,
                  uint8_t* baselineLoadOut, uint8_t* baselineStoreOut, uint8_t* sinkOut,
                  uint32_t numSamples);

namespace {
constexpr uint32_t CHAIN_LEN = 1024;   // 仅用于日志显示, 与 kernel 内 S3_CHAIN_LEN 同值
}

int main(int argc, char** argv) {
    using namespace mubench;
    const uint32_t numSamples = 256;
    const std::string outDir = argc > 1 ? argv[1] : "results/raw";

    RunnerInit();
    void* stream = CreateStream();

    size_t bytes = sizeof(uint64_t) * numSamples;
    void* devSeed      = AllocDevice(sizeof(int32_t) * 16);
    void* devLoad      = AllocDevice(bytes);
    void* devStore     = AllocDevice(bytes);
    void* devBaseLoad  = AllocDevice(bytes);
    void* devBaseStore = AllocDevice(bytes);
    void* devSink      = AllocDevice(sizeof(int32_t) * numSamples * 2);
    void* hSeed        = AllocHost(sizeof(int32_t) * 16);
    void* hLoad        = AllocHost(bytes);
    void* hStore       = AllocHost(bytes);
    void* hBaseLoad    = AllocHost(bytes);
    void* hBaseStore   = AllocHost(bytes);

    // 16 个 random_device 伪随机 seed → 阻止 SCEV 把 store chain 折叠
    int32_t* pSeed = (int32_t*)hSeed;
    std::random_device rd;
    std::mt19937 rng(rd());
    std::uniform_int_distribution<int32_t> dist(1, 7);
    for (uint32_t i = 0; i < 16; i++) pSeed[i] = dist(rng);
    MemcpyH2D(devSeed, hSeed, sizeof(int32_t) * 16);

    s3_do(1, stream, (uint8_t*)devSeed, (uint8_t*)devLoad, (uint8_t*)devStore,
          (uint8_t*)devBaseLoad, (uint8_t*)devBaseStore,
          (uint8_t*)devSink, numSamples);
    SyncStream(stream);

    MemcpyD2H(hLoad, devLoad, bytes);
    MemcpyD2H(hStore, devStore, bytes);
    MemcpyD2H(hBaseLoad, devBaseLoad, bytes);
    MemcpyD2H(hBaseStore, devBaseStore, bytes);

    std::vector<uint64_t> load     ((uint64_t*)hLoad,      (uint64_t*)hLoad      + numSamples);
    std::vector<uint64_t> store    ((uint64_t*)hStore,     (uint64_t*)hStore     + numSamples);
    std::vector<uint64_t> baseLoad ((uint64_t*)hBaseLoad,  (uint64_t*)hBaseLoad  + numSamples);
    std::vector<uint64_t> baseStore((uint64_t*)hBaseStore, (uint64_t*)hBaseStore + numSamples);

    DumpCSV(outDir + "/s3_scalar_loadstore_lat.csv",
            {"load_cycle", "store_cycle", "baseline_load", "baseline_store"},
            {load, store, baseLoad, baseStore});

    FreeHost(hSeed); FreeHost(hLoad); FreeHost(hStore); FreeHost(hBaseLoad); FreeHost(hBaseStore);
    FreeDevice(devSeed); FreeDevice(devLoad); FreeDevice(devStore);
    FreeDevice(devBaseLoad); FreeDevice(devBaseStore); FreeDevice(devSink);
    DestroyStream(stream);
    RunnerFinalize();

    fprintf(stderr, "[S3] %u samples, chain=%u → %s/s3_scalar_loadstore_lat.csv\n",
            numSamples, CHAIN_LEN, outDir.c_str());
    return 0;
}
