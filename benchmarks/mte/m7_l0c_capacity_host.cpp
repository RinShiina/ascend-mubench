// M7-L0C 容量 (AIC-only) — declared 128 KB —— host 侧: launch / SDK 查询 / 落 CSV
// (用普通 g++ 编, 不含任何 device intrinsic; 通过 m7_l0c_do 调 kernel, 不直接写 <<<>>>)
// observed_kb 由 runner.cpp::QueryCoreMemSizeKB() runtime SDK 查询 (aclrtGetSocName + SoC 表), 不硬编.

#include "../../common/runner.h"

#include <cstdio>
#include <cstdint>
#include <fstream>
#include <string>

// kernel 的 launch 包装 (定义在 m7_l0c_capacity_kernel.cpp, 经 ascendc_library 编进 .so)
extern void m7_l0c_do(uint32_t blockDim, void* stream, uint8_t* sinkOut);

int main(int argc, char** argv) {
    using namespace mubench;
    const std::string outDir = argc > 1 ? argv[1] : "results/raw";
    constexpr uint32_t declared_kb = 128;

    RunnerInit();
    void* stream = CreateStream();
    void* devSink = AllocDevice(sizeof(float));

    bool kernelOk = true;
    try {
        m7_l0c_do(1, stream, (uint8_t*)devSink);
        SyncStream(stream);
    } catch (...) {
        kernelOk = false;
        fprintf(stderr, "[M7-L0C] %uKB run FAIL\n", declared_kb);
    }

    std::string socName;
    uint32_t observed_kb = QueryCoreMemSizeKB(CoreMem::L0C, declared_kb, &socName);
    if (!kernelOk) { observed_kb = 0; }

    std::string path = outDir + "/m7_l0c_capacity.csv";
    std::ofstream f(path);
    f << "buf_name,declared_kb,observed_kb\n";
    f << "L0C," << declared_kb << "," << observed_kb << "\n";
    f.close();

    FreeDevice(devSink);
    DestroyStream(stream);
    RunnerFinalize();
    fprintf(stderr, "[M7-L0C] soc=%s observed=%u KB (declared=%u) → %s\n",
            socName.c_str(), observed_kb, declared_kb, path.c_str());
    return 0;
}
