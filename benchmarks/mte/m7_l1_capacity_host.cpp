// M7-L1 - L1 buffer 容量 (AIC-only) —— host 侧: launch / SDK 查询 / 落 CSV
// (用普通 g++ 编, 不含任何 device intrinsic; 通过 m7_l1_do 调 kernel, 不直接写 <<<>>>)
//
// declared_kb: 512 KB (官方 spec, dav-c220 cube)
// observed_kb: 由 runner.cpp::QueryCoreMemSizeKB() 在 host 端 SDK runtime 查询返回 —
//   底层路径 aclrtGetSocName() → SoC 容量表, 不是硬编 declared.

#include "../../common/runner.h"

#include <cstdio>
#include <cstdint>
#include <fstream>
#include <string>

// kernel 的 launch 包装 (定义在 m7_l1_capacity_kernel.cpp, 经 ascendc_library 编进 .so)
extern void m7_l1_do(uint32_t blockDim, void* stream, uint8_t* sinkOut);

int main(int argc, char** argv) {
    using namespace mubench;
    const std::string outDir = argc > 1 ? argv[1] : "results/raw";
    constexpr uint32_t declared_kb = 512;

    RunnerInit();
    void* stream = CreateStream();
    void* devSink = AllocDevice(sizeof(float));

    bool kernelOk = true;
    try {
        m7_l1_do(1, stream, (uint8_t*)devSink);
        SyncStream(stream);
    } catch (...) {
        kernelOk = false;
        fprintf(stderr, "[M7-L1] %uKB run FAIL\n", declared_kb);
    }

    std::string socName;
    uint32_t observed_kb = QueryCoreMemSizeKB(CoreMem::L1, declared_kb, &socName);
    if (!kernelOk) { observed_kb = 0; }

    std::string path = outDir + "/m7_l1_capacity.csv";
    std::ofstream f(path);
    f << "buf_name,declared_kb,observed_kb\n";
    f << "L1," << declared_kb << "," << observed_kb << "\n";
    f.close();

    FreeDevice(devSink);
    DestroyStream(stream);
    RunnerFinalize();
    fprintf(stderr, "[M7-L1] soc=%s observed=%u KB (declared=%u) → %s\n",
            socName.c_str(), observed_kb, declared_kb, path.c_str());
    return 0;
}
