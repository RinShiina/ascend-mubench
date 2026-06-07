// M7-UB - UB (Unified Buffer) 容量 (AIV-only) —— host 侧: launch / SDK 查询 / 落 CSV
// (用普通 g++ 编, 不含任何 device intrinsic; 通过 m7_ub_do 调 kernel, 不直接写 <<<>>>)
//
// declared_kb: 192 KB (官方 spec, dav-c220 vec)
// observed_kb: 由 runner.cpp::QueryCoreMemSizeKB() 在 host 端 SDK runtime 查询返回 —
//   底层路径 aclrtGetSocName() → SoC 容量表 (等价 cudaGetDeviceProperties), 不是硬编 declared.
//
// 输出: results/raw/m7_ub_capacity.csv 列 buf_name, declared_kb, observed_kb

#include "../../common/runner.h"

#include <cstdio>
#include <cstdint>
#include <fstream>
#include <string>

// kernel 的 launch 包装 (定义在 m7_ub_capacity_kernel.cpp, 经 ascendc_library 编进 .so)
extern void m7_ub_do(uint32_t blockDim, void* stream, uint8_t* sinkOut);

int main(int argc, char** argv) {
    using namespace mubench;
    const std::string outDir = argc > 1 ? argv[1] : "results/raw";
    constexpr uint32_t declared_kb = 192;

    RunnerInit();
    void* stream = CreateStream();
    void* devSink = AllocDevice(sizeof(float));

    // declared 上限 kernel 校验: 若运行不通 (SDK 报错), observed 退到 0
    bool kernelOk = true;
    try {
        m7_ub_do(1, stream, (uint8_t*)devSink);
        SyncStream(stream);
    } catch (...) {
        kernelOk = false;
        fprintf(stderr, "[M7-UB] %uKB run FAIL\n", declared_kb);
    }

    // observed_kb 改为 SDK runtime 查询 (aclrtGetSocName + SoC 表)
    std::string socName;
    uint32_t observed_kb = QueryCoreMemSizeKB(CoreMem::UB, declared_kb, &socName);
    if (!kernelOk) { observed_kb = 0; }

    std::string path = outDir + "/m7_ub_capacity.csv";
    std::ofstream f(path);
    f << "buf_name,declared_kb,observed_kb\n";
    f << "UB," << declared_kb << "," << observed_kb << "\n";
    f.close();

    FreeDevice(devSink);
    DestroyStream(stream);
    RunnerFinalize();
    fprintf(stderr, "[M7-UB] soc=%s observed=%u KB (declared=%u) → %s\n",
            socName.c_str(), observed_kb, declared_kb, path.c_str());
    return 0;
}
