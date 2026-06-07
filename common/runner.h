// 共用 host 端 ACL runtime wrapper: init / kernel launch / cycle 读出 / CSV 输出
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mubench {

struct RunnerConfig {
    int deviceId = 0;
    uint32_t blockDim = 1;        // 测单核延迟用 1; 测吞吐时改
    uint32_t numSamples = 256;    // device 端写多少个 cycle 样本
    bool warmup = true;
};

// 初始化 ACL runtime; 失败抛 std::runtime_error
void RunnerInit(int deviceId = 0);
void RunnerFinalize();

// 分配 device + host buffer; 返回 device 指针; outHost 接收 host buffer 地址
void* AllocDevice(size_t bytes);
void* AllocHost(size_t bytes);
void FreeDevice(void* p);
void FreeHost(void* p);

void MemcpyD2H(void* dst, const void* src, size_t bytes);
void MemcpyH2D(void* dst, const void* src, size_t bytes);

// 创建/销毁 stream
void* CreateStream();
void DestroyStream(void* s);
void SyncStream(void* s);

// 把一组 cycle 样本写 CSV: 每行一个样本
void DumpCSV(const std::string& path,
             const std::string& header,
             const std::vector<uint64_t>& samples);

// 同时写多列 CSV: cols[i] 是列名, data[i] 是该列样本
void DumpCSV(const std::string& path,
             const std::vector<std::string>& cols,
             const std::vector<std::vector<uint64_t>>& data);

// ----- Runtime 平台能力查询 (类比 cudaGetDeviceProperties) -----
//
// 用途: m7_*_capacity 子 bench 想在普通 ACL host binary 里查 UB/L1/L0[ABC] 容量,
//       SDK 官方做法是 platform_ascendc::PlatformAscendC::GetCoreMemSize(),
//       但该类仅暴露 explicit PlatformAscendC(fe::PlatFormInfos*) 构造, 而
//       fe::PlatFormInfos* 只能从 gert::TilingContext::GetPlatformInfo() 拿;
//       gert::TilingContext 只有在算子 tiling host 域 (经 OpDef 注册) 里才存在,
//       普通 ACL host binary 不可能构造. 这里改用 ACL host API aclrtGetSocName()
//       拿到 SoC 名 (如 "Ascend910B1", "Ascend310P3"), 再查官方规格表返回容量.
//
//       角色等价: CUDA 圈用 cudaDeviceProp::sharedMemPerMultiprocessor — 也是
//       runtime 报 device-identity, 表查容量, 不是动态写满 buffer 探边界.
enum class CoreMem { UB, L1, L0A, L0B, L0C };

// 返回 runtime SDK 查询到的容量 (KB).
// 流程: aclrtGetSocName() → SoC→容量表 → 若未知 SoC, 退到 ASCEND_SOC_VERSION 环境变量;
//       全部失败时返回 fallback_kb (调用方文档值).
// outSocName: 若非 nullptr, 写回查到的 SoC 字符串 (失败时写 "unknown").
uint32_t QueryCoreMemSizeKB(CoreMem mem, uint32_t fallback_kb,
                            std::string* outSocName = nullptr);

}  // namespace mubench
