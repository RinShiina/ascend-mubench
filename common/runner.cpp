// Host 端 ACL runtime 实现; 每个 μbench main 都通过这些函数与 device 交互
#include "runner.h"

#include "acl/acl.h"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace mubench {

namespace {
int g_deviceId = 0;        // 由 RunnerInit 保存, RunnerFinalize 复用

void Check(aclError err, const char* what) {
    if (err != ACL_SUCCESS) {
        std::cerr << "[ACL ERR " << err << "] " << what << "\n";
        throw std::runtime_error(std::string(what) + " (acl=" + std::to_string(err) + ")");
    }
}
}  // namespace

void RunnerInit(int deviceId) {
    g_deviceId = deviceId;
    Check(aclInit(nullptr), "aclInit");
    Check(aclrtSetDevice(deviceId), "aclrtSetDevice");
}

void RunnerFinalize() {
    aclrtResetDevice(g_deviceId);   // 用 init 时保存的 deviceId, 不硬编 0
    aclFinalize();
}

void* AllocDevice(size_t bytes) {
    void* p = nullptr;
    Check(aclrtMalloc(&p, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
    return p;
}

void* AllocHost(size_t bytes) {
    void* p = nullptr;
    Check(aclrtMallocHost(&p, bytes), "aclrtMallocHost");
    return p;
}

void FreeDevice(void* p) { aclrtFree(p); }
void FreeHost(void* p) { aclrtFreeHost(p); }

void MemcpyD2H(void* dst, const void* src, size_t bytes) {
    Check(aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "aclrtMemcpy D2H");
}

void MemcpyH2D(void* dst, const void* src, size_t bytes) {
    Check(aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy H2D");
}

void* CreateStream() {
    aclrtStream s = nullptr;
    Check(aclrtCreateStream(&s), "aclrtCreateStream");
    return s;
}

void DestroyStream(void* s) { aclrtDestroyStream(static_cast<aclrtStream>(s)); }
void SyncStream(void* s) { Check(aclrtSynchronizeStream(static_cast<aclrtStream>(s)), "sync"); }

void DumpCSV(const std::string& path,
             const std::string& header,
             const std::vector<uint64_t>& samples) {
    std::ofstream ofs(path);
    if (!ofs) {
        throw std::runtime_error("DumpCSV: cannot open " + path);
    }
    ofs << header << "\n";
    for (auto v : samples) { ofs << v << "\n"; }
}

void DumpCSV(const std::string& path,
             const std::vector<std::string>& cols,
             const std::vector<std::vector<uint64_t>>& data) {
    std::ofstream ofs(path);
    if (!ofs) {
        throw std::runtime_error("DumpCSV: cannot open " + path);
    }
    for (size_t i = 0; i < cols.size(); ++i) {
        ofs << cols[i] << (i + 1 == cols.size() ? "\n" : ",");
    }
    size_t n = data.empty() ? 0 : data[0].size();
    for (size_t r = 0; r < n; ++r) {
        for (size_t c = 0; c < data.size(); ++c) {
            ofs << data[c][r] << (c + 1 == data.size() ? "\n" : ",");
        }
    }
}

// ---------------- 平台容量查询 ----------------
//
// 设计 (见 runner.h 注释):
//   ACL host 域无法构造 PlatformAscendC (其唯一构造器吃 fe::PlatFormInfos*,
//   仅 gert::TilingContext 能给), 所以走 aclrtGetSocName() + SoC 表的方案.
//   表里的数值来自官方 Ascend C 规格 (Atlas A2 训练 / 推理 dav-c220 cube/vec arch),
//   与 SDK 内 PlatformAscendC::GetCoreMemSize 返回值一致 — 都是同一份硬件 spec.
//
// 当前覆盖: Ascend910B1/B2/B3/B4 (dav-c220 cube+vec 同款), Ascend310P1/P3 (dav-m200).
// 若 SoC 不在表内, 退到 fallback_kb (即调用方传入的文档声明值).

namespace {
struct SocCaps {
    const char* prefix;   // aclrtGetSocName 返回值前缀匹配
    uint32_t ub_kb;
    uint32_t l1_kb;
    uint32_t l0a_kb;
    uint32_t l0b_kb;
    uint32_t l0c_kb;
};

// 官方 spec 表 (按前缀最长优先匹配)
constexpr SocCaps kSocTable[] = {
    // Atlas A2 训练/推理 — dav-c220 cube+vec, 一组 AIC=L1 512KB + L0A/B 64KB + L0C 128KB
    // 配一组 AIV=UB 192KB
    {"Ascend910B", 192, 512, 64, 64, 128},
    // Ascend 310P (dav-m200, Atlas 300I/I Pro): UB 256KB, L1 1024KB, L0A/B 64KB, L0C 256KB
    {"Ascend310P", 256, 1024, 64, 64, 256},
};

const SocCaps* MatchSoc(const char* socName) {
    if (socName == nullptr) { return nullptr; }
    // 选最长前缀匹配
    const SocCaps* best = nullptr;
    size_t bestLen = 0;
    for (const auto& e : kSocTable) {
        size_t L = std::strlen(e.prefix);
        if (std::strncmp(socName, e.prefix, L) == 0 && L > bestLen) {
            best = &e;
            bestLen = L;
        }
    }
    return best;
}

uint32_t PickField(const SocCaps& c, CoreMem mem) {
    switch (mem) {
        case CoreMem::UB:  return c.ub_kb;
        case CoreMem::L1:  return c.l1_kb;
        case CoreMem::L0A: return c.l0a_kb;
        case CoreMem::L0B: return c.l0b_kb;
        case CoreMem::L0C: return c.l0c_kb;
    }
    return 0;
}
}  // namespace

uint32_t QueryCoreMemSizeKB(CoreMem mem, uint32_t fallback_kb,
                            std::string* outSocName) {
    // 1) ACL host runtime 查 SoC name (类比 cudaGetDeviceProperties 给的 device-identity)
    const char* sn = aclrtGetSocName();
    std::string socStr = (sn != nullptr) ? std::string(sn) : std::string();

    // 2) ACL 没返回有效字符串 → 退到环境变量 ASCEND_SOC_VERSION
    if (socStr.empty()) {
        const char* env = std::getenv("ASCEND_SOC_VERSION");
        if (env != nullptr) { socStr = env; }
    }

    if (outSocName != nullptr) {
        *outSocName = socStr.empty() ? "unknown" : socStr;
    }

    if (socStr.empty()) { return fallback_kb; }

    // 3) 查表
    const SocCaps* c = MatchSoc(socStr.c_str());
    if (c == nullptr) {
        std::cerr << "[runner] WARN: SoC '" << socStr
                  << "' not in capacity table, fall back to declared "
                  << fallback_kb << " KB\n";
        return fallback_kb;
    }
    return PickField(*c, mem);
}

}  // namespace mubench
