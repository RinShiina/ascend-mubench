// Timer probe —— 验证 GetSystemCycle 在当前 SoC 上是否真的"走表"(counter advancing)
//                + 标定 tick 频率 (上卡只跑一次也能事后反算时间/带宽, 不必为校频再排队)
//
// 两件事:
//   (1) 回读 PROBE_N 个【连续原始 cycle 读数】(raw, 非 delta), 每两次读之间夹不可消除的忙循环。
//       判读: 序列递增 → 计数器走表; 全相等(尤其全 0) → 计数器冻结/未接 (310P/dav_m200 即此)。
//   (2) 频率标定: 用一段足够长的忙循环, 记录这段的 GetSystemCycle 差 calib_delta;
//       host 侧用墙钟量这段真实秒数 → 频率 = calib_delta / wall_sec (与文档 50MHz 对照)。
//       310P 上 calib_delta=0 → host 报 freq=0 (正常, 计数器死); 910B 上给出实测频率。

#include "kernel_operator.h"
#include "../../common/cycle.h"

using namespace AscendC;

constexpr uint32_t PROBE_N     = 16;          // 连续读 16 次
constexpr uint32_t PROBE_BUSY  = 8192;        // 走表探测: 每次读之间的忙活量
constexpr uint32_t CALIB_ITERS = 200000000;   // 频率标定: 长忙循环 (~0.2-0.5s 墙钟, 足够墙钟精确)

extern "C" __global__ __aicore__ void timer_probe_kernel(GM_ADDR rawOut, GM_ADDR calibOut,
                                                          GM_ADDR sinkOut) {
    GlobalTensor<uint64_t> gmRaw, gmCalib;
    GlobalTensor<int64_t>  gmSink;
    gmRaw.SetGlobalBuffer((__gm__ uint64_t*)rawOut, PROBE_N);
    gmCalib.SetGlobalBuffer((__gm__ uint64_t*)calibOut, 1);
    gmSink.SetGlobalBuffer((__gm__ int64_t*)sinkOut, 1);

    if (GetBlockIdx() != 0) { return; }

    int64_t acc = 1;

    // (1) 走表探测: 16 个连续 raw 读数
    for (uint32_t s = 0; s < PROBE_N; s++) {
        mubench::FenceAll();
        uint64_t t = mubench::ReadCycle();
        gmRaw.SetValue(s, t);
#pragma unroll 1
        for (uint32_t i = 0; i < PROBE_BUSY; i++) {
            acc = acc * 1664525 + 1013904223;
        }
    }

    // (2) 频率标定: 长忙循环, 量这段的 cycle 差 (host 配套量墙钟)
    mubench::FenceAll();
    uint64_t c0 = mubench::ReadCycle();
    mubench::FenceAll();
#pragma unroll 1
    for (uint32_t i = 0; i < CALIB_ITERS; i++) {
        acc = acc * 1664525 + 1013904223;
    }
    mubench::FenceAll();
    uint64_t c1 = mubench::ReadCycle();
    gmCalib.SetValue(0, c1 - c0);   // 这段忙循环跨越的 system-cycle tick 数

    gmSink.SetValue(0, acc);        // 阻止两段忙循环被整体优化掉
}

// ---- host 可调用的 launch 包装 ----
#ifndef ASCENDC_CPU_DEBUG
void timer_probe_do(uint32_t blockDim, void* stream, uint8_t* rawOut, uint8_t* calibOut,
                    uint8_t* sinkOut) {
    timer_probe_kernel<<<blockDim, nullptr, stream>>>(rawOut, calibOut, sinkOut);
}
#endif
