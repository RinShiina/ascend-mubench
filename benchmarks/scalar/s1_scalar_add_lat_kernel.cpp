// S1 - 标量加法延迟 (cycles) —— device 侧 kernel + launch 包装
//
// 测什么: 单条 Scalar 加法指令从发射到完成的周期数
// 怎么测: 构造长度 CHAIN_LEN 的强依赖链 b = b + sd[i&15], seed 从 GM 加载使编译器静态不可知;
//         前后读 cycle counter, latency = (cycle_total - baseline) / CHAIN_LEN
// 防优化: seed 从 GM DataCopyPad 加载 → 静态不可知; dep chain 末值 SinkToGM 强制保留
//
// 输出列(host 侧): cycle_total, baseline

#include "kernel_operator.h"
#include "../../common/cycle.h"

using namespace AscendC;

constexpr uint32_t S1_CHAIN_LEN = 1024;     // ≥ 1000, 让总时间 ≫ 1 个 50MHz tick
constexpr uint32_t S1_WARMUP    = 16;

extern "C" __global__ __aicore__ void s1_kernel(GM_ADDR seedGm, GM_ADDR cyclesOut,
                                                GM_ADDR baselineOut, GM_ADDR sinkOut,
                                                uint32_t numSamples) {
    GlobalTensor<int32_t>  gSeed;
    GlobalTensor<uint64_t> gmCycles, gmBase;
    GlobalTensor<int64_t>  gmSink;
    gSeed.SetGlobalBuffer((__gm__ int32_t*)seedGm, 16);
    gmCycles.SetGlobalBuffer((__gm__ uint64_t*)cyclesOut, numSamples);
    gmBase.SetGlobalBuffer((__gm__ uint64_t*)baselineOut, numSamples);
    gmSink.SetGlobalBuffer((__gm__ int64_t*)sinkOut, numSamples);

    if (GetBlockIdx() != 0) { return; }

    // 从 GM 加载 16 个 seed 进 scalar 寄存器表 (经 UB 中转); 每轮取 sd[i&15] 运行时不可知 → 阻 SCEV
    TPipe pipe;
    TBuf<TPosition::VECCALC> bufUB;
    pipe.InitBuffer(bufUB, 64);  // 64B 容纳 16 个 int32
    LocalTensor<int32_t> ub = bufUB.Get<int32_t>();
    DataCopyExtParams cp{1, sizeof(int32_t) * 16, 0, 0, 0};   // 64B copy
    DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
    DataCopyPad(ub, gSeed, cp, pad);
    mubench::SyncCrossPipe<HardEvent::MTE2_S>();
    int64_t sd[16];
    for (uint32_t k = 0; k < 16; k++) sd[k] = (int64_t)ub.GetValue(k);
    int64_t seed = sd[0];

    for (uint32_t i = 0; i < S1_WARMUP; i++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        (void)(t1 - t0);
    }

    // baseline: 跟主测同样跑 sd[i&15] 数组取数路径, 但不参与 add; 扣掉数组取数开销
    //   不加 volatile, 与主测 `b = b + sd[i&15]` 非 volatile 对称; idx 模式严格一致 (i & 15)
    for (uint32_t s = 0; s < numSamples; s++) {
        int64_t dummy = 0;
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t i = 0; i < S1_CHAIN_LEN; i++) {
            dummy = sd[i & 15];
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmBase.SetValue(s, t1 - t0);
        gmSink.SetValue(s, dummy);   // 防 dummy 被整个消除
    }

    // 测量: 强 RAW dep chain; sd[i&15] 编译期不可知 → SCEV 无法折叠 chain
    for (uint32_t s = 0; s < numSamples; s++) {
        int64_t b = seed;
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t i = 0; i < S1_CHAIN_LEN; i++) {
            b = b + sd[i & 15];   // RAW: b 依赖前一次
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmCycles.SetValue(s, t1 - t0);
        mubench::SinkToGM<int64_t>(gmSink, s, b);   // 阻止 dep chain 被 DCE
    }
}

// ---- host 可调用的 launch 包装 (内核调用符 <<<>>> 只能在此 device 编译单元里用) ----
#ifndef ASCENDC_CPU_DEBUG
void s1_do(uint32_t blockDim, void* stream, uint8_t* seedGm, uint8_t* cyclesOut,
           uint8_t* baselineOut, uint8_t* sinkOut, uint32_t numSamples) {
    s1_kernel<<<blockDim, nullptr, stream>>>(seedGm, cyclesOut, baselineOut, sinkOut, numSamples);
}
#endif
