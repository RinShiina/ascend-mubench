// V3 - 向量吞吐率 (ops/cycle) —— device 侧 kernel + launch 包装
//
// 测什么: 无依赖时 Vector pipe 平均每 cycle 发射多少条 FP32 Adds (64 elem 一条)
// 怎么测: LANES 条独立 LocalTensor (x0..xL-1), 每轮 Adds(xi, xi, sd[i&15], 64);
//         循环内无 PipeBarrier, 让流水重叠; CHAIN_LEN 步后读 cycle;
//         per-op = cycle_total / (LANES * CHAIN_LEN)  —— 不减 baseline
//         直接除总指令数: 稳态 Adds 流水里 FenceAll/循环骨架开销摊到 LANES*CHAIN_LEN
//         条上趋于零, 减一个不等价的空循环 baseline 反而引入系统性偏差
// 为什么这样设计: LANES 条独立 xi 之间无 RAW, 编译器可调度重叠;
//                 标量 sd[i&15] 来自 GM 加载 (16 个伪随机), 编译期不可知 → SCEV 失效
// 防优化: 每个 lane 末尾 sink x[0] 写 GM
//
// 输出列(host 侧): cycle_total, baseline (baseline 恒 0, 保留列对齐)

#include "kernel_operator.h"
#include "../../common/cycle.h"

using namespace AscendC;

constexpr uint32_t V3_SIMD_ELEMS = 64;
constexpr uint32_t V3_CHAIN_LEN  = 1024;
constexpr uint32_t V3_WARMUP     = 8;
constexpr uint32_t V3_LANES      = 4;

extern "C" __global__ __aicore__ void v3_kernel(GM_ADDR seedGm, GM_ADDR cyclesOut, GM_ADDR baselineOut,
                                                GM_ADDR sinkOut, uint32_t numSamples) {
    GlobalTensor<float>    gSeed;
    GlobalTensor<uint64_t> gmCycles, gmBase;
    GlobalTensor<float>    gmSink;
    gSeed.SetGlobalBuffer((__gm__ float*)seedGm, 16);
    gmCycles.SetGlobalBuffer((__gm__ uint64_t*)cyclesOut, numSamples);
    gmBase.SetGlobalBuffer((__gm__ uint64_t*)baselineOut, numSamples);
    gmSink.SetGlobalBuffer((__gm__ float*)sinkOut, numSamples * V3_LANES);

    if (GetBlockIdx() != 0) { return; }

    TPipe pipe;
    TBuf<TPosition::VECCALC> bX0, bX1, bX2, bX3, bSeed;
    pipe.InitBuffer(bX0, V3_SIMD_ELEMS * sizeof(float));
    pipe.InitBuffer(bX1, V3_SIMD_ELEMS * sizeof(float));
    pipe.InitBuffer(bX2, V3_SIMD_ELEMS * sizeof(float));
    pipe.InitBuffer(bX3, V3_SIMD_ELEMS * sizeof(float));
    pipe.InitBuffer(bSeed, 64);  // 64B = 16 个 float seed
    LocalTensor<float> x0    = bX0.Get<float>();
    LocalTensor<float> x1    = bX1.Get<float>();
    LocalTensor<float> x2    = bX2.Get<float>();
    LocalTensor<float> x3    = bX3.Get<float>();
    LocalTensor<float> ubSd  = bSeed.Get<float>();

    DataCopyExtParams cp{1, sizeof(float) * 16, 0, 0, 0};
    DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
    DataCopyPad(ubSd, gSeed, cp, pad);
    // 同步 MTE2 → S 后, 把 16 个 GM seed 落到 scalar 寄存器
    // 主测段每轮取 sd[i&15] 当 Adds 的标量参数, 编译期不可知 → 阻止 SCEV 把
    // throughput chain 折叠成单条乘加
    mubench::SyncCrossPipe<HardEvent::MTE2_S>();
    float sd[16];
    for (uint32_t k = 0; k < 16; k++) sd[k] = ubSd.GetValue(k);

    for (uint32_t i = 0; i < V3_WARMUP; i++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        (void)(t1 - t0);
    }

    // baseline 列恒 0: throughput 直接 cycle_total/(LANES*CHAIN_LEN), 不做空循环扣减
    //   (空循环骨架与稳态 Adds 流水不等价, 相减会系统性偏置)
    for (uint32_t s = 0; s < numSamples; s++) {
        gmBase.SetValue(s, 0);
    }

    // 主测: Adds 标量取自 sd[i&15] (16 个 GM 加载伪随机), 编译期不可知 →
    //   SCEV 无法把吞吐 chain 折叠成闭式乘加
    for (uint32_t s = 0; s < numSamples; s++) {
        Duplicate(x0, 0.0f, V3_SIMD_ELEMS);
        Duplicate(x1, 0.0f, V3_SIMD_ELEMS);
        Duplicate(x2, 0.0f, V3_SIMD_ELEMS);
        Duplicate(x3, 0.0f, V3_SIMD_ELEMS);
        PipeBarrier<PIPE_V>();
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t i = 0; i < V3_CHAIN_LEN; i++) {
            float mut = sd[i & 15];
            Adds(x0, x0, mut, V3_SIMD_ELEMS);
            Adds(x1, x1, mut, V3_SIMD_ELEMS);
            Adds(x2, x2, mut, V3_SIMD_ELEMS);
            Adds(x3, x3, mut, V3_SIMD_ELEMS);
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmCycles.SetValue(s, t1 - t0);

        gmSink.SetValue(s * V3_LANES + 0, x0.GetValue(0));
        gmSink.SetValue(s * V3_LANES + 1, x1.GetValue(0));
        gmSink.SetValue(s * V3_LANES + 2, x2.GetValue(0));
        gmSink.SetValue(s * V3_LANES + 3, x3.GetValue(0));
    }
}

// ---- host 可调用的 launch 包装 (内核调用符 <<<>>> 只能在此 device 编译单元里用) ----
#ifndef ASCENDC_CPU_DEBUG
void v3_do(uint32_t blockDim, void* stream, uint8_t* seedGm, uint8_t* cyclesOut,
           uint8_t* baselineOut, uint8_t* sinkOut, uint32_t numSamples) {
    v3_kernel<<<blockDim, nullptr, stream>>>(seedGm, cyclesOut, baselineOut, sinkOut, numSamples);
}
#endif
