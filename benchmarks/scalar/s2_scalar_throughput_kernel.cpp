// S2 - 标量吞吐率 (ops/cycle) —— device 侧 kernel + launch 包装
//
// 测什么: Scalar pipe 在无 RAW 依赖时单 cycle 能 retire 多少条标量加法
// 怎么测: LANES 条互相独立的累加器同时跑, 各自跟 seed (GM 加载) 累加;
//         若 Scalar 是单发射 → ops/cycle ≈ 1; 多发射 → > 1
//         per-op = cycle_total / (LANES * CHAIN_LEN)  —— 不减 baseline
//         稳态加法流水里, baseline 那条纯取数空循环 (da = sd[i&15], 单 load)
//         与主测 4 条 add 不等价: load≠add, pipe 占用不同, 相减会系统性偏置;
//         循环/取数骨架摊到 LANES*CHAIN_LEN 条上趋于零, 直接除总指令数更准
// 为什么这样设计: 多条独立 acc 间无 RAW, 编译器/硬件可调度交叠;
//                 seed 从 GM 加载, 编译器无法把 + seed 化简成常量增量
// 防优化: 所有 LANES 累加器都 SinkToGM(sum)
//
// 输出列(host 侧): cycle_total, baseline (baseline 恒 0, 保留列对齐)

#include "kernel_operator.h"
#include "../../common/cycle.h"

using namespace AscendC;

constexpr uint32_t S2_CHAIN_LEN = 1024;
constexpr uint32_t S2_WARMUP    = 16;
constexpr uint32_t S2_LANES     = 4;

extern "C" __global__ __aicore__ void s2_kernel(GM_ADDR seedGm, GM_ADDR cyclesOut,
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

    TPipe pipe;
    TBuf<TPosition::VECCALC> bufUB;
    pipe.InitBuffer(bufUB, 64);  // 64B 容纳 16 个 int32
    LocalTensor<int32_t> ub = bufUB.Get<int32_t>();
    DataCopyExtParams cp{1, sizeof(int32_t) * 16, 0, 0, 0};
    DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
    DataCopyPad(ub, gSeed, cp, pad);
    mubench::SyncCrossPipe<HardEvent::MTE2_S>();
    // 16 个伪随机 seed (运行时不可知) → 阻止 SCEV strength reduction
    int64_t sd[16];
    for (uint32_t k = 0; k < 16; k++) sd[k] = (int64_t)ub.GetValue(k);
    int64_t seed = sd[0];

    for (uint32_t i = 0; i < S2_WARMUP; i++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        (void)(t1 - t0);
    }

    // baseline 列恒 0: throughput 直接 cycle_total/(LANES*CHAIN_LEN), 不做空循环扣减
    //   (纯取数空循环 da=sd[i&15] 与稳态 4-add 流水不等价, load≠add, 相减系统性偏置)
    for (uint32_t s = 0; s < numSamples; s++) {
        gmBase.SetValue(s, 0);
    }

    // 主测: LANES 条独立累加器并行, 每轮 += sd[i&15] (GM 加载的伪随机)
    //   sd[i&15] 编译期不可知 → SCEV 无法把累加推成闭式和
    for (uint32_t s = 0; s < numSamples; s++) {
        int64_t a = seed, b = seed + 1, c = seed + 2, d = seed + 3;
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t i = 0; i < S2_CHAIN_LEN; i++) {
            int64_t mut = sd[i & 15];
            a = a + mut;
            b = b + mut;
            c = c + mut;
            d = d + mut;
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmCycles.SetValue(s, t1 - t0);
        mubench::SinkToGM<int64_t>(gmSink, s, a + b + c + d);
    }
}

// ---- host 可调用的 launch 包装 (内核调用符 <<<>>> 只能在此 device 编译单元里用) ----
#ifndef ASCENDC_CPU_DEBUG
void s2_do(uint32_t blockDim, void* stream, uint8_t* seedGm, uint8_t* cyclesOut,
           uint8_t* baselineOut, uint8_t* sinkOut, uint32_t numSamples) {
    s2_kernel<<<blockDim, nullptr, stream>>>(seedGm, cyclesOut, baselineOut, sinkOut, numSamples);
}
#endif
