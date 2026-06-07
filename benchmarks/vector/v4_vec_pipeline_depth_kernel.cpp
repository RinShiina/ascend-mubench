// V4 - 向量流水线深度 (条) —— device 侧 kernel + launch 包装
//
// 测什么: Vector pipe 同时可在飞的独立指令上限 = 流水线深度
// 怎么测: 扫 K ∈ {1,2,4,8,16,32} 条独立 LocalTensor xi (每条只有自己的 RAW),
//         CHAIN_LEN 步无 PipeBarrier (吞吐模式), 测 cycle;
//         若 K ≤ depth, cycle ≈ CHAIN_LEN * L_v / K (近似线性下降);
//         K > depth 后 cycle 不再下降 → 拐点 = depth
//         baseline 跑同长度空循环 (无 op) 扣循环骨架
// 为什么这样设计: 把 V3 的 LANES 当参数扫, 找拐点
// 防优化: y 从 GM 加载; 末尾每条 xi GetValue(0) sink 到 GM
//
// 输出列(host 侧): K, cycle_total, baseline  (每个 K 重复 numSamples 次)

#include "kernel_operator.h"
#include "../../common/cycle.h"

using namespace AscendC;

constexpr uint32_t V4_SIMD_ELEMS = 64;
constexpr uint32_t V4_CHAIN_LEN  = 1024;
constexpr uint32_t V4_WARMUP     = 4;
constexpr uint32_t V4_MAX_K      = 32;

constexpr uint32_t V4_SLOTS_PER_LANE = V4_SIMD_ELEMS;
constexpr uint32_t V4_TOTAL_FLOATS   = V4_MAX_K * V4_SLOTS_PER_LANE;

extern "C" __global__ __aicore__ void v4_kernel(GM_ADDR yGm, GM_ADDR cyclesOut, GM_ADDR baselineOut,
                                                GM_ADDR sinkOut, uint32_t numSamples, uint32_t K) {
    GlobalTensor<float>    gY;
    GlobalTensor<uint64_t> gmCycles, gmBase;
    GlobalTensor<float>    gmSink;
    gY.SetGlobalBuffer((__gm__ float*)yGm, V4_SIMD_ELEMS);
    gmCycles.SetGlobalBuffer((__gm__ uint64_t*)cyclesOut, numSamples);
    gmBase.SetGlobalBuffer((__gm__ uint64_t*)baselineOut, numSamples);
    gmSink.SetGlobalBuffer((__gm__ float*)sinkOut, numSamples * V4_MAX_K);

    if (GetBlockIdx() != 0) { return; }

    TPipe pipe;
    TBuf<TPosition::VECCALC> bufX, bufY;
    pipe.InitBuffer(bufX, V4_TOTAL_FLOATS * sizeof(float));
    pipe.InitBuffer(bufY, V4_SIMD_ELEMS * sizeof(float));
    LocalTensor<float> x = bufX.Get<float>();
    LocalTensor<float> y = bufY.Get<float>();

    DataCopyExtParams cp{1, V4_SIMD_ELEMS * sizeof(float), 0, 0, 0};
    DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
    DataCopyPad(y, gY, cp, pad);
    mubench::SyncCrossPipe<HardEvent::MTE2_V>();

    Duplicate(x, 0.0f, V4_TOTAL_FLOATS);
    PipeBarrier<PIPE_V>();

    for (uint32_t i = 0; i < V4_WARMUP; i++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        (void)(t1 - t0);
    }

    // baseline: 同骨架 CHAIN_LEN × K 双层空循环 (内层 K-fold 与主测对齐),
    // 扣掉外层 + 内层 K-fold 循环骨架, 主测 - baseline 才是纯 Add 吞吐
    for (uint32_t s = 0; s < numSamples; s++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t i = 0; i < V4_CHAIN_LEN; i++) {
            for (uint32_t lane = 0; lane < K; lane++) {
                uint32_t off = lane * V4_SLOTS_PER_LANE;  // 与主测同款非 volatile (主测: LocalTensor xi = x[lane*SLOTS_PER_LANE])
                (void)off;
                LocalTensor<float> dummy = x[lane * V4_SLOTS_PER_LANE];  // 对称主测 operator[] 构造开销 (同 C2/C3)
                (void)dummy;
            }
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmBase.SetValue(s, t1 - t0);
    }

    for (uint32_t s = 0; s < numSamples; s++) {
        Duplicate(x, 0.0f, V4_TOTAL_FLOATS);
        PipeBarrier<PIPE_V>();
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t i = 0; i < V4_CHAIN_LEN; i++) {
            for (uint32_t lane = 0; lane < K; lane++) {
                LocalTensor<float> xi = x[lane * V4_SLOTS_PER_LANE];
                Add(xi, xi, y, V4_SIMD_ELEMS);
            }
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmCycles.SetValue(s, t1 - t0);
        for (uint32_t lane = 0; lane < K; lane++) {
            gmSink.SetValue(s * V4_MAX_K + lane, x.GetValue(lane * V4_SLOTS_PER_LANE));
        }
    }
}

// ---- host 可调用的 launch 包装 (内核调用符 <<<>>> 只能在此 device 编译单元里用) ----
#ifndef ASCENDC_CPU_DEBUG
void v4_do(uint32_t blockDim, void* stream, uint8_t* yGm, uint8_t* cyclesOut,
           uint8_t* baselineOut, uint8_t* sinkOut, uint32_t numSamples, uint32_t K) {
    v4_kernel<<<blockDim, nullptr, stream>>>(yGm, cyclesOut, baselineOut, sinkOut, numSamples, K);
}
#endif
