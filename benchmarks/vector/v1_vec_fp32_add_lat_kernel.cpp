// V1 - FP32 向量加法延迟 (cycles) —— device 侧 kernel + launch 包装
//
// 测什么: 单条 Vector FP32 Add 指令 (1 SIMD = 256B = 64 elem) 端到端延迟
// 怎么测: 同一 LocalTensor<float> x 自加 y (Add(x, x, y, 64)) 形成强 RAW;
//         y 从 GM 加载, 编译器无法把 x = k * x 折叠成 Muls;
//         每条 Add 后 PipeBarrier<PIPE_V> 强制串行化, 阻断流水重叠;
//         latency = (cycle_total - baseline) / CHAIN_LEN
// 为什么这样设计:
//   - PIPE_V 串行化保证两条 Add 之间无 issue 重叠;
//   - x = x + y 同 buf RAW, dep chain 真实存在;
//   - baseline 跑 CHAIN_LEN 次"空 PipeBarrier<PIPE_V>", 把每个 barrier 自身开销
//     与循环 / FenceAll 一起扣掉, cycle_total - baseline = 纯 Add 延迟
// 防优化: y 从 GM 加载 (DataCopyPad); 累加器 x 最终 SinkToGM (取 x[0])
//
// 输出列(host 侧): cycle_total, baseline

#include "kernel_operator.h"
#include "../../common/cycle.h"

using namespace AscendC;

constexpr uint32_t V1_SIMD_ELEMS = 64;
constexpr uint32_t V1_CHAIN_LEN  = 1024;
constexpr uint32_t V1_WARMUP     = 8;

extern "C" __global__ __aicore__ void v1_kernel(GM_ADDR yGm, GM_ADDR cyclesOut, GM_ADDR baselineOut,
                                                GM_ADDR sinkOut, uint32_t numSamples) {
    GlobalTensor<float>    gY;
    GlobalTensor<uint64_t> gmCycles, gmBase;
    GlobalTensor<float>    gmSink;
    gY.SetGlobalBuffer((__gm__ float*)yGm, V1_SIMD_ELEMS);
    gmCycles.SetGlobalBuffer((__gm__ uint64_t*)cyclesOut, numSamples);
    gmBase.SetGlobalBuffer((__gm__ uint64_t*)baselineOut, numSamples);
    gmSink.SetGlobalBuffer((__gm__ float*)sinkOut, numSamples);

    if (GetBlockIdx() != 0) { return; }

    TPipe pipe;
    TBuf<TPosition::VECCALC> bufX, bufY;
    pipe.InitBuffer(bufX, V1_SIMD_ELEMS * sizeof(float));
    pipe.InitBuffer(bufY, V1_SIMD_ELEMS * sizeof(float));
    LocalTensor<float> x = bufX.Get<float>();
    LocalTensor<float> y = bufY.Get<float>();

    // y 从 GM 加载 (DCE 防护: 编译器不知道 y 内容)
    DataCopyExtParams cp{1, V1_SIMD_ELEMS * sizeof(float), 0, 0, 0};
    DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
    DataCopyPad(y, gY, cp, pad);
    mubench::SyncCrossPipe<HardEvent::MTE2_V>();

    Duplicate(x, 0.0f, V1_SIMD_ELEMS);
    PipeBarrier<PIPE_V>();

    for (uint32_t i = 0; i < V1_WARMUP; i++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        (void)(t1 - t0);
    }

    // baseline: CHAIN_LEN 次空 PipeBarrier<PIPE_V> (不 Add), 扣掉 barrier 自身开销
    for (uint32_t s = 0; s < numSamples; s++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t i = 0; i < V1_CHAIN_LEN; i++) {
            PipeBarrier<PIPE_V>();
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmBase.SetValue(s, t1 - t0);
    }

    // 主测: x = x + y RAW chain
    for (uint32_t s = 0; s < numSamples; s++) {
        Duplicate(x, 0.0f, V1_SIMD_ELEMS);
        PipeBarrier<PIPE_V>();
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t i = 0; i < V1_CHAIN_LEN; i++) {
            Add(x, x, y, V1_SIMD_ELEMS);
            PipeBarrier<PIPE_V>();
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmCycles.SetValue(s, t1 - t0);
        // SinkToGM: 把 x[0] 写出 GM (单格 cross-pipe 不需要 flag, GetValue 在 PIPE_S)
        gmSink.SetValue(s, x.GetValue(0));
    }
}

// ---- host 可调用的 launch 包装 (内核调用符 <<<>>> 只能在此 device 编译单元里用) ----
#ifndef ASCENDC_CPU_DEBUG
void v1_do(uint32_t blockDim, void* stream, uint8_t* yGm, uint8_t* cyclesOut,
           uint8_t* baselineOut, uint8_t* sinkOut, uint32_t numSamples) {
    v1_kernel<<<blockDim, nullptr, stream>>>(yGm, cyclesOut, baselineOut, sinkOut, numSamples);
}
#endif
