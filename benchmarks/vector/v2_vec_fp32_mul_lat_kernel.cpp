// V2 - FP32 向量乘法延迟 (cycles) —— device 侧 kernel + launch 包装
//
// 测什么: 单条 Vector FP32 Mul 指令 (64 elem) 端到端延迟
// 怎么测: 同 V1, 把 Add 换成 Mul; x = x * y, y 从 GM 加载 (= 全 1.0 的小扰动),
//         dep chain 强 RAW; baseline 跑 CHAIN_LEN 次空 PipeBarrier<PIPE_V>
// 为什么这样设计: Mul / Add 走相同 Vector pipe 但物理乘法单元延迟可能不同;
//                 y 从 GM 加载防 Mul-by-constant 化简
// 防优化: y GM 加载; x SinkToGM
//
// 输出列(host 侧): cycle_total, baseline

#include "kernel_operator.h"
#include "../../common/cycle.h"

using namespace AscendC;

constexpr uint32_t V2_SIMD_ELEMS = 64;
constexpr uint32_t V2_CHAIN_LEN  = 1024;
constexpr uint32_t V2_WARMUP     = 8;

extern "C" __global__ __aicore__ void v2_kernel(GM_ADDR yGm, GM_ADDR cyclesOut, GM_ADDR baselineOut,
                                                GM_ADDR sinkOut, uint32_t numSamples) {
    GlobalTensor<float>    gY;
    GlobalTensor<uint64_t> gmCycles, gmBase;
    GlobalTensor<float>    gmSink;
    gY.SetGlobalBuffer((__gm__ float*)yGm, V2_SIMD_ELEMS);
    gmCycles.SetGlobalBuffer((__gm__ uint64_t*)cyclesOut, numSamples);
    gmBase.SetGlobalBuffer((__gm__ uint64_t*)baselineOut, numSamples);
    gmSink.SetGlobalBuffer((__gm__ float*)sinkOut, numSamples);

    if (GetBlockIdx() != 0) { return; }

    TPipe pipe;
    TBuf<TPosition::VECCALC> bufX, bufY;
    pipe.InitBuffer(bufX, V2_SIMD_ELEMS * sizeof(float));
    pipe.InitBuffer(bufY, V2_SIMD_ELEMS * sizeof(float));
    LocalTensor<float> x = bufX.Get<float>();
    LocalTensor<float> y = bufY.Get<float>();

    DataCopyExtParams cp{1, V2_SIMD_ELEMS * sizeof(float), 0, 0, 0};
    DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
    DataCopyPad(y, gY, cp, pad);
    mubench::SyncCrossPipe<HardEvent::MTE2_V>();

    Duplicate(x, 1.0f, V2_SIMD_ELEMS);
    PipeBarrier<PIPE_V>();

    for (uint32_t i = 0; i < V2_WARMUP; i++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        (void)(t1 - t0);
    }

    for (uint32_t s = 0; s < numSamples; s++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t i = 0; i < V2_CHAIN_LEN; i++) {
            PipeBarrier<PIPE_V>();
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmBase.SetValue(s, t1 - t0);
    }

    for (uint32_t s = 0; s < numSamples; s++) {
        Duplicate(x, 1.0f, V2_SIMD_ELEMS);
        PipeBarrier<PIPE_V>();
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t i = 0; i < V2_CHAIN_LEN; i++) {
            Mul(x, x, y, V2_SIMD_ELEMS);
            PipeBarrier<PIPE_V>();
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmCycles.SetValue(s, t1 - t0);
        gmSink.SetValue(s, x.GetValue(0));
    }
}

// ---- host 可调用的 launch 包装 (内核调用符 <<<>>> 只能在此 device 编译单元里用) ----
#ifndef ASCENDC_CPU_DEBUG
void v2_do(uint32_t blockDim, void* stream, uint8_t* yGm, uint8_t* cyclesOut,
           uint8_t* baselineOut, uint8_t* sinkOut, uint32_t numSamples) {
    v2_kernel<<<blockDim, nullptr, stream>>>(yGm, cyclesOut, baselineOut, sinkOut, numSamples);
}
#endif
