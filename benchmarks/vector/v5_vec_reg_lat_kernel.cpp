// V5 - 向量寄存器访问延迟 (cycles), 区分读写不可分离 (= ROT=1 依赖延迟)
//      —— device 侧 kernel + launch 包装
//
// 测什么: 向量寄存器访问延迟 = ROT=1 的依赖延迟 (必要时减大 ROT 吞吐平台值得纯访问开销).
//         扫 ROT ∈ {1, 2, 3, 4, 6, 8, 16}, 每档 CHAIN_LEN 次 Add(x[(i+1)%rot], x[i%rot], y, 64)
//         (内层无 PipeBarrier). ROT=1 强 RAW 自累加暴露单 Add 端到端访问延迟;
//         ROT 增大到足够时 RAW 距离把延迟流水隐藏, cycles/Add 趋于平台 (= throughput-bound 间隔),
//         此平台仅作佐证. 读/写不分离: 操作数全是 LocalTensor(UB), in-order forwarding 下读半写半不可分离观测.
// 怎么测:
//   主测段 (cycle_total): 内层 CHAIN_LEN 次 Add, 无 PipeBarrier, RAW 距离 = ROT
//   baseline:             同骨架内层 CHAIN_LEN 次空循环 (LocalTensor src/dst 对称构造,
//                         不调 Add), 扣循环 + operator[] offset 开销
//   分析: (cycle_total - baseline) / CHAIN_LEN = cycles/Add at this ROT
//        ROT=1 的 (cycle - baseline)/CHAIN_LEN = 寄存器访问延迟 (必要时减大 ROT 平台值);
//        画 cycles/Add vs ROT 仅作佐证
// 参考: Jia 2018 (Volta arxiv:1804.06826), Accel-Sim lat_float.h, Mei&Chu 2014
// 防优化: y GM 加载; 末尾把 x[k] (k=0..rot-1) 各取 GetValue(0) sink GM 防 DCE
//
// 输出列(host 侧): rot, cycle_total, baseline  (每个 ROT 重复 numSamples 次)

#include "kernel_operator.h"
#include "../../common/cycle.h"

using namespace AscendC;

constexpr uint32_t V5_SIMD_ELEMS = 64;
constexpr uint32_t V5_CHAIN_LEN  = 1024;
constexpr uint32_t V5_WARMUP     = 8;
constexpr uint32_t V5_MAX_ROT    = 16;

extern "C" __global__ __aicore__ void v5_kernel(GM_ADDR yGm, GM_ADDR cyclesOut, GM_ADDR baselineOut,
                                                GM_ADDR sinkOut,
                                                uint32_t numSamples, uint32_t rot) {
    GlobalTensor<float>    gY;
    GlobalTensor<uint64_t> gmCycles, gmBase;
    GlobalTensor<float>    gmSink;
    gY.SetGlobalBuffer((__gm__ float*)yGm, V5_SIMD_ELEMS);
    gmCycles.SetGlobalBuffer((__gm__ uint64_t*)cyclesOut, numSamples);
    gmBase.SetGlobalBuffer((__gm__ uint64_t*)baselineOut, numSamples);
    gmSink.SetGlobalBuffer((__gm__ float*)sinkOut, numSamples * V5_MAX_ROT);

    if (GetBlockIdx() != 0) { return; }

    TPipe pipe;
    TBuf<TPosition::VECCALC> bX, bY;
    // 一次按 MAX_ROT 分配, 不同 ROT 共用大 buffer (MAX_ROT=16 × 64 floats = 4 KB UB)
    pipe.InitBuffer(bX, V5_MAX_ROT * V5_SIMD_ELEMS * sizeof(float));
    pipe.InitBuffer(bY, V5_SIMD_ELEMS * sizeof(float));
    LocalTensor<float> x = bX.Get<float>();
    LocalTensor<float> y = bY.Get<float>();

    DataCopyExtParams cp{1, V5_SIMD_ELEMS * sizeof(float), 0, 0, 0};
    DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
    DataCopyPad(y, gY, cp, pad);
    mubench::SyncCrossPipe<HardEvent::MTE2_V>();

    Duplicate(x, 0.0f, V5_MAX_ROT * V5_SIMD_ELEMS);
    PipeBarrier<PIPE_V>();

    for (uint32_t i = 0; i < V5_WARMUP; i++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        (void)(t1 - t0);
    }

    // baseline: 同骨架 CHAIN_LEN 次空循环, 内层对称构造 src/dst LocalTensor (同 V4/C2/C3)
    // 扣循环 + operator[] offset 开销, 主测 - baseline 才是纯 Add 吞吐
    for (uint32_t s = 0; s < numSamples; s++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t i = 0; i < V5_CHAIN_LEN; i++) {
            uint32_t src = (i % rot) * V5_SIMD_ELEMS;  // 与主测同款非 volatile
            uint32_t dst = ((i + 1) % rot) * V5_SIMD_ELEMS;
            (void)src; (void)dst;
            LocalTensor<float> srcDummy = x[src];
            LocalTensor<float> dstDummy = x[dst];
            (void)srcDummy; (void)dstDummy;
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmBase.SetValue(s, t1 - t0);
    }

    // 主测: ROT-rotated chain, Add(x[(i+1)%rot], x[i%rot], y) 无 PipeBarrier
    // RAW 距离 = ROT, 当 ROT ≥ pipeline depth 时延迟被完全隐藏
    for (uint32_t s = 0; s < numSamples; s++) {
        Duplicate(x, 0.0f, V5_MAX_ROT * V5_SIMD_ELEMS);
        PipeBarrier<PIPE_V>();
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t i = 0; i < V5_CHAIN_LEN; i++) {
            uint32_t src = (i % rot) * V5_SIMD_ELEMS;
            uint32_t dst = ((i + 1) % rot) * V5_SIMD_ELEMS;
            LocalTensor<float> xs = x[src];
            LocalTensor<float> xd = x[dst];
            Add(xd, xs, y, V5_SIMD_ELEMS);
            // 故意不加 PipeBarrier - 让 RAW 距离 = ROT 把延迟流水隐藏
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmCycles.SetValue(s, t1 - t0);
        // 防 DCE: 把所有 x[k] (k=0..rot-1) 各取 GetValue(0) sink GM
        for (uint32_t r = 0; r < rot; r++) {
            gmSink.SetValue(s * V5_MAX_ROT + r, x.GetValue(r * V5_SIMD_ELEMS));
        }
    }
}

// ---- host 可调用的 launch 包装 (内核调用符 <<<>>> 只能在此 device 编译单元里用) ----
#ifndef ASCENDC_CPU_DEBUG
void v5_do(uint32_t blockDim, void* stream, uint8_t* yGm, uint8_t* cyclesOut,
           uint8_t* baselineOut, uint8_t* sinkOut, uint32_t numSamples, uint32_t rot) {
    v5_kernel<<<blockDim, nullptr, stream>>>(yGm, cyclesOut, baselineOut, sinkOut, numSamples, rot);
}
#endif
