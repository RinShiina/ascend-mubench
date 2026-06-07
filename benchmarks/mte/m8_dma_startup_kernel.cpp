// M8 - DMA 启动开销 (cycles) —— device 侧 kernel + launch 包装
//
// 测什么: 单次 DataCopy 的固定启动开销 α vs 数据相关斜率 β
// 怎么测:
//   chain mode: 各 size n ∈ {1, 2, 4, 8, 16, 64, 256, 1024, 4096} half (即 2B..8KB),
//               REPEATS 次 DataCopyPad(ub, gSrc, n half), PipeBarrier<PIPE_MTE2> 串行;
//               每行 CSV (size_halfs=n, cycle_total) 给 analyze.py 做最小二乘
//               cycle ≈ a + b * n → a = 启动开销
//   baseline 同骨架: 跑同款 offset uint64 取模算式 + 空 PipeBarrier<PIPE_MTE2>, 但不发
//   DataCopyPad → 减去后 α 不含 offset scalar 算式余量, 只剩 DMA 真启动开销
//   小尺寸 (n=1..8) 让 b·n 项很小, 更好分离 α
// 防优化: 每次后 sink ub[0] 到 GM; src 每次跳 (r * stride) % srcCap, srcCap = 384MB = 2x L2
//         (910B L2≈192MB), stride = srcCap/REPEATS = 6MB; walk window = 64*6MB = 384MB ≫ L2
//         → 64 次循环不可能全部命中 L2, α 是真 HBM 启动开销
//
// 输出: results/raw/m8_dma_startup.csv 列 size_halfs, cycle_total, repeats, baseline

#include "kernel_operator.h"
#include "../../common/cycle.h"

using namespace AscendC;

constexpr uint32_t M8_REPEATS = 64;
constexpr uint32_t M8_WARMUP  = 4;

extern "C" __global__ __aicore__ void m8_kernel(GM_ADDR srcGm,
                                                GM_ADDR cyclesOut, GM_ADDR baseOut, GM_ADDR sinkOut,
                                                uint32_t numSamples, uint32_t halfCount,
                                                uint32_t bufHalfs, uint32_t srcCapHalfs) {
    GlobalTensor<half>     gSrc;
    GlobalTensor<uint64_t> gmCycles, gmBase;
    GlobalTensor<half>     gSink;
    gSrc.SetGlobalBuffer((__gm__ half*)srcGm, srcCapHalfs);
    gmCycles.SetGlobalBuffer((__gm__ uint64_t*)cyclesOut, numSamples);
    gmBase.SetGlobalBuffer((__gm__ uint64_t*)baseOut, numSamples);
    gSink.SetGlobalBuffer((__gm__ half*)sinkOut, numSamples);

    if (GetBlockIdx() != 0) { return; }

    TPipe pipe;
    TBuf<TPosition::VECCALC> bufUB;
    // 至少分配 16 half (32B 最小粒度); 小 size 用 16 拍齐
    uint32_t allocHalfs = bufHalfs < 16 ? 16 : bufHalfs;
    pipe.InitBuffer(bufUB, allocHalfs * sizeof(half));
    LocalTensor<half> ub = bufUB.Get<half>();

    for (uint32_t i = 0; i < M8_WARMUP; i++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        (void)(t1 - t0);
    }

    // baseline 与主测段结构对称: 同样跑 REPEATS 次 offset scalar 算式 + 空 PipeBarrier,
    //   但不发 DataCopyPad. 这样主测段减 baseline 时, offset 计算与循环骨架开销被对称扣除,
    //   拟合出的 α 只含 DMA 真启动开销 (否则 α 里混入了每轮 uint64 取模算式的 scalar 余量)
    uint32_t baseStrideMin = srcCapHalfs / 64u;
    uint32_t baseStepHalfs = (halfCount > baseStrideMin) ? halfCount : baseStrideMin;
    for (uint32_t s = 0; s < numSamples; s++) {
        volatile uint32_t offSink = 0;
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t r = 0; r < M8_REPEATS; r++) {
            uint32_t off = (uint32_t)(((uint64_t)s * 7919u + (uint64_t)r) * (uint64_t)baseStepHalfs % srcCapHalfs);
            offSink = off;   // volatile 防 DCE, 不发 DataCopyPad
            PipeBarrier<PIPE_MTE2>();
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmBase.SetValue(s, t1 - t0);
    }

    // 防 L2/Cache 命中: src 每次 DataCopyPad 走不同 GM 偏移
    //   每轮 r 偏移 (r * stride) % srcCapHalfs, srcCap = 384MB ≥ 2x L2(192MB) →
    //   连续 REPEATS=64 次走完整 srcCap, 不可能落在同一 L2 行
    for (uint32_t s = 0; s < numSamples; s++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
        DataCopyExtParams cp{1, static_cast<uint32_t>(halfCount * sizeof(half)), 0, 0, 0};
        DataCopyPadExtParams<half> pad{false, 0, 0, 0};
        // 防 L2 命中: stride = srcCap/REPEATS = 384MB/64 = 6MB per step,
        //   walk window = 64*6MB = 384MB ≫ L2(192MB) → 真正暴露 HBM 启动开销
        // 样本去相关: 把 sample 号 s 也混入 offset, 让每个 sample 走不同的 64 个 offset.
        //   若 off 只依赖 r, 则所有 64 个 sample 重复访问同 64 个 offset →
        //   sample 2 起全部 L2 命中 → α 中位数被 63/64 个 hit 样本拉低, 低估真启动开销.
        //   7919 是 1000-10000 区间的素数, s * 7919 让不同 sample 起点错开, 整体
        //   walk window 仍 = 64 stepHalfs ≫ L2, 不破坏 anti-L2 性质.
        uint32_t strideMin = srcCapHalfs / 64u;  // = 384MB/64 = 6MB per step
        uint32_t stepHalfs = (halfCount > strideMin) ? halfCount : strideMin;
#pragma unroll 1
        for (uint32_t r = 0; r < M8_REPEATS; r++) {
            // 强制 uint64_t 算术防中间溢出. s≤numSamples=64, r≤REPEATS=64, stepHalfs ≤ 3M halfs;
            //   原 uint32 表达式中间值 (s*7919+r)*stepHalfs 最大 ≈ 5e5 × 3e6 = 1.5e12 ≫ uint32 max 4.29e9,
            //   uint32 中间溢出会让 off 集合不再均匀, anti-L2 严格性下降. (uint64_t) cast 后无溢出.
            uint32_t off = (uint32_t)(((uint64_t)s * 7919u + (uint64_t)r) * (uint64_t)stepHalfs % srcCapHalfs);
            DataCopyPad(ub, gSrc[off], cp, pad);
            PipeBarrier<PIPE_MTE2>();
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmCycles.SetValue(s, t1 - t0);
        gSink.SetValue(s, ub.GetValue(0));
    }
}

// ---- host 可调用的 launch 包装 (内核调用符 <<<>>> 只能在此 device 编译单元里用) ----
#ifndef ASCENDC_CPU_DEBUG
void m8_do(uint32_t blockDim, void* stream, uint8_t* srcGm,
           uint8_t* cyclesOut, uint8_t* baseOut, uint8_t* sinkOut,
           uint32_t numSamples, uint32_t halfCount,
           uint32_t bufHalfs, uint32_t srcCapHalfs) {
    m8_kernel<<<blockDim, nullptr, stream>>>(srcGm, cyclesOut, baseOut, sinkOut,
                                             numSamples, halfCount, bufHalfs, srcCapHalfs);
}
#endif
