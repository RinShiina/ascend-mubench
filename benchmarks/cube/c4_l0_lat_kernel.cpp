// C4 - MTE1 / Fixpipe 通道 issue interval (cycles) —— device 侧 kernel + launch 包装
//       (即 L1→L0A, L1→L0B, L0C→GM 串行 issue 间隔, 端到端 LoadData/Fixpipe 延迟)
//
// 命名澄清: L0A/L0B/L0C 是 staging buffer (fractal 寄存器堆) 不是 cache,
//          scalar pipe 不可寻址, 没有 GPU pointer-chasing 的等价物;
//          本测段测的是 MTE1/Fixpipe 通道的串行 issue 间隔, 不是 buffer 内部读延迟.
// 与 Accel-Sim 对照: GPU `ubench/l1_cache/l1_lat/l1_lat.h:22-83` 测 L1 cache pointer-chasing,
//          物理量是 cache lookup; 本测是 DMA 通道 issue interval, 物理量不同, 不可直接对比.
//
// 测什么: L1→L0A, L1→L0B (PIPE_MTE1), L0C→GM via Fixpipe (PIPE_FIX)
//         在真 RAW dep chain 模式下每条 op 的端到端 cycle
// 怎么测:
//   L0A/L0B: CHAIN_LEN 次 LoadData(l0a, l1a, fractal), dst 固定 l0a[0] / l0b[0]
//            src 固定 l1a / l1b, 每条 LoadData 都覆盖前一条 (无读回前值) → WAW 串行;
//            中间 PipeBarrier<PIPE_MTE1> 串行 issue, 暴露 L1→L0 端到端延迟;
//   L0C:     CHAIN_LEN 次 Fixpipe(gC, l0c, fp) 写同一 GM 偏移 (真 RAW),
//            中间 PipeBarrier<PIPE_FIX> 串行;
//   各自 baseline 用同结构空循环 (空 PipeBarrier<PIPE_MTE1>/<PIPE_FIX>) 扣骨架
//   latency = (cycle_total - baseline) / CHAIN_LEN
// 为什么这样设计:
//   - 单次 LoadData + 双 FenceAll 主要测的是 fence 本身, 改 dep chain 摊薄
//   - chain_len 1024 ≫ 1 个 50MHz tick
//   - dst 固定 (不 round-robin) 才能形成 WAW: 后一条 LoadData 写的字节
//     与前一条相同 (不读回前值), 硬件必须等前一条完成才能开始 → 测的是端到端 latency
//     而不是 PipeBarrier<PIPE_MTE1> 的串行 issue 间隔
// 防优化: src 数据从 GM 加载; LoadData / Fixpipe 是 MTE/FIX 指令编译器不会 DCE
//
// 输出列(host 侧): buf (0=L0A,1=L0B,2=L0C), cycle, baseline

#include "kernel_operator.h"
#include "../../common/cycle.h"

using namespace AscendC;

constexpr uint32_t C4_TILE_HW   = 16;
constexpr uint32_t C4_TILE_HALF = C4_TILE_HW * C4_TILE_HW;          // 256 half = 512B
constexpr uint32_t C4_TILE_FP32 = C4_TILE_HW * C4_TILE_HW;          // 256 float = 1KB
constexpr uint32_t C4_CHAIN_LEN = 1024;
constexpr uint32_t C4_WARMUP    = 4;

// 真 RAW chain: dst 固定一格, 后一条覆盖前一条 → 硬件必须等前一条完成
// L0A/L0B/L0C 都只用 [0] 这一格; 分配 1 个 fractal 即可
constexpr uint32_t C4_L0_SLOTS = 1;
// L0C → GM: Fixpipe dst 也固定写 gC[0] 形成真 RAW
constexpr uint32_t C4_GM_SLOTS = 1;

extern "C" __global__ __aicore__ void c4_kernel(GM_ADDR aGm, GM_ADDR bGm, GM_ADDR cGm,
                                                GM_ADDR cycleL0A, GM_ADDR cycleL0B, GM_ADDR cycleL0C,
                                                GM_ADDR baseMte1, GM_ADDR baseFix, uint32_t numSamples) {
    // 910B(分离架构, dav_c220) 核函数直调缺省按 AIV 下发, 执行 Mmad/LoadData/Fixpipe 会 aicore 异常(507015);
    // 强制 Cube Only. 310P(__CCE_AICORE__==200) 非分离架构, 不需也无此设置 → guard 住不破其编译.
#if __CCE_AICORE__ == 220
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#endif
    GlobalTensor<half>     gA, gB;
    GlobalTensor<float>    gC;
    GlobalTensor<uint64_t> gmA, gmB, gmC, gmBaseMte1, gmBaseFix;
    gA.SetGlobalBuffer((__gm__ half*)aGm, C4_TILE_HALF);
    gB.SetGlobalBuffer((__gm__ half*)bGm, C4_TILE_HALF);
    gC.SetGlobalBuffer((__gm__ float*)cGm, C4_TILE_FP32 * C4_GM_SLOTS);
    gmA.SetGlobalBuffer((__gm__ uint64_t*)cycleL0A, numSamples);
    gmB.SetGlobalBuffer((__gm__ uint64_t*)cycleL0B, numSamples);
    gmC.SetGlobalBuffer((__gm__ uint64_t*)cycleL0C, numSamples);
    gmBaseMte1.SetGlobalBuffer((__gm__ uint64_t*)baseMte1, numSamples);
    gmBaseFix.SetGlobalBuffer((__gm__ uint64_t*)baseFix, numSamples);

    if (GetBlockIdx() != 0) { return; }

    TPipe pipe;
    TBuf<TPosition::A1>  bufL1A;
    TBuf<TPosition::B1>  bufL1B;
    TBuf<TPosition::A2>  bufL0A;
    TBuf<TPosition::B2>  bufL0B;
    TBuf<TPosition::CO1> bufL0C;
    pipe.InitBuffer(bufL1A, C4_TILE_HALF * sizeof(half));
    pipe.InitBuffer(bufL1B, C4_TILE_HALF * sizeof(half));
    pipe.InitBuffer(bufL0A, C4_TILE_HALF * C4_L0_SLOTS * sizeof(half));    // 1 fractal = 512B
    pipe.InitBuffer(bufL0B, C4_TILE_HALF * C4_L0_SLOTS * sizeof(half));    // 1 fractal = 512B
    pipe.InitBuffer(bufL0C, C4_TILE_FP32 * sizeof(float));               // 1KB tile

    LocalTensor<half>  l1a = bufL1A.Get<half>();
    LocalTensor<half>  l1b = bufL1B.Get<half>();
    LocalTensor<half>  l0a = bufL0A.Get<half>();
    LocalTensor<half>  l0b = bufL0B.Get<half>();
    LocalTensor<float> l0c = bufL0C.Get<float>();

    // L1→L0 单 16×16 fractal: repeatTimes=1, srcStride=1, dstGap=0, 不转置
    LoadData2dParams ld;
    ld.repeatTimes = C4_TILE_HALF / 256; ld.srcStride = 1; ld.dstGap = 0; ld.ifTranspose = false;

    DataCopy(l1a, gA, C4_TILE_HALF);
    DataCopy(l1b, gB, C4_TILE_HALF);
    mubench::SyncCrossPipe<HardEvent::MTE2_MTE1>();
    // L1 → L0A/L0B: LoadData 是唯一合法通路 (PIPE_MTE1)
    LoadData(l0a, l1a, ld);
    LoadData(l0b, l1b, ld);
    mubench::SyncCrossPipe<HardEvent::MTE1_M>();
    {
        MmadParams p; p.m = C4_TILE_HW; p.n = C4_TILE_HW; p.k = C4_TILE_HW;
        p.cmatrixInitVal = true; p.cmatrixSource = false; p.unitFlag = 0;
        Mmad(l0c, l0a, l0b, p);
        PipeBarrier<PIPE_M>();
    }

    for (uint32_t i = 0; i < C4_WARMUP; i++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        (void)(t1 - t0);
    }

    // baseline (MTE1): CHAIN_LEN 次空 PipeBarrier<PIPE_MTE1>
    for (uint32_t s = 0; s < numSamples; s++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t i = 0; i < C4_CHAIN_LEN; i++) {
            PipeBarrier<PIPE_MTE1>();
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmBaseMte1.SetValue(s, t1 - t0);
    }

    // baseline (FIX): CHAIN_LEN 次空 PipeBarrier<PIPE_FIX>
    for (uint32_t s = 0; s < numSamples; s++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t i = 0; i < C4_CHAIN_LEN; i++) {
            PipeBarrier<PIPE_FIX>();
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmBaseFix.SetValue(s, t1 - t0);
    }

    // L1 → L0A WAW chain: dst 永远写 l0a[0], src 固定 l1a
    // 每条 LoadData 都覆盖前一条的同一字节 (无读回) → 硬件必须等前一条 commit 才能开始
    for (uint32_t s = 0; s < numSamples; s++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t r = 0; r < C4_CHAIN_LEN; r++) {
            LoadData(l0a, l1a, ld);
            PipeBarrier<PIPE_MTE1>();
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmA.SetValue(s, t1 - t0);
    }

    // L1 → L0B WAW chain: dst 永远写 l0b[0], src 固定 l1b
    for (uint32_t s = 0; s < numSamples; s++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t r = 0; r < C4_CHAIN_LEN; r++) {
            LoadData(l0b, l1b, ld);
            PipeBarrier<PIPE_MTE1>();
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmB.SetValue(s, t1 - t0);
    }

    // L0C → GM (Fixpipe) 真 RAW chain: dst 永远写 gC[0], src 固定 l0c
    // 每条 Fixpipe 都覆盖前一条同一 GM 字节 → 真 RAW; PipeBarrier<PIPE_FIX> 串行
    for (uint32_t s = 0; s < numSamples; s++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t r = 0; r < C4_CHAIN_LEN; r++) {
            FixpipeParamsV220 fp;
            fp.nSize = C4_TILE_HW; fp.mSize = C4_TILE_HW;
            // srcStride 单位 = C0_Size; api_07_0251 example: srcStride = mSize
            fp.srcStride = C4_TILE_HW;
            fp.dstStride = C4_TILE_HW;
            fp.quantPre = QuantMode_t::NoQuant;
            fp.reluEn = false;
            fp.unitFlag = 0;
            Fixpipe(gC, l0c, fp);
            PipeBarrier<PIPE_FIX>();
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmC.SetValue(s, t1 - t0);
    }
    PipeBarrier<PIPE_FIX>();  // 确保 Fixpipe 在 kernel return 前排空 (与 c1/c2/c3/c5/m5 收尾对齐)
}

// ---- host 可调用的 launch 包装 (内核调用符 <<<>>> 只能在此 device 编译单元里用) ----
#ifndef ASCENDC_CPU_DEBUG
void c4_do(uint32_t blockDim, void* stream, uint8_t* aGm, uint8_t* bGm, uint8_t* cGm,
           uint8_t* cycleL0A, uint8_t* cycleL0B, uint8_t* cycleL0C,
           uint8_t* baseMte1, uint8_t* baseFix, uint32_t numSamples) {
    c4_kernel<<<blockDim, nullptr, stream>>>(aGm, bGm, cGm, cycleL0A, cycleL0B, cycleL0C,
                                             baseMte1, baseFix, numSamples);
}
#endif
