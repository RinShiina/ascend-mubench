// C1 - Cube 单 tile (16x16x16 FP16) Mmad 延迟 (cycles) —— device 侧 kernel + launch 包装
//
// 测什么: 一条 Mmad 指令 (A: M×K FP16 in L0A, B: K×N FP16 in L0B, C: M×N FP32 in L0C)
//         端到端 cycle, 暴露 Cube 单元的 RAW 延迟
// 怎么测:
//   - GM→L1 用 DataCopy, L1→L0A/L0B 用 LoadData (L1→L0 唯一合法通路, 走 PIPE_MTE1);
//     SetFlag/WaitFlag (MTE2_MTE1, MTE1_M) 显式跨 pipe 同步;
//   - 测量段: cmatrixInitVal=false (C += A·B) 形成 L0C 自累加 RAW chain;
//     每条 Mmad 后 PipeBarrier<PIPE_M> 串行化 → 暴露真实端到端延迟
//   - latency = (cycle_total - baseline) / CHAIN_LEN
//   - baseline 跑 CHAIN_LEN 次空 PipeBarrier<PIPE_M>, 扣 barrier 自身开销
// 防优化: A/B 从 GM 加载 (静态不可知); 末尾 Fixpipe sink L0C → GM
//
// 输出列(host 侧): cycle_total, baseline

#include "kernel_operator.h"
#include "../../common/cycle.h"

using namespace AscendC;

constexpr uint32_t C1_M_TILE = 16;
constexpr uint32_t C1_N_TILE = 16;
constexpr uint32_t C1_K_TILE = 16;
constexpr uint32_t C1_A_ELEMS = C1_M_TILE * C1_K_TILE;
constexpr uint32_t C1_B_ELEMS = C1_K_TILE * C1_N_TILE;
constexpr uint32_t C1_C_ELEMS = C1_M_TILE * C1_N_TILE;

constexpr uint32_t C1_CHAIN_LEN = 1024;
constexpr uint32_t C1_WARMUP    = 4;

extern "C" __global__ __aicore__ void c1_kernel(GM_ADDR aGm, GM_ADDR bGm, GM_ADDR cGm,
                                                GM_ADDR cyclesOut, GM_ADDR baseOut,
                                                uint32_t numSamples) {
    // 910B(分离架构, dav_c220) 核函数直调缺省按 AIV 下发, 执行 Mmad/LoadData/Fixpipe 会 aicore 异常(507015);
    // 强制 Cube Only. 310P(__CCE_AICORE__==200) 非分离架构, 不需也无此设置 → guard 住不破其编译.
#if __CCE_AICORE__ == 220
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#endif
    GlobalTensor<half>     gA, gB;
    GlobalTensor<float>    gC;
    GlobalTensor<uint64_t> gmCycles, gmBase;
    gA.SetGlobalBuffer((__gm__ half*)aGm,  C1_A_ELEMS);
    gB.SetGlobalBuffer((__gm__ half*)bGm,  C1_B_ELEMS);
    gC.SetGlobalBuffer((__gm__ float*)cGm, C1_C_ELEMS);
    gmCycles.SetGlobalBuffer((__gm__ uint64_t*)cyclesOut, numSamples);
    gmBase.SetGlobalBuffer((__gm__ uint64_t*)baseOut, numSamples);

    if (GetBlockIdx() != 0) { return; }

    TPipe pipe;
    TBuf<TPosition::A1>  bufL1A;
    TBuf<TPosition::B1>  bufL1B;
    TBuf<TPosition::A2>  bufL0A;
    TBuf<TPosition::B2>  bufL0B;
    TBuf<TPosition::CO1> bufL0C;

    pipe.InitBuffer(bufL1A, C1_A_ELEMS * sizeof(half));
    pipe.InitBuffer(bufL1B, C1_B_ELEMS * sizeof(half));
    pipe.InitBuffer(bufL0A, C1_A_ELEMS * sizeof(half));
    pipe.InitBuffer(bufL0B, C1_B_ELEMS * sizeof(half));
    pipe.InitBuffer(bufL0C, C1_C_ELEMS * sizeof(float));

    LocalTensor<half>  l1a = bufL1A.Get<half>();
    LocalTensor<half>  l1b = bufL1B.Get<half>();
    LocalTensor<half>  l0a = bufL0A.Get<half>();
    LocalTensor<half>  l0b = bufL0B.Get<half>();
    LocalTensor<float> l0c = bufL0C.Get<float>();

    // GM → L1 (PIPE_MTE2)
    DataCopy(l1a, gA, C1_A_ELEMS);
    DataCopy(l1b, gB, C1_B_ELEMS);
    // 跨 pipe 同步: MTE2 → MTE1
    mubench::SyncCrossPipe<HardEvent::MTE2_MTE1>();

    // L1 → L0A/L0B (PIPE_MTE1): LoadData 是 L1→L0 唯一合法通路 (DataCopy 不支持 A1/B1→A2/B2)
    // 单 16×16 fractal: repeatTimes=1, srcStride=1 (相邻 fractal 间隔 1), dstGap=0 (L0 连续), 不转置
    LoadData2dParams ldA;
    ldA.repeatTimes = C1_A_ELEMS / 256; ldA.srcStride = 1; ldA.dstGap = 0; ldA.ifTranspose = false;
    LoadData2dParams ldB;
    ldB.repeatTimes = C1_B_ELEMS / 256; ldB.srcStride = 1; ldB.dstGap = 0; ldB.ifTranspose = false;
    LoadData(l0a, l1a, ldA);
    LoadData(l0b, l1b, ldB);
    // 跨 pipe 同步: MTE1 → M
    mubench::SyncCrossPipe<HardEvent::MTE1_M>();

    for (uint32_t i = 0; i < C1_WARMUP; i++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        (void)(t1 - t0);
    }

    // baseline: CHAIN_LEN 次空 PipeBarrier<PIPE_M>, 扣 barrier 开销
    for (uint32_t s = 0; s < numSamples; s++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t i = 0; i < C1_CHAIN_LEN; i++) {
            PipeBarrier<PIPE_M>();
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmBase.SetValue(s, t1 - t0);
    }

    // 主测: Mmad RAW chain
    for (uint32_t s = 0; s < numSamples; s++) {
        // 每个 sample 先初始化 L0C (cmatrixInitVal=true) 一次
        {
            MmadParams init;
            init.m = C1_M_TILE; init.n = C1_N_TILE; init.k = C1_K_TILE;
            init.cmatrixInitVal = true;
            init.cmatrixSource  = false;
            init.unitFlag = 0;
            Mmad(l0c, l0a, l0b, init);
            PipeBarrier<PIPE_M>();
        }

        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t i = 0; i < C1_CHAIN_LEN; i++) {
            MmadParams p;
            p.m = C1_M_TILE; p.n = C1_N_TILE; p.k = C1_K_TILE;
            p.cmatrixInitVal = false;   // 累加 → L0C RAW
            p.cmatrixSource  = false;
            p.unitFlag = 0;
            Mmad(l0c, l0a, l0b, p);
            PipeBarrier<PIPE_M>();
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmCycles.SetValue(s, t1 - t0);
    }

    // sink: L0C → GM via Fixpipe (PIPE_FIX)
    mubench::SyncCrossPipe<HardEvent::M_FIX>();
    FixpipeParamsV220 fp;
    fp.nSize = C1_N_TILE; fp.mSize = C1_M_TILE;
    // srcStride 单位 = C0_Size (16*sizeof(T) 字节); api_07_0251 example: srcStride = mSize
    // 一个 Z 排布占 mSize 行 × 16 列 × sizeof(T) = mSize × C0_Size 字节 → 数值 = mSize
    fp.srcStride = C1_M_TILE;
    fp.dstStride = C1_N_TILE;
    fp.quantPre = QuantMode_t::NoQuant;
    fp.reluEn = false;
    fp.unitFlag = 0;
    Fixpipe(gC, l0c, fp);
    PipeBarrier<PIPE_FIX>();  // 确保 Fixpipe 在 kernel return 前排空
}

// ---- host 可调用的 launch 包装 (内核调用符 <<<>>> 只能在此 device 编译单元里用) ----
#ifndef ASCENDC_CPU_DEBUG
void c1_do(uint32_t blockDim, void* stream, uint8_t* aGm, uint8_t* bGm, uint8_t* cGm,
           uint8_t* cyclesOut, uint8_t* baseOut, uint32_t numSamples) {
    c1_kernel<<<blockDim, nullptr, stream>>>(aGm, bGm, cGm, cyclesOut, baseOut, numSamples);
}
#endif
