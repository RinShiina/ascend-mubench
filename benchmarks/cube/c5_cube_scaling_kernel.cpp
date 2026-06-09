// C5 - Cube Mmad 规模缩放 (cycles) —— device 侧 kernel + launch 包装
//
// 测什么: 改变 M / N / K 三个维度大小时, 单条 Mmad cycle 的变化趋势
// 怎么测: 三个维度独立扫描 (其余维度固定 16);
//   M-sweep: (M, 16, 16),  M ∈ {16, 32, 64, 128, 256}
//   N-sweep: (16, N, 16),  N ∈ {16, 32, 64, 128, 256}
//   K-sweep: (16, 16, K),  K ∈ {16, 32, 64, 128, 256}
//   每点 RAW chain CHAIN_LEN=1024 (cmatrixInitVal=false 同 tile 累加 → L0C RAW),
//   每条 Mmad 后 PipeBarrier<PIPE_M> 串行化
// baseline 同长度空 PipeBarrier<PIPE_M> 循环
// 为什么这样设计: L0 容量 — 同一 tile 反复累加, L0C 只用 M*N*4B, 没 L0C 复用问题;
//                 K-sweep 顶 K=256 时 L0A=L0B=16*256*2=8KB << 64KB; M/N-sweep 顶 256 时
//                 L0A 或 L0B = 256*16*2 = 8KB << 64KB → 5 档全档安全
// 防优化: A/B 从 GM 加载; 末尾 Fixpipe sink L0C 整块 → GM
//
// 输出列(host 侧): dim (0=M, 1=N, 2=K), size, cycle, baseline

#include "kernel_operator.h"
#include "../../common/cycle.h"

using namespace AscendC;

constexpr uint32_t C5_MAX_DIM     = 256;
constexpr uint32_t C5_A_MAX_ELEMS = C5_MAX_DIM * C5_MAX_DIM;
constexpr uint32_t C5_B_MAX_ELEMS = C5_MAX_DIM * C5_MAX_DIM;
constexpr uint32_t C5_C_MAX_ELEMS = C5_MAX_DIM * C5_MAX_DIM;

constexpr uint32_t C5_CHAIN_LEN = 1024;
constexpr uint32_t C5_WARMUP    = 4;

extern "C" __global__ __aicore__ void c5_kernel(GM_ADDR aGm, GM_ADDR bGm, GM_ADDR cGm,
                                                GM_ADDR cyclesOut, GM_ADDR baseOut,
                                                uint32_t numSamples,
                                                uint32_t M, uint32_t N, uint32_t K) {
    // 910B(分离架构, dav_c220) 核函数直调缺省按 AIV 下发, 执行 Mmad/LoadData/Fixpipe 会 aicore 异常(507015);
    // 强制 Cube Only. 310P(__CCE_AICORE__==200) 非分离架构, 不需也无此设置 → guard 住不破其编译.
#if __CCE_AICORE__ == 220
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#endif
    GlobalTensor<half>     gA, gB;
    GlobalTensor<float>    gC;
    GlobalTensor<uint64_t> gmCycles, gmBase;
    gA.SetGlobalBuffer((__gm__ half*)aGm, M * K);
    gB.SetGlobalBuffer((__gm__ half*)bGm, K * N);
    gC.SetGlobalBuffer((__gm__ float*)cGm, M * N);
    gmCycles.SetGlobalBuffer((__gm__ uint64_t*)cyclesOut, numSamples);
    gmBase.SetGlobalBuffer((__gm__ uint64_t*)baseOut, numSamples);

    if (GetBlockIdx() != 0) { return; }

    TPipe pipe;
    TBuf<TPosition::A1>  bufL1A;
    TBuf<TPosition::B1>  bufL1B;
    TBuf<TPosition::A2>  bufL0A;
    TBuf<TPosition::B2>  bufL0B;
    TBuf<TPosition::CO1> bufL0C;
    pipe.InitBuffer(bufL1A, M * K * sizeof(half));
    pipe.InitBuffer(bufL1B, K * N * sizeof(half));
    pipe.InitBuffer(bufL0A, M * K * sizeof(half));
    pipe.InitBuffer(bufL0B, K * N * sizeof(half));
    pipe.InitBuffer(bufL0C, M * N * sizeof(float));

    LocalTensor<half>  l1a = bufL1A.Get<half>();
    LocalTensor<half>  l1b = bufL1B.Get<half>();
    LocalTensor<half>  l0a = bufL0A.Get<half>();
    LocalTensor<half>  l0b = bufL0B.Get<half>();
    LocalTensor<float> l0c = bufL0C.Get<float>();

    DataCopy(l1a, gA, M * K);
    DataCopy(l1b, gB, K * N);
    mubench::SyncCrossPipe<HardEvent::MTE2_MTE1>();
    // L1 → L0A/L0B: LoadData 是唯一合法通路 (PIPE_MTE1); repeatTimes = 总 16×16 fractal 数
    LoadData2dParams ldA;
    ldA.repeatTimes = (M * K) / 256; ldA.srcStride = 1; ldA.dstGap = 0; ldA.ifTranspose = false;
    LoadData2dParams ldB;
    ldB.repeatTimes = (K * N) / 256; ldB.srcStride = 1; ldB.dstGap = 0; ldB.ifTranspose = false;
    LoadData(l0a, l1a, ldA);
    LoadData(l0b, l1b, ldB);
    mubench::SyncCrossPipe<HardEvent::MTE1_M>();

    for (uint32_t i = 0; i < C5_WARMUP; i++) {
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
        for (uint32_t i = 0; i < C5_CHAIN_LEN; i++) {
            PipeBarrier<PIPE_M>();
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmBase.SetValue(s, t1 - t0);
    }

    for (uint32_t s = 0; s < numSamples; s++) {
        {
            MmadParams p0; p0.m = M; p0.n = N; p0.k = K;
            p0.cmatrixInitVal = true; p0.cmatrixSource = false; p0.unitFlag = 0;
            Mmad(l0c, l0a, l0b, p0);
            PipeBarrier<PIPE_M>();
        }
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t i = 0; i < C5_CHAIN_LEN; i++) {
            MmadParams p; p.m = M; p.n = N; p.k = K;
            p.cmatrixInitVal = false; p.cmatrixSource = false; p.unitFlag = 0;
            Mmad(l0c, l0a, l0b, p);
            PipeBarrier<PIPE_M>();
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmCycles.SetValue(s, t1 - t0);
    }

    mubench::SyncCrossPipe<HardEvent::M_FIX>();
    FixpipeParamsV220 fp;
    fp.nSize = N; fp.mSize = M;
    // srcStride 单位 = C0_Size (16*sizeof(T) 字节); api_07_0251 example: srcStride = mSize
    // 一个 Z 排布占 mSize 行 × 16 列 × sizeof(T) = mSize × C0_Size 字节 → 数值 = mSize
    fp.srcStride = M;
    fp.dstStride = N;
    fp.quantPre = QuantMode_t::NoQuant;
    fp.reluEn = false;
    fp.unitFlag = 0;
    Fixpipe(gC, l0c, fp);
    PipeBarrier<PIPE_FIX>();  // 确保 Fixpipe 在 kernel return 前排空
}

// ---- host 可调用的 launch 包装 (内核调用符 <<<>>> 只能在此 device 编译单元里用) ----
#ifndef ASCENDC_CPU_DEBUG
void c5_do(uint32_t blockDim, void* stream, uint8_t* aGm, uint8_t* bGm, uint8_t* cGm,
           uint8_t* cyclesOut, uint8_t* baseOut, uint32_t numSamples,
           uint32_t M, uint32_t N, uint32_t K) {
    c5_kernel<<<blockDim, nullptr, stream>>>(aGm, bGm, cGm, cyclesOut, baseOut, numSamples, M, N, K);
}
#endif
