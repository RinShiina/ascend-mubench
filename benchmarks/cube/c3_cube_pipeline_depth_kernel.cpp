// C3 - Cube 流水线深度 (条) —— device 侧 kernel + launch 包装
//
// 测什么: Cube pipe 同时可在飞的独立 Mmad 数 = pipeline depth
// 怎么测: 扫 K ∈ {1, 2, 4, 8, 16} 条独立 Mmad (各写不同 L0C tile, lane 间无 RAW/WAW,
//         cmatrixInitVal=true 每次清零), 无 PipeBarrier; CHAIN_LEN 步;
//         cycle / K 不再下降的拐点 → depth (cycle = cycle_total, 不减 baseline)
// 为什么这样设计:
//   - 同一 lane 在 i 与 i+1 两次 Mmad 写同一 c_lane 仍构成 WAW (cmatrixInitVal=true
//     每次清零再写) → 测出 cycle 含 WAW 串行影响
//   - 严格要在 i 上隔离需要 K * CHAIN_LEN 个 tile, 严重超 L0C 容量
//   - 折衷: cycle 是"含 WAW 的近似上界", 拐点判定仍有效 (WAW 串行影响在所有 K 下同等存在)
//   - L0C 128KB 容纳 K * 1KB tile, K=16 时 = 16KB 绰绰有余
// 防优化: 末尾把所有 K 个 L0C tile Fixpipe 到 GM
//
// 输出列(host 侧): K, cycle_total, baseline (baseline 恒 0, 保留列对齐)
//        含 WAW 串行影响, 拐点位置可信但绝对 cycle 偏高

#include "kernel_operator.h"
#include "../../common/cycle.h"

using namespace AscendC;

constexpr uint32_t C3_M_TILE = 16;
constexpr uint32_t C3_N_TILE = 16;
constexpr uint32_t C3_K_TILE = 16;
constexpr uint32_t C3_A_ELEMS = C3_M_TILE * C3_K_TILE;
constexpr uint32_t C3_B_ELEMS = C3_K_TILE * C3_N_TILE;
constexpr uint32_t C3_C_ELEMS = C3_M_TILE * C3_N_TILE;
constexpr uint32_t C3_MAX_K   = 16;
constexpr uint32_t C3_CHAIN_LEN = 1024;
constexpr uint32_t C3_WARMUP    = 4;

extern "C" __global__ __aicore__ void c3_kernel(GM_ADDR aGm, GM_ADDR bGm, GM_ADDR cGm,
                                                GM_ADDR cyclesOut, GM_ADDR baseOut,
                                                uint32_t numSamples, uint32_t K) {
    // 910B(分离架构, dav_c220) 核函数直调缺省按 AIV 下发, 执行 Mmad/LoadData/Fixpipe 会 aicore 异常(507015);
    // 强制 Cube Only. 310P(__CCE_AICORE__==200) 非分离架构, 不需也无此设置 → guard 住不破其编译.
#if __CCE_AICORE__ == 220
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#endif
    GlobalTensor<half>     gA, gB;
    GlobalTensor<float>    gC;
    GlobalTensor<uint64_t> gmCycles, gmBase;
    gA.SetGlobalBuffer((__gm__ half*)aGm, C3_A_ELEMS);
    gB.SetGlobalBuffer((__gm__ half*)bGm, C3_B_ELEMS);
    gC.SetGlobalBuffer((__gm__ float*)cGm, C3_C_ELEMS * C3_MAX_K);
    gmCycles.SetGlobalBuffer((__gm__ uint64_t*)cyclesOut, numSamples);
    gmBase.SetGlobalBuffer((__gm__ uint64_t*)baseOut, numSamples);

    if (GetBlockIdx() != 0) { return; }

    TPipe pipe;
    TBuf<TPosition::A1>  bufL1A;
    TBuf<TPosition::B1>  bufL1B;
    TBuf<TPosition::A2>  bufL0A;
    TBuf<TPosition::B2>  bufL0B;
    TBuf<TPosition::CO1> bufL0C;

    pipe.InitBuffer(bufL1A, C3_A_ELEMS * sizeof(half));
    pipe.InitBuffer(bufL1B, C3_B_ELEMS * sizeof(half));
    pipe.InitBuffer(bufL0A, C3_A_ELEMS * sizeof(half));
    pipe.InitBuffer(bufL0B, C3_B_ELEMS * sizeof(half));
    pipe.InitBuffer(bufL0C, C3_C_ELEMS * C3_MAX_K * sizeof(float));

    LocalTensor<half>  l1a = bufL1A.Get<half>();
    LocalTensor<half>  l1b = bufL1B.Get<half>();
    LocalTensor<half>  l0a = bufL0A.Get<half>();
    LocalTensor<half>  l0b = bufL0B.Get<half>();
    LocalTensor<float> l0c = bufL0C.Get<float>();

    DataCopy(l1a, gA, C3_A_ELEMS);
    DataCopy(l1b, gB, C3_B_ELEMS);
    mubench::SyncCrossPipe<HardEvent::MTE2_MTE1>();
    // L1 → L0A/L0B: LoadData 是唯一合法通路 (PIPE_MTE1); 单 fractal repeatTimes=1
    LoadData2dParams ldA;
    ldA.repeatTimes = C3_A_ELEMS / 256; ldA.srcStride = 1; ldA.dstGap = 0; ldA.ifTranspose = false;
    LoadData2dParams ldB;
    ldB.repeatTimes = C3_B_ELEMS / 256; ldB.srcStride = 1; ldB.dstGap = 0; ldB.ifTranspose = false;
    LoadData(l0a, l1a, ldA);
    LoadData(l0b, l1b, ldB);
    mubench::SyncCrossPipe<HardEvent::MTE1_M>();

    for (uint32_t i = 0; i < C3_WARMUP; i++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        (void)(t1 - t0);
    }

    // baseline 列恒 0: 拐点判定直接看 cycle_total/K, 不做空循环扣减
    //   (空循环体只有 operator[] 指针算术, 无任何 cube 发射, 与稳态 Mmad 流水不等价 → 相减系统性偏置)
    for (uint32_t s = 0; s < numSamples; s++) {
        gmBase.SetValue(s, 0);
    }

    for (uint32_t s = 0; s < numSamples; s++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t i = 0; i < C3_CHAIN_LEN; i++) {
            for (uint32_t lane = 0; lane < K; lane++) {
                LocalTensor<float> c_lane = l0c[lane * C3_C_ELEMS];
                MmadParams p;
                p.m = C3_M_TILE; p.n = C3_N_TILE; p.k = C3_K_TILE;
                p.cmatrixInitVal = true;
                p.cmatrixSource  = false;
                p.unitFlag = 0;
                Mmad(c_lane, l0a, l0b, p);
            }
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmCycles.SetValue(s, t1 - t0);
    }

    mubench::SyncCrossPipe<HardEvent::M_FIX>();
    for (uint32_t lane = 0; lane < K; lane++) {
        FixpipeParamsV220 fp;
        fp.nSize = C3_N_TILE; fp.mSize = C3_M_TILE;
        // srcStride 单位 = C0_Size (16*sizeof(T) 字节); api_07_0251 example: srcStride = mSize
        // 一个 Z 排布占 mSize 行 × 16 列 × sizeof(T) = mSize × C0_Size 字节 → 数值 = mSize
        fp.srcStride = C3_M_TILE;
        fp.dstStride = C3_N_TILE;
        fp.quantPre = QuantMode_t::NoQuant;
        fp.reluEn = false;
        fp.unitFlag = 0;
        LocalTensor<float> c_lane = l0c[lane * C3_C_ELEMS];
        Fixpipe(gC[lane * C3_C_ELEMS], c_lane, fp);
    }
    PipeBarrier<PIPE_FIX>();  // 确保 Fixpipe 在 kernel return 前排空
}

// ---- host 可调用的 launch 包装 (内核调用符 <<<>>> 只能在此 device 编译单元里用) ----
#ifndef ASCENDC_CPU_DEBUG
void c3_do(uint32_t blockDim, void* stream, uint8_t* aGm, uint8_t* bGm, uint8_t* cGm,
           uint8_t* cyclesOut, uint8_t* baseOut, uint32_t numSamples, uint32_t K) {
    c3_kernel<<<blockDim, nullptr, stream>>>(aGm, bGm, cGm, cyclesOut, baseOut, numSamples, K);
}
#endif
