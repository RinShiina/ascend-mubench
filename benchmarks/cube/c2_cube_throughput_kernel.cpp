// C2 - Cube Mmad 吞吐率 (MAC/cycle) —— device 侧 kernel + launch 包装
//
// 测什么: 无依赖时 Cube 单核 Mmad 吞吐 (MAC/cycle 与 TFLOPS 上限)
// 怎么测: LANES 条独立 Mmad, 每条写自己的 L0C tile (lane * C_ELEMS 偏移),
//         lane 之间互相独立无 hazard; 但同一 lane 跨轮 (i 与 i+1) 复用同一 L0C tile,
//         cmatrixInitVal=true 覆盖写构成 WAW 串行 → 实测吞吐是峰值的单调下界;
//         循环内无 PipeBarrier 暴露发射吞吐;
//         throughput_MAC_per_cycle = (LANES * M * N * K * CHAIN_LEN) / cycle_total  —— 不减 baseline
// 为什么这样设计:
//   - 同一 lane 在 i 与 i+1 两次 Mmad 写同一 c_lane 仍构成 WAW (cmatrixInitVal=true
//     每次先清零再写) → 测出的吞吐数会偏低 (含 WAW 串行影响)
//   - 严格要让"i 上不同 lane × CHAIN_LEN 轮"全独立, 需要 lane_count × CHAIN_LEN 个 L0C tile,
//     128KB / 1KB = 128, 远小于 4 * 1024 = 4096; 单核 L0C 不够分配
//   - 折衷: 此值作"近似" upper bound, 报告里明示"含 WAW"
//   - 单调论证: WAW 串行影响只会让吞吐数偏低 → 真峰值 throughput ≥ 观测 throughput,
//     即测得值是真峰值的下界, 方向单调可信 (类似 C3 的 K_true ≥ K_observed 论证)
//   - L0C 128KB 容纳 LANES * 1KB tile 绰绰有余 (当前 4KB 总占用)
// 防优化: A/B 从 GM 加载, 末尾每条 lane Fixpipe sink 到不同 GM 偏移
//
// 输出列(host 侧): cycle_total, baseline (baseline 恒 0, 保留列对齐)
//        含 WAW 串行影响, 吞吐数偏低

#include "kernel_operator.h"
#include "../../common/cycle.h"

using namespace AscendC;

constexpr uint32_t C2_M_TILE = 16;
constexpr uint32_t C2_N_TILE = 16;
constexpr uint32_t C2_K_TILE = 16;
constexpr uint32_t C2_A_ELEMS = C2_M_TILE * C2_K_TILE;
constexpr uint32_t C2_B_ELEMS = C2_K_TILE * C2_N_TILE;
constexpr uint32_t C2_C_ELEMS = C2_M_TILE * C2_N_TILE;
constexpr uint32_t C2_LANES   = 4;            // 4 个 L0C tile = 4KB << 128KB
constexpr uint32_t C2_CHAIN_LEN = 1024;
constexpr uint32_t C2_WARMUP    = 4;

extern "C" __global__ __aicore__ void c2_kernel(GM_ADDR aGm, GM_ADDR bGm, GM_ADDR cGm,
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
    gA.SetGlobalBuffer((__gm__ half*)aGm, C2_A_ELEMS);
    gB.SetGlobalBuffer((__gm__ half*)bGm, C2_B_ELEMS);
    gC.SetGlobalBuffer((__gm__ float*)cGm, C2_C_ELEMS * C2_LANES);
    gmCycles.SetGlobalBuffer((__gm__ uint64_t*)cyclesOut, numSamples);
    gmBase.SetGlobalBuffer((__gm__ uint64_t*)baseOut, numSamples);

    if (GetBlockIdx() != 0) { return; }

    TPipe pipe;
    TBuf<TPosition::A1>  bufL1A;
    TBuf<TPosition::B1>  bufL1B;
    TBuf<TPosition::A2>  bufL0A;
    TBuf<TPosition::B2>  bufL0B;
    TBuf<TPosition::CO1> bufL0C;

    pipe.InitBuffer(bufL1A, C2_A_ELEMS * sizeof(half));
    pipe.InitBuffer(bufL1B, C2_B_ELEMS * sizeof(half));
    pipe.InitBuffer(bufL0A, C2_A_ELEMS * sizeof(half));
    pipe.InitBuffer(bufL0B, C2_B_ELEMS * sizeof(half));
    pipe.InitBuffer(bufL0C, C2_C_ELEMS * C2_LANES * sizeof(float));

    LocalTensor<half>  l1a = bufL1A.Get<half>();
    LocalTensor<half>  l1b = bufL1B.Get<half>();
    LocalTensor<half>  l0a = bufL0A.Get<half>();
    LocalTensor<half>  l0b = bufL0B.Get<half>();
    LocalTensor<float> l0c = bufL0C.Get<float>();

    DataCopy(l1a, gA, C2_A_ELEMS);
    DataCopy(l1b, gB, C2_B_ELEMS);
    mubench::SyncCrossPipe<HardEvent::MTE2_MTE1>();
    // L1 → L0A/L0B: LoadData 是唯一合法通路 (PIPE_MTE1); 单 fractal repeatTimes=1
    LoadData2dParams ldA;
    ldA.repeatTimes = C2_A_ELEMS / 256; ldA.srcStride = 1; ldA.dstGap = 0; ldA.ifTranspose = false;
    LoadData2dParams ldB;
    ldB.repeatTimes = C2_B_ELEMS / 256; ldB.srcStride = 1; ldB.dstGap = 0; ldB.ifTranspose = false;
    LoadData(l0a, l1a, ldA);
    LoadData(l0b, l1b, ldB);
    mubench::SyncCrossPipe<HardEvent::MTE1_M>();

    for (uint32_t i = 0; i < C2_WARMUP; i++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        (void)(t1 - t0);
    }

    // baseline 列恒 0: throughput 直接 (LANES·M·N·K·CHAIN_LEN)/cycle_total, 不做空循环扣减
    //   (空循环体只有 operator[] 指针算术, 无任何 cube 发射, 与稳态 Mmad 流水不等价 → 相减系统性偏置)
    for (uint32_t s = 0; s < numSamples; s++) {
        gmBase.SetValue(s, 0);
    }

    // 主测: LANES 条独立 lane 写各自 tile, 无 PipeBarrier
    for (uint32_t s = 0; s < numSamples; s++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t i = 0; i < C2_CHAIN_LEN; i++) {
            for (uint32_t lane = 0; lane < C2_LANES; lane++) {
                LocalTensor<float> c_lane = l0c[lane * C2_C_ELEMS];
                MmadParams p;
                p.m = C2_M_TILE; p.n = C2_N_TILE; p.k = C2_K_TILE;
                p.cmatrixInitVal = true;     // 每条独立, 不形成 RAW
                p.cmatrixSource  = false;
                p.unitFlag = 0;
                Mmad(c_lane, l0a, l0b, p);
            }
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmCycles.SetValue(s, t1 - t0);
    }

    // sink: 所有 lane Fixpipe → GM
    mubench::SyncCrossPipe<HardEvent::M_FIX>();
    for (uint32_t lane = 0; lane < C2_LANES; lane++) {
        FixpipeParamsV220 fp;
        fp.nSize = C2_N_TILE; fp.mSize = C2_M_TILE;
        // srcStride 单位 = C0_Size (16*sizeof(T) 字节); api_07_0251 example: srcStride = mSize
        // 一个 Z 排布占 mSize 行 × 16 列 × sizeof(T) = mSize × C0_Size 字节 → 数值 = mSize
        fp.srcStride = C2_M_TILE;
        fp.dstStride = C2_N_TILE;
        fp.quantPre = QuantMode_t::NoQuant;
        fp.reluEn = false;
        fp.unitFlag = 0;
        LocalTensor<float> c_lane = l0c[lane * C2_C_ELEMS];
        Fixpipe(gC[lane * C2_C_ELEMS], c_lane, fp);
    }
    PipeBarrier<PIPE_FIX>();  // 确保 Fixpipe 在 kernel return 前排空
}

// ---- host 可调用的 launch 包装 (内核调用符 <<<>>> 只能在此 device 编译单元里用) ----
#ifndef ASCENDC_CPU_DEBUG
void c2_do(uint32_t blockDim, void* stream, uint8_t* aGm, uint8_t* bGm, uint8_t* cGm,
           uint8_t* cyclesOut, uint8_t* baseOut, uint32_t numSamples) {
    c2_kernel<<<blockDim, nullptr, stream>>>(aGm, bGm, cGm, cyclesOut, baseOut, numSamples);
}
#endif
