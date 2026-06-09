// M5 - L0C 写出带宽 (CO1 → GM via Fixpipe, PIPE_FIX) —— device 侧 kernel + launch 包装
//
//   原 PDF "L0C 带宽" 在 910B(A2) 上无 L0C→UB 路径: 910B(A2)/A3 的 Fixpipe 只支持
//   V220 接口 = CO1(L0C)→GM, 无 CO1→UB (CO1→UB 属 Atlas 200I/500 A2 即 M300;
//   L0C→UB 属 Atlas 310P 推理系列). 这里实测的物理路径是 CO1 → Fixpipe 单元 → GM,
//   受 HBM 写带宽 cap 限制. 报告里改名"L0C 写出带宽".
//
// 测什么: 把 L0C 整块 FP32 通过 Fixpipe 写回 GM 的稳态带宽
// 怎么测: 扫 size = M * N * 4B ∈ {4KB..128KB} (L0C 上限 128KB);
//         REPEATS 次 Fixpipe(gDst[r * mn % cap], l0c, fp), dst(GM) 每次 r 写不同偏移防 dst 合并,
//         src(l0c) 固定只读不构成 hazard → 无依赖; 循环内不插 barrier
//         (按 api_07_0103/0271: 仅 dst 重叠或有数据依赖才需 PipeBarrier), 让 FIX 流水重叠发射,
//         测段尾一次 PipeBarrier<PIPE_FIX> 排空后读 cycle → 稳态峰值带宽;
//         BW = REPEATS * size_bytes / (cycles / clock_hz)
//         baseline 空测量骨架 (FenceAll + 尾 barrier, 不发 Fixpipe) 扣测量骨架开销
// 防 L2 命中: dstCap 拉到 ≥ 2x L2 = 384MB (910B L2≈192MB), Fixpipe 每次 r 在
//         dstCap 内 round-robin 偏移, 64 次 walk window = 64 * (dstCap/64) = dstCap ≥ 384MB
//         ≫ L2 → 测真 HBM 写 cap 而非 L2 写.
// 注意: 逐条插 barrier 会人为串行化 FIX, 把稳态带宽压成 issue-interval 偏低值;
//       本测保留 GM dst 地址轮转防合并, 但循环内不串行 → 测峰值 throughput, 不是单次写 latency.
//       src(l0c) 固定只读 → 跨轮无 WAW/RAW; dst GM 巨大(≥384MB)始终 round-robin 不重合, 无 slots=1 边界.
// 防优化: A/B 从 GM 加载; L0C 用一次 Mmad 写入有效值; 每次 Fixpipe 写不同 GM 偏移
//
// 输出: results/raw/m5_l0c_bw.csv 列 size_bytes, cycle_total, repeats, baseline

#include "kernel_operator.h"
#include "../../common/cycle.h"

using namespace AscendC;

constexpr uint32_t M5_REPEATS = 64;  // 与 M1/M3/M4 对齐, 把 issue overhead 摊薄到 < 10%
constexpr uint32_t M5_WARMUP  = 4;
constexpr uint32_t M5_TILE_HW = 16;
constexpr uint32_t M5_A_ELEMS = M5_TILE_HW * M5_TILE_HW;

// L0A/L0B 必须按 cfg 最大 M=128, N=256, K=16 留够:
//   L0A 读 = M * K * sizeof(half) = 128*16*2 = 4KB
//   L0B 读 = K * N * sizeof(half) = 16*256*2 = 8KB
// 原来按 16x16 tile (= 512B) 分配会越界, Mmad 读 L0A/L0B 长度恒等于 cfg M*K / K*N.
constexpr uint32_t M5_L0A_MAX_BYTES = 128u * 16u * sizeof(half);   // 4KB
constexpr uint32_t M5_L0B_MAX_BYTES = 16u  * 256u * sizeof(half);  // 8KB
// A/B 在 GM/L1 上同样要按最大覆盖. GM A 区 4KB, GM B 区 8KB
constexpr uint32_t M5_A_MAX_HALFS = M5_L0A_MAX_BYTES / sizeof(half);  // 2048 half
constexpr uint32_t M5_B_MAX_HALFS = M5_L0B_MAX_BYTES / sizeof(half);  // 4096 half

extern "C" __global__ __aicore__ void m5_kernel(GM_ADDR aGm, GM_ADDR bGm, GM_ADDR dstGm,
                                                GM_ADDR cyclesOut, GM_ADDR baseOut,
                                                uint32_t numSamples, uint32_t M, uint32_t N,
                                                uint32_t dstCapElems) {
    // 910B(分离架构, dav_c220) 核函数直调缺省按 AIV 下发, 执行 Mmad/LoadData/Fixpipe 会 aicore 异常(507015);
    // 强制 Cube Only. 310P(__CCE_AICORE__==200) 非分离架构, 不需也无此设置 → guard 住不破其编译.
#if __CCE_AICORE__ == 220
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#endif
    GlobalTensor<half>     gA, gB;
    GlobalTensor<float>    gDst;
    GlobalTensor<uint64_t> gmCycles, gmBase;
    gA.SetGlobalBuffer((__gm__ half*)aGm, M5_A_MAX_HALFS);
    gB.SetGlobalBuffer((__gm__ half*)bGm, M5_B_MAX_HALFS);
    gDst.SetGlobalBuffer((__gm__ float*)dstGm, dstCapElems);
    gmCycles.SetGlobalBuffer((__gm__ uint64_t*)cyclesOut, numSamples);
    gmBase.SetGlobalBuffer((__gm__ uint64_t*)baseOut, numSamples);

    if (GetBlockIdx() != 0) { return; }

    TPipe pipe;
    TBuf<TPosition::A1>  bufL1A;
    TBuf<TPosition::B1>  bufL1B;
    TBuf<TPosition::A2>  bufL0A;
    TBuf<TPosition::B2>  bufL0B;
    TBuf<TPosition::CO1> bufL0C;
    // 按 cfg 最大 (128*16, 16*256) 一次性留够, Mmad 读 L0A/L0B 长度 = M*K / K*N
    pipe.InitBuffer(bufL1A, M5_L0A_MAX_BYTES);
    pipe.InitBuffer(bufL1B, M5_L0B_MAX_BYTES);
    pipe.InitBuffer(bufL0A, M5_L0A_MAX_BYTES);
    pipe.InitBuffer(bufL0B, M5_L0B_MAX_BYTES);
    pipe.InitBuffer(bufL0C, M * N * sizeof(float));

    LocalTensor<half>  l1a = bufL1A.Get<half>();
    LocalTensor<half>  l1b = bufL1B.Get<half>();
    LocalTensor<half>  l0a = bufL0A.Get<half>();
    LocalTensor<half>  l0b = bufL0B.Get<half>();
    LocalTensor<float> l0c = bufL0C.Get<float>();

    // 按本次 cfg 的实际 M*K / K*N 拷贝 (Mmad 读长度同此值)
    uint32_t aHalfs = M * M5_TILE_HW;     // M * K
    uint32_t bHalfs = M5_TILE_HW * N;     // K * N
    DataCopy(l1a, gA, aHalfs);
    DataCopy(l1b, gB, bHalfs);
    mubench::SyncCrossPipe<HardEvent::MTE2_MTE1>();
    // L1→L0A/L0B 唯一合法通路是 LoadData (PIPE_MTE1); repeatTimes = fractal 数 = elems/256
    LoadData2dParams ldA;
    ldA.repeatTimes = aHalfs / 256; ldA.srcStride = 1; ldA.dstGap = 0; ldA.ifTranspose = false;
    LoadData2dParams ldB;
    ldB.repeatTimes = bHalfs / 256; ldB.srcStride = 1; ldB.dstGap = 0; ldB.ifTranspose = false;
    LoadData(l0a, l1a, ldA);
    LoadData(l0b, l1b, ldB);
    mubench::SyncCrossPipe<HardEvent::MTE1_M>();
    {
        // 注: A 实际 16x16, B 实际 16x16, 这里用 M*N 仅是为了让 L0C 元素都被 Mmad 写过.
        //     数值不校验, 只是给 L0C 有效内容
        MmadParams p; p.m = M; p.n = N; p.k = M5_TILE_HW;
        p.cmatrixInitVal = true; p.cmatrixSource = false; p.unitFlag = 0;
        Mmad(l0c, l0a, l0b, p);
        PipeBarrier<PIPE_M>();
    }
    mubench::SyncCrossPipe<HardEvent::M_FIX>();

    uint32_t mnElems = M * N;
    uint32_t dstSlots = dstCapElems / mnElems;
    if (dstSlots == 0) dstSlots = 1;
    // stride 必须让 REPEATS 次 walk 跨越 dstCap ≥ 2x L2.
    //   slotStride = dstSlots / REPEATS, dstOff = (r * slotStride % dstSlots) * mnElems
    //   walk window = REPEATS * (slotStride * mnElems) = dstSlots * mnElems = dstCap ≥ 384MB
    uint32_t slotStride = dstSlots / M5_REPEATS;
    if (slotStride == 0) slotStride = 1;

    for (uint32_t i = 0; i < M5_WARMUP; i++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        (void)(t1 - t0);
    }

    // baseline: 空测量骨架 (FenceAll + 尾 PipeBarrier, 不发 Fixpipe), 扣 ReadCycle/排空开销
    for (uint32_t s = 0; s < numSamples; s++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
        PipeBarrier<PIPE_FIX>();
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmBase.SetValue(s, t1 - t0);
    }

    // 主测段: 循环内不插 barrier (dst GM 轮转无重叠, src l0c 固定只读无 hazard), 让 FIX 流水重叠;
    //   仅测段尾一次 barrier 排空 FIX 后读 cycle → 测稳态峰值带宽
    for (uint32_t s = 0; s < numSamples; s++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t r = 0; r < M5_REPEATS; r++) {
            uint32_t dstOff = ((r * slotStride) % dstSlots) * mnElems;
            FixpipeParamsV220 fp;
            fp.nSize = N; fp.mSize = M;
            // srcStride 单位 = C0_Size (16*sizeof(T) 字节); api_07_0251 example: srcStride = mSize
            // 一个 Z 排布占 mSize 行 × 16 列 × sizeof(T) = mSize × C0_Size 字节 → 数值 = mSize
            fp.srcStride = M;
            fp.dstStride = N;
            fp.quantPre = QuantMode_t::NoQuant;
            fp.reluEn = false;
            fp.unitFlag = 0;
            Fixpipe(gDst[dstOff], l0c, fp);
        }
        PipeBarrier<PIPE_FIX>();
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmCycles.SetValue(s, t1 - t0);
    }
}

// ---- host 可调用的 launch 包装 (内核调用符 <<<>>> 只能在此 device 编译单元里用) ----
#ifndef ASCENDC_CPU_DEBUG
void m5_do(uint32_t blockDim, void* stream, uint8_t* aGm, uint8_t* bGm, uint8_t* dstGm,
           uint8_t* cyclesOut, uint8_t* baseOut,
           uint32_t numSamples, uint32_t M, uint32_t N, uint32_t dstCapElems) {
    m5_kernel<<<blockDim, nullptr, stream>>>(aGm, bGm, dstGm, cyclesOut, baseOut,
                                             numSamples, M, N, dstCapElems);
}
#endif
