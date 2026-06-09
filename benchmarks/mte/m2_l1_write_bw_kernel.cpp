// M2 - GM → L1 带宽 (GB/s) [MTE2 通道] —— device 侧 kernel + launch 包装
//
// 测什么: GM → L1 拷贝带宽 (AIC, PIPE_MTE2)
//
//   原 PDF 描述这是"L1 写带宽", 但 L1 无标量直写口, 写 L1 只能经搬运指令
//   (除 GM→L1 经 MTE2 外, api_07_0103 还有 UB→L1 即 TSCM 通路); 本 bench 测主路径
//   GM→L1 (经 MTE2) 的写带宽, 实质是 min(HBM 读, L1 写, MTE2 通道) — 即"HBM 读 cap"的下界.
//   保留 bench 名 m2_l1_write_bw 但在报告里改名"GM→L1 BW (MTE2)".
//
// 怎么测: 扫 chunk size ∈ {4KB..512KB} (L1=512KB 上限);
//         REPEATS 次 DataCopy(l1[r*halfCount % cap], gSrc[stride*r % srcCap], halfCount),
//         dst(L1) / src(GM) 都用不同偏移让 cache 复用最小化, dst 轮转无 RAW;
//         循环内不插 barrier (按 api_07_0103/0271: 仅 dst 重叠或有数据依赖才需 PipeBarrier),
//         让 MTE2 流水重叠发射, 测段尾一次 PipeBarrier<PIPE_MTE2> 排空后读 cycle → 稳态峰值带宽;
//         BW = (REPEATS * size_bytes) / (cycles / clock_hz)
//         baseline 空测量骨架 (FenceAll + 尾 barrier, 不发 DataCopy) 扣测量骨架开销
// 防 L2 命中: srcCap 拉到 ≥ 384MB = 2x L2 (910B L2≈192MB);
//         REPEATS = size-aware: max(64, srcCap/size/4), 让 walk window = REPEATS*stride
//         逼近 srcCap ≥ 384MB ≫ L2 → 测的是 HBM→L1 而非 L2→L1.
// 注意: 逐条插 barrier 会人为串行化 MTE2, 把稳态带宽压成 issue-interval 偏低值;
//       本测保留地址轮转防合并, 但循环内不串行 → 测峰值 throughput, 不是单次拷贝 latency.
//       L1=512KB, 当 size=512KB 时 l1Slots=1 dst 重合, 按 0103 本应插 barrier 保数据正确,
//       但本测不读回 L1、只测搬运耗时, 省略 barrier 不影响 throughput (MTE2 单流水按序搬完全部字节).
// 防优化: 每次 r 写不同 L1 偏移 (防 dst 合并); GM src 偏移变化 (减弱 cache 命中);
//         L1 同样物理上 scalar pipe 不可寻址 (无 GetValue 路径), 不在 L1 上读 sink —
//         DataCopy 本身是 MTE 指令编译器不能消除, 不需伪写回
//
// 输出: results/raw/m2_l1_write_bw.csv 列 size_bytes, cycle_total, repeats, baseline

#include "kernel_operator.h"
#include "../../common/cycle.h"

using namespace AscendC;

constexpr uint32_t M2_WARMUP  = 4;
constexpr uint32_t M2_L1_CAP_BYTES = 512 * 1024;

extern "C" __global__ __aicore__ void m2_kernel(GM_ADDR srcGm,
                                                GM_ADDR cyclesOut, GM_ADDR baseOut, GM_ADDR sinkOut,
                                                uint32_t numSamples, uint32_t halfCount,
                                                uint32_t srcHalfs, uint32_t repeats) {
    // 910B(分离架构, dav_c220) 核函数直调缺省按 AIV 下发, 执行 Mmad/LoadData/Fixpipe 会 aicore 异常(507015);
    // 强制 Cube Only. 310P(__CCE_AICORE__==200) 非分离架构, 不需也无此设置 → guard 住不破其编译.
#if __CCE_AICORE__ == 220
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#endif
    GlobalTensor<half>     gSrc;
    GlobalTensor<uint64_t> gmCycles, gmBase;
    GlobalTensor<half>     gSink;
    gSrc.SetGlobalBuffer((__gm__ half*)srcGm, srcHalfs);
    gmCycles.SetGlobalBuffer((__gm__ uint64_t*)cyclesOut, numSamples);
    gmBase.SetGlobalBuffer((__gm__ uint64_t*)baseOut, numSamples);
    gSink.SetGlobalBuffer((__gm__ half*)sinkOut, numSamples);

    if (GetBlockIdx() != 0) { return; }

    TPipe pipe;
    TBuf<TPosition::A1> bufL1;
    pipe.InitBuffer(bufL1, M2_L1_CAP_BYTES);
    LocalTensor<half> l1 = bufL1.Get<half>();

    uint32_t l1Slots = (M2_L1_CAP_BYTES / 2) / halfCount;
    if (l1Slots == 0) l1Slots = 1;
    // src stride: 让 walk window = repeats * stride 接近 srcHalfs ≥ 384MB
    //   stride = max(halfCount, srcHalfs/repeats), 步长 ≥ chunk 防 chunk 内部重复; 同时
    //   stride * repeats ≥ srcHalfs → 真正 walk 满 srcCap ≫ L2
    uint32_t srcStride = srcHalfs / repeats;
    if (srcStride < halfCount) srcStride = halfCount;
    uint32_t srcSlots = (srcHalfs - halfCount) / srcStride;
    if (srcSlots == 0) srcSlots = 1;

    for (uint32_t i = 0; i < M2_WARMUP; i++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        (void)(t1 - t0);
    }

    // baseline: 空测量骨架 (FenceAll + 尾 PipeBarrier, 不发 DataCopy), 扣 ReadCycle/排空开销
    for (uint32_t s = 0; s < numSamples; s++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
        PipeBarrier<PIPE_MTE2>();
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmBase.SetValue(s, t1 - t0);
    }

    // 主测段: 循环内不插 barrier (dst 轮转无重叠无 RAW, ISA 不要求), 让 MTE2 流水重叠;
    //   仅测段尾一次 barrier 排空 MTE2 后读 cycle → 测稳态峰值带宽
    for (uint32_t s = 0; s < numSamples; s++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t r = 0; r < repeats; r++) {
            uint32_t dstOff = (r % l1Slots) * halfCount;
            uint32_t srcOff = (r % srcSlots) * srcStride;
            DataCopy(l1[dstOff], gSrc[srcOff], halfCount);
        }
        PipeBarrier<PIPE_MTE2>();
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmCycles.SetValue(s, t1 - t0);
        // 不读 l1.GetValue(0): L1 物理上 scalar pipe 不可寻址
        (void)gSink;
    }
}

// ---- host 可调用的 launch 包装 (内核调用符 <<<>>> 只能在此 device 编译单元里用) ----
#ifndef ASCENDC_CPU_DEBUG
void m2_do(uint32_t blockDim, void* stream, uint8_t* srcGm,
           uint8_t* cyclesOut, uint8_t* baseOut, uint8_t* sinkOut,
           uint32_t numSamples, uint32_t halfCount, uint32_t srcHalfs, uint32_t repeats) {
    m2_kernel<<<blockDim, nullptr, stream>>>(srcGm, cyclesOut, baseOut, sinkOut,
                                             numSamples, halfCount, srcHalfs, repeats);
}
#endif
