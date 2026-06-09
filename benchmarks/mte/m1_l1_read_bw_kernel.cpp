// M1 - L1 Buffer 读带宽 (GB/s) — MTE1 单通道 L1→L0A 稳态搬运带宽 —— device 侧 kernel + launch 包装
//
// 与 Accel-Sim 对照: Accel-Sim `ubench/l1_cache/l1_bw_32f/l1_bw_32f.cu` 测 GPU L1 cache
//          thread-level LDG 并发的聚合带宽 (多 warp × 多 thread 同时发射 cache port), 循环内
//          无逐条同步让 load 流水重叠. 本测对齐其做法: 循环内不插 barrier, 测单 AIC 单 MTE1
//          通道流水重叠的稳态带宽. 但 GPU 聚合的是 thread-level 并发, NPU 是单通道流水深度,
//          物理来源不同, 数值不可直接对比. M3/M4 与 M1 共用此通道, 是 sanity check.
//
// 测什么: L1 → L0A 连续大块搬运的稳态 MTE1 流水带宽 (AIC, PIPE_MTE1)
// 怎么测: 扫 size ∈ {4KB..64KB} (L0A 上限 64KB);
//         REPEATS 次 LoadData(l0a, l1, repeatTimes=halfCount/256 个 fractal), dst 用 l0[(r%slots)*halfCount] 轮转
//         (slots=L0A/tile): size ≤ 32KB 时 slots≥2, 相邻 dst 不重叠且无 RAW → 按 api_07_0103/0271
//         (仅 dst 重叠或有数据依赖才需 PipeBarrier) 循环内不插 barrier; size=64KB 占满 L0A 时 slots=1
//         dst 重合, 本应插 barrier 保数据正确, 但本测不读回 L0A、只测搬运耗时, 省略 barrier 不影响
//         throughput (MTE1 单流水按序把全部字节搬完);
//         故循环内不插 barrier, 让 MTE1 流水重叠发射, 测段尾一次 barrier 排空后读 cycle
//         → 总搬运字节数 / 总 cycle = MTE1 稳态峰值带宽
//         BW = (REPEATS * size_bytes) / (cycles / clock_hz)
//         baseline 同骨架 (FenceAll + 尾 barrier, 不发 DataCopy) 扣测量骨架开销
// 注意: 逐条插 barrier 会人为串行化 MTE1, 把稳态带宽压成 issue-interval 带宽 (系统性偏低);
//       本测保留地址轮转防合并, 但不串行 → 测的是峰值 throughput, 不是单次拷贝 latency.
// 防优化: LoadData 本身是 MTE 指令编译器不会消除; src GM 加载使 dst 不能预知;
//         L0A 物理上对 scalar pipe 不可寻址 (无 GetValue 路径), 因此不在 L0A 上读 sink —
//         若要伪写回需走 L0A→L1→UB→GM 全链, 这里因 LoadData 已是必有副作用所以省略.
//
// 输出: results/raw/m1_l1_read_bw.csv 列 size_bytes, cycle_total, repeats, baseline

#include "kernel_operator.h"
#include "../../common/cycle.h"

using namespace AscendC;

constexpr uint32_t M1_REPEATS = 64;
constexpr uint32_t M1_WARMUP  = 4;
constexpr uint32_t M1_L0A_CAP_BYTES = 64 * 1024;

extern "C" __global__ __aicore__ void m1_kernel(GM_ADDR srcGm,
                                                GM_ADDR cyclesOut, GM_ADDR baseOut, GM_ADDR sinkOut,
                                                uint32_t numSamples, uint32_t halfCount) {
    // 910B(分离架构, dav_c220) 核函数直调缺省按 AIV 下发, 执行 Mmad/LoadData/Fixpipe 会 aicore 异常(507015);
    // 强制 Cube Only. 310P(__CCE_AICORE__==200) 非分离架构, 不需也无此设置 → guard 住不破其编译.
#if __CCE_AICORE__ == 220
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#endif
    GlobalTensor<half>     gSrc;
    GlobalTensor<uint64_t> gmCycles, gmBase;
    GlobalTensor<half>     gSink;
    gSrc.SetGlobalBuffer((__gm__ half*)srcGm, halfCount);
    gmCycles.SetGlobalBuffer((__gm__ uint64_t*)cyclesOut, numSamples);
    gmBase.SetGlobalBuffer((__gm__ uint64_t*)baseOut, numSamples);
    gSink.SetGlobalBuffer((__gm__ half*)sinkOut, numSamples);

    if (GetBlockIdx() != 0) { return; }

    TPipe pipe;
    TBuf<TPosition::A1> bufL1;
    TBuf<TPosition::A2> bufL0;
    pipe.InitBuffer(bufL1, halfCount * sizeof(half));
    pipe.InitBuffer(bufL0, M1_L0A_CAP_BYTES);        // 用满 L0A 防 dst 复用太频繁
    LocalTensor<half> l1 = bufL1.Get<half>();
    LocalTensor<half> l0 = bufL0.Get<half>();

    DataCopy(l1, gSrc, halfCount);
    mubench::SyncCrossPipe<HardEvent::MTE2_MTE1>();

    // L0A 能容纳的 slot 数 (按 halfCount 切): slots = L0A_CAP_BYTES / (halfCount * 2)
    uint32_t slots = (M1_L0A_CAP_BYTES / 2) / halfCount;
    if (slots == 0) slots = 1;

    // L1→L0A 唯一合法通路是 LoadData (PIPE_MTE1); repeatTimes 覆盖 halfCount 对应的 16×16 fractal 数,
    // 每次搬运字节数 = repeatTimes * 512B = halfCount * 2B, 与原 DataCopy 同 → size_bytes 列不变
    LoadData2dParams ld;
    ld.repeatTimes = halfCount / 256; ld.srcStride = 1; ld.dstGap = 0; ld.ifTranspose = false;

    for (uint32_t i = 0; i < M1_WARMUP; i++) {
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
        PipeBarrier<PIPE_MTE1>();
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmBase.SetValue(s, t1 - t0);
    }

    // 主测段: 循环内不插 barrier (dst 轮转无重叠无 RAW, ISA 不要求), 让 MTE1 流水重叠;
    //   仅测段尾一次 barrier 排空 MTE1 后读 cycle → 测稳态峰值带宽
    for (uint32_t s = 0; s < numSamples; s++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t r = 0; r < M1_REPEATS; r++) {
            uint32_t off = (r % slots) * halfCount;
            LoadData(l0[off], l1, ld);
        }
        PipeBarrier<PIPE_MTE1>();
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmCycles.SetValue(s, t1 - t0);
        // 不读 l0.GetValue(0): L0A 物理上 scalar pipe 不可寻址
        (void)gSink;
    }
}

// ---- host 可调用的 launch 包装 (内核调用符 <<<>>> 只能在此 device 编译单元里用) ----
#ifndef ASCENDC_CPU_DEBUG
void m1_do(uint32_t blockDim, void* stream, uint8_t* srcGm,
           uint8_t* cyclesOut, uint8_t* baseOut, uint8_t* sinkOut,
           uint32_t numSamples, uint32_t halfCount) {
    m1_kernel<<<blockDim, nullptr, stream>>>(srcGm, cyclesOut, baseOut, sinkOut, numSamples, halfCount);
}
#endif
