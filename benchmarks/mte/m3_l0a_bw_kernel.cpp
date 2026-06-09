// M3 - L0A 入带宽 (GB/s) — 与 M1 同 MTE1 物理通道的 sanity check —— device 侧 kernel + launch 包装
//
// 关系: M1 命名 "L1 读带宽" (L1 出侧视角), M3 是 "L0A 入带宽" (L0A 入侧视角),
//       物理上是同一条 MTE1 通道, 同一组 LoadData(L0A, L1, ...) 指令,
//       数值应与 M1 接近; 若显著不同则反映测量噪声或 baseline 标定偏差.
// 与 Accel-Sim 对照: 同 M1, GPU `l1_bw_32f.cu` 是 thread-level 聚合, 本测是单通道流水稳态带宽, 物理量不同.
//
// 测什么: L1 → L0A 写带宽 (即 L0A 入侧带宽; PIPE_MTE1) — 与 M1 相同物理通道, 此处复用以重复确认
// 怎么测: 扫 size ∈ {4KB..64KB} (L0A 上限 64KB);
//         REPEATS 次 LoadData(l0a, l1, repeatTimes=halfCount/256 个 fractal), dst 轮转 (slots=L0A/tile): size ≤ 32KB slots≥2
//         dst 不重叠无 RAW → 按 api_07_0103/0271 循环内不插 barrier; size=64KB 满 L0A slots=1 dst 重合,
//         因不读回 L0A 只测搬运耗时, 省略 barrier 不影响 throughput; 测段尾一次 barrier 排空后读 cycle
//         → MTE1 流水重叠的稳态带宽; 总搬运字节数 / 总 cycle = L1→L0A 峰值带宽
//         BW = REPEATS * size_bytes / (cycles / clock_hz); baseline 同骨架 (尾 barrier, 不发 DataCopy)
// 注意: 逐条插 barrier 会人为串行化 MTE1 压低带宽; 地址轮转防合并但不串行 → 测峰值 throughput.
// 防优化: src GM 加载到 l1; 每次 r 写不同 dst 偏移; L0A scalar 不可寻址, 不读 sink (MTE 指令本身不会被 DCE)
//
// 输出: results/raw/m3_l0a_bw.csv 列 size_bytes, cycle_total, repeats, baseline

#include "kernel_operator.h"
#include "../../common/cycle.h"

using namespace AscendC;

constexpr uint32_t M3_REPEATS = 64;
constexpr uint32_t M3_WARMUP  = 4;
constexpr uint32_t M3_L0A_CAP_BYTES = 64 * 1024;

extern "C" __global__ __aicore__ void m3_kernel(GM_ADDR srcGm,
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
    pipe.InitBuffer(bufL0, M3_L0A_CAP_BYTES);
    LocalTensor<half> l1 = bufL1.Get<half>();
    LocalTensor<half> l0 = bufL0.Get<half>();

    DataCopy(l1, gSrc, halfCount);
    mubench::SyncCrossPipe<HardEvent::MTE2_MTE1>();

    uint32_t slots = (M3_L0A_CAP_BYTES / 2) / halfCount;
    if (slots == 0) slots = 1;

    // L1→L0A 唯一合法通路是 LoadData (PIPE_MTE1); repeatTimes 覆盖 halfCount 对应的 16×16 fractal 数,
    // 每次搬运字节数 = repeatTimes * 512B = halfCount * 2B, 与原 DataCopy 同 → size_bytes 列不变
    LoadData2dParams ld;
    ld.repeatTimes = halfCount / 256; ld.srcStride = 1; ld.dstGap = 0; ld.ifTranspose = false;

    for (uint32_t i = 0; i < M3_WARMUP; i++) {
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

    // 主测段: 循环内不插 barrier (dst 轮转无重叠无 RAW), MTE1 流水重叠; 测段尾一次 barrier 排空后读 cycle
    for (uint32_t s = 0; s < numSamples; s++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t r = 0; r < M3_REPEATS; r++) {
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
void m3_do(uint32_t blockDim, void* stream, uint8_t* srcGm,
           uint8_t* cyclesOut, uint8_t* baseOut, uint8_t* sinkOut,
           uint32_t numSamples, uint32_t halfCount) {
    m3_kernel<<<blockDim, nullptr, stream>>>(srcGm, cyclesOut, baseOut, sinkOut, numSamples, halfCount);
}
#endif
