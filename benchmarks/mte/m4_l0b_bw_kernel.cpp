// M4 - L0B 入带宽 (GB/s) — 同 MTE1 通道, dst 切到 L0B —— device 侧 kernel + launch 包装
//
// 关系: L0A 与 L0B 共用 MTE1 通道 (仅 dst routing 不同), 数值应与 M1/M3 接近;
//       若显著差异则反映 MTE1 在 dst 选 A2 vs B2 时的路由 / port 偏差.
// 与 Accel-Sim 对照: 同 M1/M3, GPU `l1_bw_32f.cu` 物理量为 thread-level 聚合, 不可数值直接对比.
//
// 测什么: L1 → L0B 写带宽 (PIPE_MTE1)
// 怎么测: 同 M3, dst 换成 TPosition::B2; 扫 4KB..64KB;
//         REPEATS 次 LoadData(l0b, l1, repeatTimes=halfCount/256 个 fractal), dst 轮转 (slots=L0B/tile): size ≤ 32KB slots≥2
//         dst 不重叠无 RAW → 按 api_07_0103/0271 循环内不插 barrier; size=64KB 满 L0B slots=1 dst 重合,
//         因不读回 L0B 只测搬运耗时, 省略 barrier 不影响 throughput; 测段尾一次 barrier 排空后读 cycle
//         → MTE1 流水重叠的稳态带宽; 总搬运字节数 / 总 cycle = L1→L0B 峰值带宽
//         baseline 同骨架 (尾 barrier, 不发 DataCopy)
// 注意: 逐条插 barrier 会人为串行化 MTE1 压低带宽; 地址轮转防合并但不串行 → 测峰值 throughput.
// 防优化: src GM 加载到 l1; L0B 同样 scalar pipe 不可寻址, 不读 sink (LoadData 指令本身不会被 DCE)
//
// 输出: results/raw/m4_l0b_bw.csv 列 size_bytes, cycle_total, repeats, baseline

#include "kernel_operator.h"
#include "../../common/cycle.h"

using namespace AscendC;

constexpr uint32_t M4_REPEATS = 64;
constexpr uint32_t M4_WARMUP  = 4;
constexpr uint32_t M4_L0B_CAP_BYTES = 64 * 1024;

extern "C" __global__ __aicore__ void m4_kernel(GM_ADDR srcGm,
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
    TBuf<TPosition::B1> bufL1;
    TBuf<TPosition::B2> bufL0;
    pipe.InitBuffer(bufL1, halfCount * sizeof(half));
    pipe.InitBuffer(bufL0, M4_L0B_CAP_BYTES);
    LocalTensor<half> l1 = bufL1.Get<half>();
    LocalTensor<half> l0 = bufL0.Get<half>();

    DataCopy(l1, gSrc, halfCount);
    mubench::SyncCrossPipe<HardEvent::MTE2_MTE1>();

    uint32_t slots = (M4_L0B_CAP_BYTES / 2) / halfCount;
    if (slots == 0) slots = 1;

    // L1→L0B 唯一合法通路是 LoadData (PIPE_MTE1); repeatTimes 覆盖 halfCount 对应的 16×16 fractal 数,
    // 每次搬运字节数 = repeatTimes * 512B = halfCount * 2B, 与原 DataCopy 同 → size_bytes 列不变
    LoadData2dParams ld;
    ld.repeatTimes = halfCount / 256; ld.srcStride = 1; ld.dstGap = 0; ld.ifTranspose = false;

    for (uint32_t i = 0; i < M4_WARMUP; i++) {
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
        for (uint32_t r = 0; r < M4_REPEATS; r++) {
            uint32_t off = (r % slots) * halfCount;
            LoadData(l0[off], l1, ld);
        }
        PipeBarrier<PIPE_MTE1>();
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmCycles.SetValue(s, t1 - t0);
        // 不读 l0.GetValue(0): L0B 物理上 scalar pipe 不可寻址
        (void)gSink;
    }
}

// ---- host 可调用的 launch 包装 (内核调用符 <<<>>> 只能在此 device 编译单元里用) ----
#ifndef ASCENDC_CPU_DEBUG
void m4_do(uint32_t blockDim, void* stream, uint8_t* srcGm,
           uint8_t* cyclesOut, uint8_t* baseOut, uint8_t* sinkOut,
           uint32_t numSamples, uint32_t halfCount) {
    m4_kernel<<<blockDim, nullptr, stream>>>(srcGm, cyclesOut, baseOut, sinkOut, numSamples, halfCount);
}
#endif
