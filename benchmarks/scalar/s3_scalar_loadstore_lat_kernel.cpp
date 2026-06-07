// S3 - 标量访存 (UB) 延迟 (cycles) —— device 侧 kernel + launch 包装
//
// 测什么: Scalar 对 UB 的 load 与 store 各自的端到端延迟 (分离, 不串联)
// 怎么测:
//   load_lat:  pointer-chasing — buf[i] = (i + STEP) % N, 然后
//              p = buf.GetValue(p); p = buf.GetValue(p); ... CHAIN_LEN 次,
//              形成强 RAW load chain, 暴露单次 load 的真实延迟
//   store_lat: WAW chain — 连续 CHAIN_LEN 次 SetValue(SLOT, v++) 同一 SLOT 写不同值,
//              无中间 load, 暴露 store 流水的"发射间隔"（与 load 路径分离）
// 为什么这样设计: Scalar 单元访问 UB 的 read / write 路径属于不同 stage;
//                 RAW chain 测 load latency, WAW chain 测 store throughput-side latency;
//                 两段独立 baseline 各自对称扣骨架:
//                   baseline_load:  每轮 buf.GetValue((i*STEP)&mask) — 索引随 i 变化(防 LICM 提出循环)
//                                   但不依赖载入值(无 chase RAW), 测 GetValue 发射开销, 与 load 对称
//                   baseline_store: 含 sd[i&15] 取数但不发 SetValue, 与 store 对称
// 防优化: load 累加 p 写 GM; store 用 v = v + load_seed (load_seed 来自 GM) 保证编译期不可知
//         最终 buf[SLOT] DataCopyPad 回 GM 防 store 被消除
//
// 输出列(host 侧): load_cycle, store_cycle, baseline_load, baseline_store

#include "kernel_operator.h"
#include "../../common/cycle.h"

using namespace AscendC;

constexpr uint32_t S3_CHAIN_LEN  = 1024;
constexpr uint32_t S3_WARMUP     = 8;
constexpr uint32_t S3_BUF_ELEMS  = 1024;   // UB 4KB int32 ring

extern "C" __global__ __aicore__ void s3_kernel(GM_ADDR seedGm, GM_ADDR loadOut, GM_ADDR storeOut,
                                                GM_ADDR baselineLoadOut, GM_ADDR baselineStoreOut,
                                                GM_ADDR sinkOut, uint32_t numSamples) {
    GlobalTensor<int32_t>  gSeed;
    GlobalTensor<uint64_t> gmLoad, gmStore, gmBaseLoad, gmBaseStore;
    GlobalTensor<int32_t>  gmSink;
    gSeed.SetGlobalBuffer((__gm__ int32_t*)seedGm, 16);
    gmLoad.SetGlobalBuffer((__gm__ uint64_t*)loadOut, numSamples);
    gmStore.SetGlobalBuffer((__gm__ uint64_t*)storeOut, numSamples);
    gmBaseLoad.SetGlobalBuffer((__gm__ uint64_t*)baselineLoadOut, numSamples);
    gmBaseStore.SetGlobalBuffer((__gm__ uint64_t*)baselineStoreOut, numSamples);
    gmSink.SetGlobalBuffer((__gm__ int32_t*)sinkOut, numSamples * 2);

    if (GetBlockIdx() != 0) { return; }

    TPipe pipe;
    TBuf<TPosition::VECCALC> bufA, bufSeed;
    pipe.InitBuffer(bufA, S3_BUF_ELEMS * sizeof(int32_t));
    pipe.InitBuffer(bufSeed, 64);  // 64B = 16 个 int32 seed
    LocalTensor<int32_t> buf  = bufA.Get<int32_t>();
    LocalTensor<int32_t> ubSd = bufSeed.Get<int32_t>();

    // pointer-chasing 表: 步长 257 (与 1024 互素), 单环
    const uint32_t STEP = 257;
    for (uint32_t i = 0; i < S3_BUF_ELEMS; i++) {
        buf.SetValue(i, (int32_t)((i + STEP) % S3_BUF_ELEMS));
    }
    mubench::FenceAll();

    // 16 个 GM seed 落到 scalar 寄存器: 主测段每轮取 sd[i&15] 当 store 值,
    // 编译期不可知 → 阻止 SCEV 把 store chain 折叠/消除
    DataCopyExtParams cp{1, sizeof(int32_t) * 16, 0, 0, 0};
    DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
    DataCopyPad(ubSd, gSeed, cp, pad);
    mubench::SyncCrossPipe<HardEvent::MTE2_S>();
    int32_t sd[16];
    for (uint32_t k = 0; k < 16; k++) sd[k] = ubSd.GetValue(k);
    int32_t seed = sd[0];

    for (uint32_t i = 0; i < S3_WARMUP; i++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        (void)(t1 - t0);
    }

    // baseline_load: N 次 buf.GetValue(idx), 每轮 idx 随 i 变化但不依赖载入值 →
    //   测"每轮 GetValue 发射 + 索引算"的对称开销, 不含 pointer-chasing 的 RAW 串行延迟.
    //   关键: 主测 load `p = buf.GetValue(p)` 下一索引依赖载入值 (真 RAW chain), 故 baseline 必须
    //   用一个编译期不可提出循环、但不形成 chase 依赖的索引. 用 idx = (i*STEP) & (BUF_ELEMS-1):
    //   随 i 单调变化 → LICM 无法把 GetValue 提出循环 (若用循环不变索引 GetValue(seed), seed 不变
    //   会被 LICM 提出, baseline 退化≈纯 fence → load-baseline 失真); 索引只来自循环变量 i, 不来自上一轮
    //   载入值 → 无 load-use chase 依赖, 各 load 可流水重叠. BUF_ELEMS 为 2 的幂, & 掩码即取模.
    //   不加 volatile, 与主测 `p = buf.GetValue(p)` 非 volatile 对称.
    //   volatile 强制 store/reload, 主测可寄存器分配 → baseline cycle inflate → latency 高估.
    //   防 DCE: dummy 末轮存活 + 末尾 sink, 配合 #pragma unroll 1 与 sd/seed 运行时不可知.
    for (uint32_t s = 0; s < numSamples; s++) {
        int32_t p = seed;
        int32_t dummy = 0;
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t i = 0; i < S3_CHAIN_LEN; i++) {
            uint32_t idx = (i * STEP) & (S3_BUF_ELEMS - 1);
            dummy = buf.GetValue(idx);
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmBaseLoad.SetValue(s, t1 - t0);
        gmSink.SetValue(s * 2 + 0, p + dummy);  // 末轮 dummy 入 sink → 阻止整段 load chain 被 DCE
    }

    // baseline_store: 含 sd[i&15] 取数 (跟 store 主测同款数组访问路径), 不发 SetValue
    // → store_cycle - baseline_store 才是纯 store-issue 净 cycle
    for (uint32_t s = 0; s < numSamples; s++) {
        int32_t v = seed;
        int32_t dummy = 0;
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t i = 0; i < S3_CHAIN_LEN; i++) {
            // baseline_store 含 (v + sd[i&15]) scalar add 对称主测的 `v + sd[i&15]`,
            //   否则差值多扣 1 个 add cycle, store 延迟系统性高估.
            // 不加 volatile, 与主测 `buf.SetValue(SLOT, v + sd[i&15])` 非 volatile 对称.
            //   volatile 强制 store/reload, 主测 SetValue 入参可寄存器分配 → baseline cycle inflate
            //   → store_cycle - baseline_store 把 store/reload 当负贡献扣给 store, 高估 store-issue 净 cycle.
            //   防 DCE: dummy 末轮入 sink + sd[i&15] 运行时不可知 + #pragma unroll 1.
            dummy = v + sd[i & 15];
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmBaseStore.SetValue(s, t1 - t0);
        gmSink.SetValue(s * 2 + 1, v + dummy);  // slot s*2+0 已被 baseline_load 占, 用 s*2+1; dummy 入 sink 阻 DCE
    }

    // load_lat: 纯指针追逐 (RAW)
    for (uint32_t s = 0; s < numSamples; s++) {
        int32_t p = seed;
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t i = 0; i < S3_CHAIN_LEN; i++) {
            p = buf.GetValue(p);
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmLoad.SetValue(s, t1 - t0);
        gmSink.SetValue(s * 2 + 0, p);
    }

    // store_lat: WAW chain, 连续写同一 SLOT, 不读
    const uint32_t SLOT = 0;
    for (uint32_t s = 0; s < numSamples; s++) {
        int32_t v = seed;
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
#pragma unroll 1
        for (uint32_t i = 0; i < S3_CHAIN_LEN; i++) {
            // sd[i&15] (GM 加载的 16 个伪随机) 编译期不可知 → SCEV 无法把 store chain 折叠成闭式
            buf.SetValue(SLOT, v + sd[i & 15]);
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmStore.SetValue(s, t1 - t0);
        // 末尾读一次 SLOT 写 GM, 确保 store chain 真实发生
        gmSink.SetValue(s * 2 + 1, buf.GetValue(SLOT));
    }
}

// ---- host 可调用的 launch 包装 (内核调用符 <<<>>> 只能在此 device 编译单元里用) ----
#ifndef ASCENDC_CPU_DEBUG
void s3_do(uint32_t blockDim, void* stream, uint8_t* seedGm, uint8_t* loadOut, uint8_t* storeOut,
           uint8_t* baselineLoadOut, uint8_t* baselineStoreOut, uint8_t* sinkOut,
           uint32_t numSamples) {
    s3_kernel<<<blockDim, nullptr, stream>>>(seedGm, loadOut, storeOut, baselineLoadOut,
                                             baselineStoreOut, sinkOut, numSamples);
}
#endif
