// M6 - DDR / HBM 访存延迟 (cycles) —— device 侧 kernel + launch 包装
//
// 测什么: AIV 单条最小粒度 GM → UB 拷贝的首字延迟, 随 STRIDE 增加趋于真实 HBM latency
// 怎么测: 扫 STRIDE ∈ {4KB, 8KB, 16KB, 64KB, 256KB, 512KB} (按 half 元素);
//         防 L2 命中: gmHalfs = maxStride * (CHAIN_LEN+2) ≈ 537MB ≥ 2× L2 (=384 MB, 因 910B L2 ≈ 192 MB),
//         random walk window = addrCap × stride ≈ gmHalfs ≈ 537MB ≫ L2 (xorshift32+GetValue 反馈
//         让 walk 在整个 GM 区段随机跳, 不是线性 stride × chain_len 窗口) → 大 stride 真正暴露 HBM 首字延迟.
//         CHAIN_LEN 次 DataCopyPad 32B GM → UB; 每次拷贝后 SetFlag/WaitFlag<MTE2_S>
//         (eventID 主测段外 AllocEventID, 段内复用同 ID, 段后 ReleaseEventID, 规避
//         FetchEventID 在 1024 次循环里反复获取同 ID 的 api_07_0116 软警告) 等 MTE2
//         完成, 再 GetValue(i % COPY_HALF) 取出标量 p, p 参与决定下一次 GM offset (混入 xorshift).
//         这样形成真 RAW data dep: 下一次 MTE2 的地址依赖上一次 MTE2 的搬运结果,
//         首字必须落 UB 才能继续 → 测的是访存"完成时刻", 不是 issue interval.
//         latency = (cycle_total - baseline) / CHAIN_LEN
//         baseline 跑相同骨架 (SyncCrossPipe + GetValue + xorshift), 但不发 DataCopyPad,
//         扣掉同步 + 标量计算开销, 留下纯访存 cycle.
//         小 STRIDE 命中 cache; 大 STRIDE 暴露真 HBM 延迟, 看 latency 在哪饱和
// 防优化: 末次 ub[0] 写 GM; p 喂回地址形成数据依赖; STRIDE 由 host 参数化, 每个 STRIDE 一次 launch
//
// 输出: results/raw/m6_hbm_lat.csv 列 stride_halfs, cycle_total, baseline

#include "kernel_operator.h"
#include "../../common/cycle.h"

using namespace AscendC;

constexpr uint32_t M6_CHAIN_LEN  = 1024;
constexpr uint32_t M6_WARMUP     = 4;
constexpr uint32_t M6_COPY_HALF  = 16;            // 16 half = 32B 最小粒度

extern "C" __global__ __aicore__ void m6_kernel(GM_ADDR srcGm,
                                                GM_ADDR cyclesOut, GM_ADDR baseOut, GM_ADDR sinkOut,
                                                uint32_t numSamples, uint32_t stride, uint32_t gmHalfs) {
    GlobalTensor<half>     gSrc;
    GlobalTensor<uint64_t> gmCycles, gmBase;
    GlobalTensor<half>     gSink;
    gSrc.SetGlobalBuffer((__gm__ half*)srcGm, gmHalfs);
    gmCycles.SetGlobalBuffer((__gm__ uint64_t*)cyclesOut, numSamples);
    gmBase.SetGlobalBuffer((__gm__ uint64_t*)baseOut, numSamples);
    gSink.SetGlobalBuffer((__gm__ half*)sinkOut, numSamples);

    if (GetBlockIdx() != 0) { return; }

    TPipe pipe;
    TBuf<TPosition::VECCALC> bufUB;
    pipe.InitBuffer(bufUB, M6_COPY_HALF * sizeof(half));
    LocalTensor<half> ub = bufUB.Get<half>();

    for (uint32_t i = 0; i < M6_WARMUP; i++) {
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        (void)(t1 - t0);
    }

    // baseline: 同样跑 CHAIN_LEN 圈骨架 (GetValue + xorshift), 但不发 DataCopyPad.
    // baseline 故意不调 SyncCrossPipe — 测的就是 "无 MTE2→S 同步" 基线, 主测扣减后
    // 净 cycle 包含 同步开销 + 真访存延迟; 同时避免连续 FetchEventID 复用 ID 的
    // api_07_0116 软警告 (循环体内无前置 MTE2 op, 连续 SetFlag/WaitFlag 复用同 ID
    // 可能导致程序卡死, 文档不推荐).
    {
        // addrCap0 用 runtime 变量 stride 算 (与主测 addrCap 同款), 让 baseline 的 modulo
        //   模数随档变化 → 与主测的 udiv runtime 变量两边硬件 cost 对称扣减.
        //   若用常数模数, 编译器会走 magic-number reciprocal, 与主测 udiv 不对称,
        //   减出的 latency 含 modulo 残余偏移.
        const uint32_t addrCap0 = (gmHalfs - M6_COPY_HALF) / stride;
        for (uint32_t s = 0; s < numSamples; s++) {
            uint32_t off = 0;
            mubench::FenceAll();
            uint64_t t0 = mubench::ReadCycle();
            mubench::FenceAll();
#pragma unroll 1
            for (uint32_t i = 0; i < M6_CHAIN_LEN; i++) {
                // 用 (i % COPY_HALF) 让 GetValue 的索引 i 依赖, 防止编译器
                // 把 loop-invariant 的 GetValue(0) 提出循环 — 主测每轮 DataCopyPad
                // 重写 ub, GetValue 不可提升; baseline 不做 DataCopyPad, 若索引常量
                // 则可能被提升, 导致主-baseline 差值多扣一个 GetValue 开销.
                int32_t p = (int32_t)ub.GetValue(i % M6_COPY_HALF);
                uint32_t x = (uint32_t)(i + 1) ^ ((uint32_t)(s + 1) * 0x9E3779B9u) ^ (uint32_t)p;
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                off = ((off + x) % addrCap0);
            }
            mubench::FenceAll();
            uint64_t t1 = mubench::ReadCycle();
            gmBase.SetValue(s, t1 - t0);
            // 防 off 被 DCE
            if (off == 0xFFFFFFFFu) { gSink.SetValue(s, ub.GetValue(0)); }
        }
    }

    // 防 prefetch + 真 RAW data dep:
    //   1) xorshift32 打乱 i, 让静态地址流不可预测, 避免 HW prefetcher 命中
    //   2) 每次 DataCopyPad 后 SetFlag<MTE2_S>/WaitFlag<MTE2_S>, 把 UB 等到 ready,
    //      GetValue(ub[0]) 取标量 p
    //   3) 把 p 混入下一次地址计算 (off = (off + xorshift(i,s,p)) % addrCap * stride),
    //      下一条 MTE2 的地址必须等当前 MTE2 写完 UB 才能确定 → 真 RAW chain.
    // 主测段 CHAIN_LEN=1024 次循环连续 SetFlag/WaitFlag, 若用 FetchEventID 每轮
    //   动态获取相同 ID → 命中 api_07_0116 软警告 "相同流水连续调用 SetFlag/WaitFlag,
    //   如果两次传入的 ID 都是使用 FetchEventID 获取的, 因为两者 ID 相同会出现程序
    //   卡死等未定义行为, 这时推荐用户使用 AllocEventID". 故在主测段循环外
    //   AllocEventID 一次, 循环内复用同一 ID, 段后 ReleaseEventID.
    // host 把 GM 初始化成 pS[i] = 0x3C00 + (i & 0x3F), 不同地址读到不同 half 值, p 真正变化.
    // scalar 算地址不需要回程同步 (S → MTE2 在同核内由 issue 顺序保证).
    // stride 仍控制 "平均步长" 的物理量级 (4KB / 8KB / 16KB / 64KB / 256KB).
    const uint32_t addrCap = (gmHalfs - M6_COPY_HALF) / stride;  // 多少个 stride 段
    TEventID evMte2S = GetTPipePtr()->AllocEventID<HardEvent::MTE2_S>();
    for (uint32_t s = 0; s < numSamples; s++) {
        uint32_t off = 0;
        mubench::FenceAll();
        uint64_t t0 = mubench::ReadCycle();
        mubench::FenceAll();
        DataCopyExtParams cp{1, static_cast<uint32_t>(M6_COPY_HALF * sizeof(half)), 0, 0, 0};
        DataCopyPadExtParams<half> pad{false, 0, 0, 0};
#pragma unroll 1
        for (uint32_t i = 0; i < M6_CHAIN_LEN; i++) {
            DataCopyPad(ub, gSrc[off * stride], cp, pad);
            SetFlag<HardEvent::MTE2_S>(evMte2S);
            WaitFlag<HardEvent::MTE2_S>(evMte2S);
            // GetValue(i % COPY_HALF) 与 baseline 对称扣 modulo cost.
            //   ub 每轮被 DataCopyPad 重写, GetValue 不会被 LICM 提升, 用变量索引安全;
            //   若用常量索引 GetValue(0), 比 baseline 少一拍 modulo, 差值多扣给主测 →
            //   latency 偏低估.
            int32_t p = (int32_t)ub.GetValue(i % M6_COPY_HALF);
            // xorshift32 伪随机, 混入 p (上次访存结果) 形成 RAW data dep
            uint32_t x = (uint32_t)(i + 1) ^ ((uint32_t)(s + 1) * 0x9E3779B9u) ^ (uint32_t)p;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            off = ((off + x) % addrCap);
        }
        mubench::FenceAll();
        uint64_t t1 = mubench::ReadCycle();
        gmCycles.SetValue(s, t1 - t0);
        gSink.SetValue(s, ub.GetValue(0));
    }
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_S>(evMte2S);
}

// ---- host 可调用的 launch 包装 (内核调用符 <<<>>> 只能在此 device 编译单元里用) ----
#ifndef ASCENDC_CPU_DEBUG
void m6_do(uint32_t blockDim, void* stream, uint8_t* srcGm,
           uint8_t* cyclesOut, uint8_t* baseOut, uint8_t* sinkOut,
           uint32_t numSamples, uint32_t stride, uint32_t gmHalfs) {
    m6_kernel<<<blockDim, nullptr, stream>>>(srcGm, cyclesOut, baseOut, sinkOut,
                                             numSamples, stride, gmHalfs);
}
#endif
