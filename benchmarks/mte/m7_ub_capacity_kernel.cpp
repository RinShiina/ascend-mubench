// M7-UB - UB (Unified Buffer) 容量 (AIV-only) —— device 侧 kernel + launch 包装
//
// declared_kb: 192 KB (官方 spec, dav-c220 vec)
// 注: 超 SoC 上限的 InitBuffer 是 ccec 编译期 static_assert 失败, 不可能 runtime 探测;
//   本 kernel 仅校验 declared 上限可编可跑, 真正"observed"以 SDK 查询为准 (host 侧).
// 防优化: kernel 内 Duplicate + SetValue 写一格 GM, 避免被 DCE.

#include "kernel_operator.h"
#include "../../common/cycle.h"

using namespace AscendC;

// 仅在 declared 上限 (192 KB) 跑一次, 校验 kernel 能跑通
extern "C" __global__ __aicore__ void m7_ub_kernel(GM_ADDR sinkOut) {
    if (GetBlockIdx() != 0) { return; }
    GlobalTensor<float> g;
    g.SetGlobalBuffer((__gm__ float*)sinkOut, 1);

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 192 * 1024);
    LocalTensor<float> ub = buf.Get<float>();
    Duplicate(ub, 1.0f, 64);
    PipeBarrier<PIPE_V>();
    g.SetValue(0, ub.GetValue(0));   // VECCALC 在 UB 上, scalar pipe 可寻址 OK
}

// ---- host 可调用的 launch 包装 (内核调用符 <<<>>> 只能在此 device 编译单元里用) ----
#ifndef ASCENDC_CPU_DEBUG
void m7_ub_do(uint32_t blockDim, void* stream, uint8_t* sinkOut) {
    m7_ub_kernel<<<blockDim, nullptr, stream>>>(sinkOut);
}
#endif
