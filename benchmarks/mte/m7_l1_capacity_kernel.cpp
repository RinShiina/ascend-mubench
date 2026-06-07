// M7-L1 - L1 buffer 容量 (AIC-only) —— device 侧 kernel + launch 包装
//
// declared_kb: 512 KB (官方 spec, dav-c220 cube)
// 注: 超 SoC 上限的 InitBuffer 是 ccec 编译期 static_assert 失败, kernel 只能校验 declared 可编可跑;
//   L1 物理 scalar pipe 不可寻址 → 不读 sink, InitBuffer 通过即说明分配成功. 用 TPosition::A1.

#include "kernel_operator.h"
#include "../../common/cycle.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void m7_l1_kernel(GM_ADDR sinkOut) {
    if (GetBlockIdx() != 0) { return; }
    GlobalTensor<float> g;
    g.SetGlobalBuffer((__gm__ float*)sinkOut, 1);

    TPipe pipe;
    TBuf<TPosition::A1> buf;
    pipe.InitBuffer(buf, 512 * 1024);
    // L1 在 scalar pipe 不可寻址 (无 GetValue 路径); InitBuffer 成功即说明 declared 上限通过
    (void)buf;
    g.SetValue(0, 0.0f);  // 占位写, 让 kernel 端到端跑通
}

// ---- host 可调用的 launch 包装 (内核调用符 <<<>>> 只能在此 device 编译单元里用) ----
#ifndef ASCENDC_CPU_DEBUG
void m7_l1_do(uint32_t blockDim, void* stream, uint8_t* sinkOut) {
    m7_l1_kernel<<<blockDim, nullptr, stream>>>(sinkOut);
}
#endif
