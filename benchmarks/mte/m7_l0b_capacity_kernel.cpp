// M7-L0B 容量 (AIC-only) — declared 64 KB —— device 侧 kernel + launch 包装
// kernel 仅校验 declared 上限可编可跑 (超界是 ccec 编译期 static_assert); L0B scalar pipe 不可寻址 → 不读 sink.

#include "kernel_operator.h"
#include "../../common/cycle.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void m7_l0b_kernel(GM_ADDR sinkOut) {
    if (GetBlockIdx() != 0) { return; }
    GlobalTensor<float> g;
    g.SetGlobalBuffer((__gm__ float*)sinkOut, 1);

    TPipe pipe;
    TBuf<TPosition::B2> buf;
    pipe.InitBuffer(buf, 64 * 1024);
    // L0B scalar pipe 不可寻址 → 不读 sink, 仅 InitBuffer 校验
    (void)buf;
    g.SetValue(0, 0.0f);
}

// ---- host 可调用的 launch 包装 (内核调用符 <<<>>> 只能在此 device 编译单元里用) ----
#ifndef ASCENDC_CPU_DEBUG
void m7_l0b_do(uint32_t blockDim, void* stream, uint8_t* sinkOut) {
    m7_l0b_kernel<<<blockDim, nullptr, stream>>>(sinkOut);
}
#endif
