// 设备端 cycle counter wrapper + 防优化原语
//
// 重要文档结论 (核实自 Ascend C 官方文档):
//   1. GetSystemCycle 单位是 50 MHz tick (20 ns/tick), 不是 AI Core 1.8 GHz 主频
//   2. PipeBarrier<PIPE_S>() 是硬件错误, 禁止! Scalar pipe 同 pipe 内排空只能靠
//      自然程序顺序, 不暴露 fence. 跨 pipe 同步要用 SetFlag/WaitFlag.
//   3. SetFlag/WaitFlag 的 eventID 必须 FetchEventID 动态分配, 不能手写 EVENT_ID0
#pragma once

#include "kernel_operator.h"

namespace mubench {

// AI Core 内 64-bit free-running cycle counter (50 MHz / 20 ns); AIC/AIV 各自独立, 跨核相减无意义
__aicore__ inline uint64_t ReadCycle() {
    return AscendC::GetSystemCycle();
}

// 在 cycle 测量段前后强制 pipeline 排空, 避免上下游指令污染
// 注意: 不接受 PIPE_S — 调用 PipeBarrier<PIPE_S>() 会硬件错误
// 注: pipe_t / PIPE_S / PIPE_ALL 在 CANN 8.2.RC1 里是全局符号(由 cce_aicore_intrinsics.h
//     定义), 不在 AscendC:: 命名空间; 用不带前缀的全局名, 各版本/各卡都成立。
template <pipe_t P>
__aicore__ inline void FencePipe() {
    static_assert(P != PIPE_S, "PipeBarrier<PIPE_S>() is a hardware error; use FenceAll or HardEvent sync");
    AscendC::PipeBarrier<P>();
}

// PIPE_ALL 屏障: 等待所有 pipe 排空; 单次开销 ~10-30 cycle, 标定后需减掉
__aicore__ inline void FenceAll() {
    AscendC::PipeBarrier<PIPE_ALL>();
}

// 动态获取 HardEvent 的 eventID (不要手写 EVENT_ID0 — SoC 间常量定义可能不同)
// 注: GetTPipePtr 在 CANN 8.2.RC1 是全局函数(返回 AscendC::TPipe*), 不在 AscendC:: 命名空间;
//     与 pipe_t / PIPE_S / PIPE_ALL 同理, 用不带前缀的全局名。
template <AscendC::HardEvent E>
__aicore__ inline int32_t FetchEventID() {
    return static_cast<int32_t>(GetTPipePtr()->FetchEventID(E));
}

// 跨 pipe 同步快捷封装: 一对 SetFlag + WaitFlag
template <AscendC::HardEvent E>
__aicore__ inline void SyncCrossPipe() {
    int32_t evt = FetchEventID<E>();
    AscendC::SetFlag<E>(evt);
    AscendC::WaitFlag<E>(evt);
}

// 防 DCE 的伪写回: 把累加器值写一格 GM, 编译器无法消除整个依赖链
template <class T>
__aicore__ inline void SinkToGM(AscendC::GlobalTensor<T>& gm, uint32_t idx, T val) {
    gm.SetValue(idx, val);
}

}  // namespace mubench
