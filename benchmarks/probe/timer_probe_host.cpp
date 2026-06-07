// Timer probe —— host 侧: 判定计数器是否走表 + 用墙钟标定 tick 频率, 落 clock_calib.csv
// (普通 g++ 编, 不含 device intrinsic; 通过 timer_probe_do 调 kernel)
//
// 频率标定原理: kernel 内一段长忙循环记录 GetSystemCycle 差 calib_cycles;
//   host 用 steady_clock 量这段(kernel launch→sync)的真实墙钟 wall_sec;
//   tick 频率 = calib_cycles / wall_sec。kernel 计算时间 ≫ launch 开销, 误差 <1%。
//   → 上卡只跑这一次, 即使文档 50MHz 不准, 事后也能用 calib_cycles 反算真实频率, 不必再排队。

#include "../../common/runner.h"
#include <cstdio>
#include <cstdint>
#include <string>
#include <chrono>

extern void timer_probe_do(uint32_t blockDim, void* stream, uint8_t* rawOut, uint8_t* calibOut,
                           uint8_t* sinkOut);

int main(int argc, char** argv) {
    using namespace mubench;
    const uint32_t N = 16;   // 与 kernel 内 PROBE_N 同值
    const std::string outDir = argc > 1 ? argv[1] : "results/raw";

    RunnerInit();
    void* stream = CreateStream();

    void* dRaw   = AllocDevice(sizeof(uint64_t) * N);
    void* dCalib = AllocDevice(sizeof(uint64_t) * 1);
    void* dSink  = AllocDevice(sizeof(int64_t) * 1);
    void* hRaw   = AllocHost(sizeof(uint64_t) * N);
    void* hCalib = AllocHost(sizeof(uint64_t) * 1);

    // 墙钟夹住 launch→sync (kernel 内长忙循环 ~0.2-0.5s, 远大于 launch 开销)
    auto wall0 = std::chrono::steady_clock::now();
    timer_probe_do(1, stream, (uint8_t*)dRaw, (uint8_t*)dCalib, (uint8_t*)dSink);
    SyncStream(stream);
    auto wall1 = std::chrono::steady_clock::now();
    double wall_sec = std::chrono::duration<double>(wall1 - wall0).count();

    MemcpyD2H(hRaw, dRaw, sizeof(uint64_t) * N);
    MemcpyD2H(hCalib, dCalib, sizeof(uint64_t) * 1);

    const uint64_t* p = (const uint64_t*)hRaw;
    printf("=== GetSystemCycle 走表探针 (连续 raw 读数, 非 delta) ===\n");
    bool advanced = false;
    uint64_t span = 0;
    for (uint32_t i = 0; i < N; i++) {
        long long d = i ? (long long)(p[i] - p[i - 1]) : 0;
        printf("  read[%2u] = %20llu   delta=%lld\n",
               i, (unsigned long long)p[i], d);
        if (i && p[i] != p[i - 1]) advanced = true;
    }
    if (p[N - 1] >= p[0]) span = p[N - 1] - p[0];

    printf("=== 结论(走表): ");
    if (advanced) {
        printf("计数器在走表 (counter ADVANCES, 全程跨度 %llu tick) → GetSystemCycle 可用 ===\n",
               (unsigned long long)span);
    } else {
        printf("计数器冻结/恒定 (counter FROZEN, 所有读数相同%s) → 本卡不走表, cycle 必然全 0 ===\n",
               p[0] == 0 ? ", 且恒为 0" : "");
    }

    // 频率标定
    uint64_t calib_cycles = ((const uint64_t*)hCalib)[0];
    double freq_hz = (wall_sec > 0 && calib_cycles > 0) ? (double)calib_cycles / wall_sec : 0.0;
    printf("=== 频率标定: calib_cycles=%llu  wall=%.6f s  →  实测 tick 频率 = %.3f MHz (文档值 50 MHz) ===\n",
           (unsigned long long)calib_cycles, wall_sec, freq_hz / 1e6);
    if (advanced && freq_hz > 0) {
        printf("    (若实测频率与 50 MHz 有出入, analyze.py 会自动用本文件的实测值换算时间/带宽)\n");
    } else {
        printf("    (计数器冻结 → 无法标定; 本卡数据本就无效, 真频率需上能走表的卡)\n");
    }

    // 落 clock_calib.csv (analyze.py 优先读它的 freq_hz; 读不到才回落 50MHz)
    std::string csv = outDir + "/clock_calib.csv";
    FILE* f = std::fopen(csv.c_str(), "w");
    if (f) {
        std::fprintf(f, "calib_cycles,wall_sec,freq_hz,counter_alive\n");
        std::fprintf(f, "%llu,%.9f,%.3f,%d\n",
                     (unsigned long long)calib_cycles, wall_sec, freq_hz, advanced ? 1 : 0);
        std::fclose(f);
        printf("=== 标定写入 %s ===\n", csv.c_str());
    } else {
        printf("=== 注意: 无法写 %s (目录不存在?), 频率仅打印在上面 ===\n", csv.c_str());
    }

    FreeHost(hRaw); FreeHost(hCalib);
    FreeDevice(dRaw); FreeDevice(dCalib); FreeDevice(dSink);
    DestroyStream(stream);
    RunnerFinalize();
    return 0;
}
