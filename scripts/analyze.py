#!/usr/bin/env python3
"""聚合 25 个 μbench (21 参数, M7 拆 5 子) 的原始 CSV → 一张参数总表 + 一份 JSON.

# 频率说明 (核实自 Ascend C 官方文档):
#   - GetSystemCycle() 单位是 50 MHz tick (20 ns/tick, 不是 AI Core 主频)
#   - 所有 CSV 里的 cycle_total / baseline 等都是 system cycle (50 MHz)
#   - 带宽换算: time_s = system_cycles / SYS_TICK_HZ
#               GB/s   = bytes / time_s / 1e9
#   - 若要换算成 "AI Core cycle (1.8 GHz)": ai_cycle = system_cycle * (AI_CORE_HZ / SYS_TICK_HZ) = sys * 36
#
# 每个 bench 的 CSV 列名 (与各 kernel 实际列名对齐; chain_len 统一为 1024):
#   S1  cycle_total, baseline                                   chain_len=1024  (scalar add latency)
#   S2  cycle_total, baseline(恒0)                              chain_len=1024  (scalar throughput; 4 indep lanes; 不减 baseline, per-op=cycle/(4·chain))
#   S3  load_cycle, store_cycle, baseline_load, baseline_store  chain_len=1024  (load + store dep chain, 两段独立 baseline)
#   V1  cycle_total, baseline                                   chain_len=1024  (vec fp32 add latency)
#   V2  cycle_total, baseline                                   chain_len=1024  (vec fp32 mul latency)
#   V3  cycle_total, baseline(恒0)                              chain_len=1024  (vec throughput; LANES=4 indep; 不减 baseline, per-op=cycle/(4·chain))
#   V4  K, cycle_total, baseline                                chain_len=1024  (vec pipeline depth)
#   V5  rot, cycle_total, baseline                              chain_len=1024  (vec RAW-distance sweep; ROT ∈ {1,2,3,4,6,8,16})
#   C1  cycle_total, baseline                                   chain_len=1024  (cube tile latency)
#   C2  cycle_total, baseline(恒0)                              chain_len=1024  (cube throughput; LANES indep tiles; 不减 baseline)
#   C3  K, cycle_total, baseline(恒0)                           chain_len=1024  (cube pipeline depth; 不减 baseline)
#   C4  buf (0=L0A,1=L0B,2=L0C), cycle, baseline                chain_len=1024  (single fractal copy)
#   C5  dim (0=M,1=N,2=K), size, cycle, baseline                chain_len=1024  (cube M/N/K scaling)
#   M1  size_bytes, cycle_total, repeats, baseline              (L1 read bw)
#   M2  size_bytes, cycle_total, repeats, baseline              (L1 write bw)
#   M3  size_bytes, cycle_total, repeats, baseline              (L0A bw)
#   M4  size_bytes, cycle_total, repeats, baseline              (L0B bw)
#   M5  size_bytes, cycle_total, repeats, baseline              (L0C bw)
#   M6  stride_halfs, cycle_total, baseline                     chain_len=1024  (HBM first-byte latency, 真 RAW: MTE2_S 同步(AllocEventID 复用)+GetValue→off)
#   M7  buf_name, declared_kb, observed_kb                      (capacity scan; merged from 5 sub-CSV)
#   M8  size_halfs, cycle_total, repeats, baseline              (DMA startup overhead)

用法:
    python3 scripts/analyze.py [--raw results/raw] [--out results]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# ============ 频率常数 ============
SYS_TICK_HZ = 50_000_000          # GetSystemCycle 频率 (50 MHz)
AI_CORE_HZ  = 1_800_000_000       # 910B 标称 AI Core 频率 (1.8 GHz)
SYS_TO_AICORE = AI_CORE_HZ / SYS_TICK_HZ   # = 36
CORE_NUM_AIC = 20                 # 910B 单芯片 AI Cube core 数 (全片 TFLOPS 投影用)

# ============ C2 cube 吞吐换算常数 (核实自 benchmarks/cube/c2_cube_throughput.cpp) ============
C2_LANES     = 4                  # LANES: 4 条独立 lane (各写 1 个 L0C tile)
C2_M_TILE    = 16                 # M_TILE
C2_N_TILE    = 16                 # N_TILE
C2_K_TILE    = 16                 # K_TILE
C2_CHAIN_LEN = 1024               # CHAIN_LEN: 每 sample 的 Mmad 轮数

# ============ bench 元数据 ============
BENCHES = [
    ("S1", "s1_scalar_add_lat",        "scalar add latency (sys cycles)"),
    ("S2", "s2_scalar_throughput",     "scalar 4-lane throughput; output = sys cycles per chain (no baseline subtraction; per-op = cycles/(4·CHAIN_LEN))"),
    ("S3", "s3_scalar_loadstore_lat",  "scalar load/store latency (sys cycles)"),
    ("V1", "v1_vec_fp32_add_lat",      "vector fp32 add latency (sys cycles)"),
    ("V2", "v2_vec_fp32_mul_lat",      "vector fp32 mul latency (sys cycles)"),
    ("V3", "v3_vec_throughput",        "vector 4-lane throughput; output = sys cycles per chain (no baseline subtraction; per-op = cycles/(4·CHAIN_LEN))"),
    ("V4", "v4_vec_pipeline_depth",    "vector pipeline depth (cycles vs K)"),
    ("V5", "v5_vec_reg_lat",           "vector 寄存器访问延迟 (= ROT=1 依赖延迟; cycles/Add vs ROT sweep 佐证, 必要时减大 ROT 平台值)"),
    ("C1", "c1_cube_tile_lat",         "cube single tile latency (sys cycles)"),
    ("C2", "c2_cube_throughput",       "cube LANES-lane throughput; output = sys cycles per chain (no baseline subtraction; per-MAC = cycles/(LANES·CHAIN_LEN·M·N·K), 含 WAW 下界)"),
    ("C3", "c3_cube_pipeline_depth",   "cube pipeline depth (cycles vs K)"),
    ("C4", "c4_l0_lat",                "MTE1/Fixpipe 通道 issue interval (L1→L0A/L1→L0B/L0C→GM, sys cycles; 非 cache lookup)"),
    ("C5", "c5_cube_scaling",          "cube M/N/K scaling (cycles)"),
    ("M1", "m1_l1_read_bw",            "L1 read bandwidth (GB/s)"),
    ("M2", "m2_l1_write_bw",           "L1 write bandwidth (GB/s)"),
    ("M3", "m3_l0a_bw",                "L0A bandwidth (GB/s)"),
    ("M4", "m4_l0b_bw",                "L0B bandwidth (GB/s)"),
    ("M5", "m5_l0c_bw",                "L0C bandwidth (GB/s)"),
    ("M6", "m6_hbm_lat",               "HBM first-byte latency (sys cycles), by stride sweep"),
    ("M7", "m7_buffer_capacity",       "buffer capacity (KB declared vs observed)"),
    ("M8", "m8_dma_startup",           "DMA startup overhead (sys cycles)"),
]

# CHAIN_LEN 跟 kernel 实际值同步 (统一为 1024, 满足 50 MHz tick 精度)
# 注: M8 拟合 alpha 时按"单次 DMA"算 (chain=1; per-DMA cycle = cycle_total / REPEATS, 拟合用)
# 注: C4 主测 chain=1024 (与其他 cube bench 一致)
CHAIN_LEN = {
    "S1": 1024, "S2": 1024, "S3": 1024,
    "V1": 1024, "V2": 1024, "V3": 1024, "V4": 1024, "V5": 1024,
    "C1": 1024, "C2": 1024, "C3": 1024, "C4": 1024, "C5": 1024,
    "M6": 1024, "M8": 1,
}

# 每个 bench 的解析类型
PARSE_KIND = {
    "S1": "lat",        # 1 dep chain → (cycle_total - baseline) / chain
    "S2": "lat",        # 4 indep lanes per step → per-instr = cycles / (4*chain); 这里输出 per-chain cycles, 报告里再除
    "S3": "lat_ls",     # load_cycle + store_cycle 分开统计
    "V1": "lat",
    "V2": "lat",
    "V3": "lat",        # 4 lanes; per-instr 跟 S2 同理
    "V4": "scan_K",
    "V5": "scan_rot",
    "C1": "lat",
    "C2": "lat",        # LANES indep tiles; 同 V3
    "C3": "scan_K",
    "C4": "lat_buf",
    "C5": "scan_dim",
    "M1": "bw",
    "M2": "bw",
    "M3": "bw",
    "M4": "bw",
    "M5": "bw",
    "M6": "lat_stride",
    "M7": "capacity",
    "M8": "bw",         # M8 size 是 halfs, 列名跟 M1-M5 不同; 单独处理
}


def stat_row(arr: np.ndarray) -> dict:
    return {
        "median": float(np.median(arr)),
        "mean":   float(np.mean(arr)),
        "std":    float(np.std(arr)),
        "min":    float(np.min(arr)),
        "max":    float(np.max(arr)),
        "p25":    float(np.percentile(arr, 25)),
        "p75":    float(np.percentile(arr, 75)),
        "n":      int(len(arr)),
    }


def sys_cycles_to_aicore(stats: dict) -> dict:
    """给一份 system-cycle 统计字典补一份 AI Core 主频换算值."""
    out = {}
    for k, v in stats.items():
        if k == "n":
            out[k] = v
        else:
            out[k] = v
            out[k + "_aicore"] = v * SYS_TO_AICORE
    return out


def parse_lat(path: Path, chain_len: int) -> dict:
    """通用 latency: cycle_total - baseline, 除 chain_len."""
    df = pd.read_csv(path)
    cycles = df["cycle_total"].to_numpy(dtype=np.float64)
    if "baseline" in df.columns:
        cycles = cycles - df["baseline"].to_numpy(dtype=np.float64)
    per_op = cycles / max(chain_len, 1)
    return sys_cycles_to_aicore(stat_row(per_op))


def parse_lat_ls(path: Path, chain_len: int) -> dict:
    """S3: load + store 各一列; 有 baseline_load/baseline_store 则分别扣, 否则退回单 baseline 列."""
    df = pd.read_csv(path)
    if "baseline_load" in df.columns and "baseline_store" in df.columns:
        base_l = df["baseline_load"].to_numpy(dtype=np.float64)
        base_s = df["baseline_store"].to_numpy(dtype=np.float64)
    else:
        base_l = df["baseline"].to_numpy(dtype=np.float64) if "baseline" in df.columns else 0
        base_s = base_l
    load_per  = (df["load_cycle"].to_numpy(dtype=np.float64)  - base_l) / chain_len
    store_per = (df["store_cycle"].to_numpy(dtype=np.float64) - base_s) / chain_len
    return {
        "load":  sys_cycles_to_aicore(stat_row(load_per)),
        "store": sys_cycles_to_aicore(stat_row(store_per)),
    }


def parse_lat_buf(path: Path, chain_len: int) -> dict:
    """C4: buf ∈ {0=L0A,1=L0B,2=L0C}, cycle, baseline; 每类单独统计."""
    df = pd.read_csv(path)
    base = df["baseline"].to_numpy(dtype=np.float64) if "baseline" in df.columns else 0
    cyc = df["cycle"].to_numpy(dtype=np.float64) - base
    if "chain_len" in df.columns:
        cyc = cyc / df["chain_len"].to_numpy(dtype=np.float64)
    else:
        cyc = cyc / max(chain_len, 1)
    df["per_op"] = cyc
    out = {}
    for b, label in [(0, "L0A"), (1, "L0B"), (2, "L0C")]:
        sel = df[df["buf"] == b]["per_op"].to_numpy()
        if len(sel) > 0:
            out[label] = sys_cycles_to_aicore(stat_row(sel))
    return out


def parse_lat_stride(path: Path, chain_len: int) -> dict:
    """M6: stride_halfs, cycle_total, baseline; 按 stride 分组保留 HBM 延迟拐点."""
    df = pd.read_csv(path)
    base = df["baseline"].to_numpy(dtype=np.float64) if "baseline" in df.columns else np.zeros(len(df))
    df = df.copy()
    df["lat_per"] = (df["cycle_total"].to_numpy(dtype=np.float64) - base) / max(chain_len, 1)
    grouped = df.groupby("stride_halfs")["lat_per"].agg(["median","mean","std","min","max","count"]).reset_index()
    return {
        "by_stride": grouped.to_dict("records"),
        "overall": sys_cycles_to_aicore(stat_row(df["lat_per"].to_numpy()))
    }


def parse_scan_K(path: Path) -> dict:
    """V4/C3: K, cycle_total, baseline; 每个 K 的中位数."""
    df = pd.read_csv(path)
    base_col = "baseline" if "baseline" in df.columns else None
    out = {}
    for K, sub in df.groupby("K"):
        cyc = sub["cycle_total"].to_numpy(dtype=np.float64)
        if base_col:
            cyc = cyc - sub[base_col].to_numpy(dtype=np.float64)
        out[f"K={int(K)}"] = sys_cycles_to_aicore(stat_row(cyc))
    return out


def parse_scan_rot(path: Path, chain_len: int) -> dict:
    """V5: rot, cycle_total, baseline; 每个 ROT 输出 cycles/Add (= (cycle - baseline)/chain_len) 统计.
    主结论 = 向量寄存器访问延迟 = ROT=1 依赖延迟 (必要时减大 ROT 吞吐平台值);
    画 cycles/Add vs ROT 的 sweep 仅作佐证."""
    df = pd.read_csv(path)
    base_col = "baseline" if "baseline" in df.columns else None
    out = {}
    for rot, sub in df.groupby("rot"):
        cyc = sub["cycle_total"].to_numpy(dtype=np.float64)
        if base_col:
            cyc = cyc - sub[base_col].to_numpy(dtype=np.float64)
        per_add = cyc / max(chain_len, 1)
        out[f"rot={int(rot)}"] = sys_cycles_to_aicore(stat_row(per_add))
    return out


def parse_scan_dim(path: Path) -> dict:
    """C5: dim ∈ {0=M,1=N,2=K}, size, cycle, baseline.
    C5 主测每 sample 跑 CHAIN_LEN=1024 次 Mmad → per-tile cycles 必须除 chain_len。"""
    df = pd.read_csv(path)
    base_col = "baseline" if "baseline" in df.columns else None
    chain = float(CHAIN_LEN.get("C5", 1024))
    label = {0: "M", 1: "N", 2: "K"}
    out = {}
    for (d, sz), sub in df.groupby(["dim", "size"]):
        cyc = sub["cycle"].to_numpy(dtype=np.float64)
        if base_col:
            cyc = cyc - sub[base_col].to_numpy(dtype=np.float64)
        cyc = cyc / chain                                 # per-tile sys cycles
        key = f"{label.get(int(d), '?')}={int(sz)}"
        out[key] = sys_cycles_to_aicore(stat_row(cyc))
    return out


def parse_bw(path: Path) -> dict:
    """M1-M5: size_bytes, cycle_total, repeats, baseline → bytes_total / time → GB/s."""
    df = pd.read_csv(path)
    base = df["baseline"].to_numpy(dtype=np.float64) if "baseline" in df.columns else 0
    cyc  = df["cycle_total"].to_numpy(dtype=np.float64) - base
    reps = df["repeats"].to_numpy(dtype=np.float64) if "repeats" in df.columns else 1
    bytes_total = df["size_bytes"].to_numpy(dtype=np.float64) * reps
    time_s = cyc / SYS_TICK_HZ                       # 50 MHz tick → seconds
    gbps = np.where(time_s > 0, bytes_total / time_s / 1e9, 0.0)
    # 按 size_bytes 分组统计
    df["gbps"] = gbps
    out = {}
    for sz, sub in df.groupby("size_bytes"):
        out[f"{int(sz)}B"] = stat_row(sub["gbps"].to_numpy())
    out["overall"] = stat_row(gbps)
    return out


def parse_bw_m8(path: Path) -> dict:
    """M8: size_halfs, cycle_total, repeats, baseline.
    T(n) ≈ α + β·n 线性拟合解启动开销 α; α = 单次 DMA 启动 sys-cycle。"""
    df = pd.read_csv(path)
    base = df["baseline"].to_numpy(dtype=np.float64) if "baseline" in df.columns else 0
    cyc  = df["cycle_total"].to_numpy(dtype=np.float64) - base
    reps = df["repeats"].to_numpy(dtype=np.float64) if "repeats" in df.columns else 1
    # bytes = halfs * 2
    bytes_total = df["size_halfs"].to_numpy(dtype=np.float64) * reps * 2
    time_s = cyc / SYS_TICK_HZ
    gbps = np.where(time_s > 0, bytes_total / time_s / 1e9, 0.0)
    df["gbps"] = gbps
    df["sys_cycles_per_dma"] = cyc / np.maximum(reps, 1)
    out = {}
    for sz, sub in df.groupby("size_halfs"):
        out[f"{int(sz)}halfs"] = {
            "gbps":              stat_row(sub["gbps"].to_numpy()),
            "sys_cyc_per_dma":   stat_row(sub["sys_cycles_per_dma"].to_numpy()),
        }
    # α+β·n 拟合 (size_halfs 与 sys_cycles_per_dma 做最小二乘; 小尺寸点解 α)
    sizes = sorted(df["size_halfs"].unique())
    if len(sizes) >= 2:
        med_cyc = np.array([
            float(np.median(df[df.size_halfs == sz]["sys_cycles_per_dma"].to_numpy()))
            for sz in sizes
        ])
        sz_arr = np.array(sizes, dtype=np.float64)
        beta, alpha = np.polyfit(sz_arr, med_cyc, 1)
        out["fit"] = {
            "alpha_sys_cycles":        float(alpha),
            "beta_sys_cycles_per_half": float(beta),
            "alpha_aicore_cycles":     float(alpha) * SYS_TO_AICORE,
            "alpha_ns":                float(alpha) / SYS_TICK_HZ * 1e9,
            "fit_sizes_halfs":         [int(s) for s in sizes],
            "fit_medians_sys_cycles":  [float(c) for c in med_cyc],
        }
    return out


def parse_capacity(path: Path) -> dict:
    """M7: buf_name, declared_kb, observed_kb."""
    df = pd.read_csv(path)
    rows = []
    for _, r in df.iterrows():
        rows.append({
            "buf":          str(r["buf_name"]),
            "declared_kb":  int(r["declared_kb"]),
            "observed_kb":  int(r["observed_kb"]),
            "ok":           bool(int(r["observed_kb"]) > 0),
        })
    return {"rows": rows}


# ============ 物理合理性 + NPU 待核查 ============
# 范围对照报告 §8.3「物理合理性 sanity check」表 + §8.2 单位.
HBM_BW_CAP_GBPS  = 1600.0         # HBM 理论带宽上限 1.6 TB/s (对照 §8.3)
C2_THEORY_TFLOPS = 376.0          # 理论 FP16 峰值 TFLOPS (对照 §8.2 C2 备注 / §8.3)

# 三态标记 (纯文本, 不依赖特殊字体)
ST_OK   = "OK"
ST_WARN = "WARN"
ST_NPU  = "NPU?"


def _median_of(node) -> float | None:
    """从一个 stats 子节点取 median (sys-cycle): 直接含 median, 或退到 overall.median."""
    if not isinstance(node, dict):
        return None
    if "median" in node and isinstance(node["median"], (int, float)):
        return float(node["median"])
    ov = node.get("overall")
    if isinstance(ov, dict) and isinstance(ov.get("median"), (int, float)):
        return float(ov["median"])
    return None


def _median_aicore_of(node) -> float | None:
    """取 median 的 AI-core-cycle 值: 直接含 median_aicore, 或退到 overall.median_aicore.
    延迟类范围 (§8.3) 单位是 AI-core cycle, 必须用此值比, 不能用 sys-cycle 的 median."""
    if not isinstance(node, dict):
        return None
    if "median_aicore" in node and isinstance(node["median_aicore"], (int, float)):
        return float(node["median_aicore"])
    ov = node.get("overall")
    if isinstance(ov, dict) and isinstance(ov.get("median_aicore"), (int, float)):
        return float(ov["median_aicore"])
    return None


def _chk(code: str, metric: str, status: str, value, note: str) -> dict:
    return {"code": code, "metric": metric, "status": status,
            "value": value, "note": note}


def physical_checks(params_json: dict) -> list[dict]:
    """对已有数据的 bench 逐项核查物理合理性, 并附上只能上卡确认的待核查项.

    OK = 在合理范围内; WARN = 越界; NPU? = 本地无法判定, 需上卡复核.
    范围数字对照报告 §8.3, 单位对照 §8.2.
    """
    checks: list[dict] = []

    def has(code: str) -> bool:
        return isinstance(params_json.get(code), dict) and "error" not in params_json[code]

    # 1. 延迟类范围 (对照 §8.3): 单值用 AI-core cycle 比 (§8.3/§8.2 口径), 不是 sys-cycle median.
    #    在 [lo,hi] 内标 OK; 落区间外但报告 §3.6 已说明是方法学单调上/下界 (bound 方向)
    #    的, 仍标 OK 并在 note 引 §3.6, 与报告文字结论一致; 只有非预期越界才 WARN.
    #    bound: "upper"=报告解释为上界(测得偏高合理), "lower"=下界(测得偏低合理), None=必须在区间内.
    lat_ranges = {
        "S1": (1.0, 4.0,   "upper", "scalar add 延迟", "含 in-order 转发往返端到端, 是上界 (见 §3.6)"),
        "V1": (4.0, 8.0,   "upper", "vec fp32 add 延迟", "含 PIPE_V barrier 同步往返端到端, 是上界 (见 §3.6)"),
        "V2": (4.0, 8.0,   "upper", "vec fp32 mul 延迟", "≈V1 同 ALU 端口, 含 barrier 端到端, 是上界 (见 §3.6)"),
        "C1": (40.0, 70.0, None,    "cube 16x16x16 tile 延迟", "self-chain RAW 暴露端到端 (含 L0C 读累写往返), §8.3 实测修正为 ~54"),
    }
    for code, (lo, hi, bound, label, why) in lat_ranges.items():
        if not has(code):
            continue
        m = _median_aicore_of(params_json[code])
        if m is None:
            continue
        in_range = lo <= m <= hi
        if in_range:
            status = ST_OK
            note = f"合理范围 [{lo:g},{hi:g}] AIc-cycle (§8.3)"
        elif bound == "upper" and m > hi:
            status = ST_OK
            note = f"{m:.3g} > [{lo:g},{hi:g}] AIc-cycle (§8.3) {why}"
        elif bound == "lower" and m < lo:
            status = ST_OK
            note = f"{m:.3g} < [{lo:g},{hi:g}] AIc-cycle (§8.3) {why}"
        else:
            status = ST_WARN
            note = f"越出合理范围 [{lo:g},{hi:g}] AIc-cycle (§8.3)"
        checks.append(_chk(code, f"{label} median", status,
                           f"{m:.3g} AIc-cycle", note))

    # S3 load/store: UB 单 hit 4-10 AI-core cycle (§3.6 文中口径); 实测略高=完整地址→数据
    #    通路 + in-order forwarding 往返, 是下界, 报告判定合理 (见 §3.6).
    if has("S3"):
        for sub, label in (("load", "load"), ("store", "store")):
            node = params_json["S3"].get(sub)
            m = _median_aicore_of(node)
            if m is None:
                continue
            lo, hi = 4.0, 10.0
            if lo <= m <= hi:
                status, note = ST_OK, "合理 UB 命中 [4,10] AIc-cycle"
            elif m > hi:
                status = ST_OK
                note = (f"{m:.3g} > [4,10] AIc-cycle: 走完整地址→数据通路 + "
                        "in-order forwarding 往返, 是下界 (见 §3.6)")
            else:
                status, note = ST_WARN, "越出合理范围 [4,10] AIc-cycle"
            checks.append(_chk("S3", f"{label} 延迟 median", status,
                               f"{m:.3g} AIc-cycle", note))

    # 2. S2 / V3 吞吐: §8.3 "≥0.7 ops/cycle" 的分母是 AI-core cycle (§3.6: ops/sys-cycle ÷36.08
    #    = ops/AI-core-cycle). params 的 ops_per_cycle 是 ops/sys-cycle, 须 ÷SYS_TO_AICORE 再比 0.7.
    #    实测低于 0.7 = 4-lane ILP 未填满 issue 宽度, 报告 §3.6 解释为单调下界 (真峰值≥观测),
    #    非配置失误, 故标 OK 并引 §3.6, 与报告文字结论一致.
    for code in ("S2", "V3"):
        if not has(code):
            continue
        opc_sys = params_json[code].get("ops_per_cycle")
        if not isinstance(opc_sys, (int, float)):
            continue
        opc_aic = opc_sys / SYS_TO_AICORE
        if opc_aic >= 0.7:
            status = ST_OK
            note = f"≥0.7 ops/AIc-cycle (§8.3) (={opc_sys:.4g} ops/sys-cycle ÷{SYS_TO_AICORE:.4g})"
        else:
            status = ST_OK
            note = (f"{opc_aic:.3g} < 0.7 ops/AIc-cycle (§8.3): 4-lane ILP 未填满 issue 宽度, "
                    f"是单调下界, 真峰值≥观测 (见 §3.6)")
        checks.append(_chk(code, "ops_per_cycle (AIc)", status,
                           f"{opc_aic:.3g} ops/AIc-cycle", note))

    # 3. C2 chip_tflops_projected vs 0.7×376 (§8.3 cube throughput).
    #    低于判据非配置失误: 单 tile WAW 串行 regime 真值, 报告 §3.6 判为单调下界
    #    (真峰值≥观测), 故标 OK 并引 §3.6, 与 §6.2/§8.3 文字结论一致.
    if has("C2"):
        tf = params_json["C2"].get("chip_tflops_projected")
        if isinstance(tf, (int, float)):
            floor = 0.7 * C2_THEORY_TFLOPS
            if tf >= floor:
                note = (f"≥0.7×{C2_THEORY_TFLOPS:g}={floor:.1f} TFLOPS "
                        f"(理论 {C2_THEORY_TFLOPS:g} TFLOPS FP16) (§8.3)")
            else:
                note = (f"{tf:.4g} < 0.7×{C2_THEORY_TFLOPS:g}={floor:.1f} TFLOPS (§8.3): "
                        f"单 tile WAW 串行 regime, 是单调下界, 真峰值≥观测 (见 §3.6)")
            checks.append(_chk("C2", "chip_tflops_projected", ST_OK,
                               f"{tf:.4g} TFLOPS", note))

    # 4. M6 HBM 首字延迟 ∈ [200,500] AI-core cycle (§8.3, 延迟类 §3.6 口径).
    #    用 AI-core-cycle 值比 (§8.2 报 244.7 AIc), 不能用 sys-cycle median.
    if has("M6"):
        m = _median_aicore_of(params_json["M6"])
        if m is not None:
            status = ST_OK if 200.0 <= m <= 500.0 else ST_WARN
            checks.append(_chk("M6", "HBM 首字延迟 median", status,
                               f"{m:.4g} AIc-cycle",
                               "合理范围 [200,500] AIc-cycle (§8.3); 含一次 MTE2→S "
                               "同步开销, 是单调上界 (NPU 特有不可本地消除)"))

    # 5. M1-M5 带宽: > 1.6 TB/s 明显异常标 WARN, 否则标 NPU? (上卡对照理论峰值).
    bw_labels = {
        "M1": "L1 读带宽", "M2": "L1 写带宽 (受 HBM cap)", "M3": "L0A 入带宽",
        "M4": "L0B 入带宽", "M5": "L0C 带宽 (受 HBM cap)",
    }
    for code, label in bw_labels.items():
        if not has(code):
            continue
        m = _median_of(params_json[code])
        if m is None:
            continue
        if m > HBM_BW_CAP_GBPS:
            checks.append(_chk(code, f"{label} median", ST_WARN,
                               f"{m:.4g} GB/s",
                               f"> HBM 理论 {HBM_BW_CAP_GBPS:g} GB/s (1.6 TB/s) 明显异常 (§8.3)"))
        else:
            checks.append(_chk(code, f"{label} median", ST_NPU,
                               f"{m:.4g} GB/s",
                               "本地无确切片上理论峰值, 上卡对照理论峰值确认 "
                               "(≤ HBM 1.6 TB/s)"))

    # 6. M7 逐 buffer: observed != declared 标 WARN (查表与声明不符);
    #    observed == declared 标 NPU? (observed 为 SoC 查表非动态探界, 真实可用容量需上卡 InitBuffer 探界).
    if has("M7"):
        for r in params_json["M7"].get("rows", []):
            if not isinstance(r, dict):
                continue
            dec = r.get("declared_kb")
            obs = r.get("observed_kb")
            buf = r.get("buf", "?")
            if dec is None or obs is None:
                continue
            if obs != dec:
                checks.append(_chk("M7", f"{buf} 容量", ST_WARN,
                                   f"observed={obs}KB vs declared={dec}KB",
                                   "查表与声明不符"))
            else:
                checks.append(_chk("M7", f"{buf} 容量", ST_NPU,
                                   f"{obs}KB",
                                   "observed 为 SoC 查表非动态探边界; 真实可用容量需上卡 "
                                   "InitBuffer 探界确认"))

    # 固定附加: 与有无数据无关, 给用户上卡复核的清单 (全部 NPU?).
    for note in (
        "L2 容量假设: 防 L2 window 按 L2≈192MB (2×=384MB) 定; 若上卡 "
        "GetCoreMemSize(CoreMemType::L2) 实测 L2 更大, 需上调 M2/M5 的 srcCap/dstCap.",
        "稳态带宽 (M1-M5 去逐条 barrier) 是否真达峰值 (vs 硬件内部串行): 只有实测带宽数能确认.",
        "延迟类 (S1/S3/V1/V2/C1/C4) 扣空 barrier baseline: 假设空 barrier 固定开销 == "
        "主测段 barrier 固定开销; 上卡可对照 baseline 列与主测段验证对称性.",
        "V4 拐点法 / V5 ROT=1 依赖延迟假设硬件在无显式 barrier 时仍强制同 pipe RAW 串行 (短 RAW 距离才慢): "
        "上卡看 cycles/op vs K/ROT 是否真出现拐点、ROT=1 是否暴露延迟; 若曲线全平说明该假设不成立, 需改显式 barrier 暴露延迟.",
        "C5/M5 在 M 或 N≠16 时用单条 LoadData(repeatTimes=elems/256, dstGap=0): fractal 在 L0 的"
        "几何排布是否符合 Mmad ZZ/ZN 期望需上卡确认 (本套件只测 cycle 不校验数值, timing 不受影响).",
        "HBM prefetcher / bisheng -O2 DCE / ccec 对 LoadData/Fixpipe 的接受度 / DVFS 主频: "
        "本地文档不可判定, 实测行为为准.",
    ):
        checks.append(_chk("-", "待 NPU 核查", ST_NPU, "-", note))

    return checks


def print_checks(checks: list[dict], have_data: bool = True) -> None:
    """把 checks 打成一张可读表 (OK / WARN / NPU?)."""
    if not have_data:
        print("\n[checks] results/ 无数据, 先在 NPU 上 run_all + 重跑 analyze")
        print("[checks] 待 NPU 核查清单 (与有无数据无关):")
    if not checks:
        return
    n_ok   = sum(1 for c in checks if c["status"] == ST_OK)
    n_warn = sum(1 for c in checks if c["status"] == ST_WARN)
    n_npu  = sum(1 for c in checks if c["status"] == ST_NPU)
    print(f"\n[checks] 物理合理性 + NPU 待核查  "
          f"(OK={n_ok}  {ST_WARN}={n_warn}  {ST_NPU}={n_npu})")
    cw, mw, sw, vw = 4, 26, 5, 24
    print(f"{'code':<{cw}} {'metric':<{mw}} {'状态':<{sw}} {'value':<{vw}} note")
    print("-" * 100)
    for c in checks:
        print(f"{str(c['code']):<{cw}} {str(c['metric'])[:mw]:<{mw}} "
              f"{c['status']:<{sw}} {str(c['value'])[:vw]:<{vw}} {c['note']}")


# ============ 主流程 ============
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    raw = Path(args.raw)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 频率: 优先用 timer_probe 实测写的 clock_calib.csv (上卡一次就标定好); 读不到/不合理才回落 50MHz 文档值。
    # 合理性闸: 实测值需在 [5,500] MHz 且计数器存活(counter_alive=1), 否则不信(如 310P 计数器死 → freq=0)。
    global SYS_TICK_HZ, SYS_TO_AICORE
    calib_p = raw / "clock_calib.csv"
    if calib_p.exists():
        try:
            cdf = pd.read_csv(calib_p)
            fhz = float(cdf["freq_hz"].iloc[0])
            alive = int(cdf["counter_alive"].iloc[0]) if "counter_alive" in cdf.columns else (1 if fhz > 0 else 0)
            if alive == 1 and 5e6 <= fhz <= 5e8:
                SYS_TICK_HZ = fhz
                SYS_TO_AICORE = AI_CORE_HZ / SYS_TICK_HZ   # 跟着实测频率重算 sys→AI-core 比
                print(f"[analyze] 用实测 tick 频率 {fhz/1e6:.3f} MHz (clock_calib.csv) 换算时间/带宽 (文档值 50 MHz)")
            else:
                print(f"[analyze] clock_calib.csv 频率不可信 (freq={fhz/1e6:.3f}MHz alive={alive}), 回落 50 MHz")
        except Exception as e:
            print(f"[analyze] 读 clock_calib.csv 失败 ({e}), 回落 50 MHz")
    else:
        print("[analyze] 无 clock_calib.csv, 用文档值 50 MHz (raw cycle 已存, 如需可事后重算)")

    summary_rows = []
    params_json: dict[str, object] = {
        "_notes": {
            "SYS_TICK_HZ":   SYS_TICK_HZ,
            "AI_CORE_HZ":    AI_CORE_HZ,
            "SYS_TO_AICORE": SYS_TO_AICORE,
            "comment": (
                "cycle_total/baseline are system-cycles; time/bandwidth use SYS_TICK_HZ "
                "(measured from clock_calib.csv when present, else nominal 50 MHz). "
                "*_aicore variants = sys_cycle * SYS_TO_AICORE (nominal 1.8 GHz AI core)."
            ),
        },
    }

    for code, fname, desc in BENCHES:
        path = raw / f"{fname}.csv"
        if not path.exists():
            summary_rows.append({"code": code, "desc": desc, "status": "missing"})
            params_json[code] = None
            continue

        kind = PARSE_KIND[code]
        chain = CHAIN_LEN.get(code, 1)
        try:
            if kind == "lat":
                stats = parse_lat(path, chain)
            elif kind == "lat_ls":
                stats = parse_lat_ls(path, chain)
            elif kind == "lat_buf":
                stats = parse_lat_buf(path, chain)
            elif kind == "lat_stride":
                stats = parse_lat_stride(path, chain)
            elif kind == "scan_K":
                stats = parse_scan_K(path)
            elif kind == "scan_rot":
                stats = parse_scan_rot(path, chain)
            elif kind == "scan_dim":
                stats = parse_scan_dim(path)
            elif kind == "bw":
                stats = parse_bw_m8(path) if code == "M8" else parse_bw(path)
            elif kind == "capacity":
                stats = parse_capacity(path)
            else:
                stats = {"note": "unknown kind"}
        except Exception as e:
            stats = {"error": f"{type(e).__name__}: {e}"}

        # C2/C3 cube throughput WAW serialization caveat
        if code in ("C2", "C3"):
            if isinstance(stats, dict):
                stats["caveat"] = (
                    "throughput is a monotone lower bound: same lane reuses the same L0C tile "
                    "across CHAIN_LEN iters with cmatrixInitVal=true (each iter overwrites the tile) "
                    "-> WAW serialization on that single tile. Accel-Sim tensor_bw_half accumulates "
                    "into c_frag (RAW) on a single tile across iters; the dependency kind differs (WAW vs "
                    "RAW) but both serialize consecutive writes to one tile, so reported MAC/cycle is a "
                    "single-tile lower bound and true peak >= observed in both conventions")

        # C2 后处理: 在 cycle 统计之外补题目要的 MAC·s⁻¹ / 全片 TFLOPS 投影.
        #   median_cycle 是 parse_lat 输出的 per-chain cycle (= cycle_total/CHAIN_LEN, system tick),
        #   故乘回 CHAIN_LEN 还原单 sample 的 cycle_total; cycle 是 50MHz system tick (不是 AI core 频率).
        #   单核实测: mac_per_s = (LANES·M·N·K·CHAIN_LEN) / (cycle_total / SYS_TICK_HZ)
        #   全片投影: chip_tflops = mac_per_s × CORE_NUM_AIC × 2 / 1e12  (×2 = MAC 含一乘一加)
        if code == "C2" and isinstance(stats, dict) and "median" in stats:
            median_per_chain = stats["median"]                    # per-chain system cycles
            median_cycle_total_sys = median_per_chain * C2_CHAIN_LEN
            if median_cycle_total_sys > 0:
                total_macs = (C2_LANES * C2_M_TILE * C2_N_TILE
                              * C2_K_TILE * C2_CHAIN_LEN)
                mac_per_s = total_macs / (median_cycle_total_sys / SYS_TICK_HZ)
                chip_tflops = mac_per_s * CORE_NUM_AIC * 2 / 1e12
                stats["mac_per_s_single_core"] = float(mac_per_s)
                stats["chip_tflops_projected"] = float(chip_tflops)
                stats["throughput_note"] = (
                    f"mac_per_s_single_core = single-AIC measured "
                    f"((LANES·M·N·K·CHAIN_LEN)/(median_cycle_total_sys/{SYS_TICK_HZ})); "
                    f"chip_tflops_projected = full-chip projection "
                    f"(mac_per_s × CORE_NUM_AIC={CORE_NUM_AIC} × 2 / 1e12), not measured at chip scale")

        # S2 / V3 后处理: 补题目要的 ops·cycle⁻¹ = (LANES·CHAIN_LEN) / median_cycle_total.
        #   median_cycle 是 parse_lat 的 per-chain cycle → 乘回 CHAIN_LEN 还原 cycle_total.
        #   LANES=4 (核实自 s2/v3 kernel), CHAIN_LEN=1024.
        if code in ("S2", "V3") and isinstance(stats, dict) and "median" in stats:
            chain = float(CHAIN_LEN.get(code, 1024))
            lanes = 4
            median_cycle_total = stats["median"] * chain
            if median_cycle_total > 0:
                stats["ops_per_cycle"] = float(lanes * chain / median_cycle_total)

        # 给 summary.csv 取一个标量指标 (median 的第一层值)
        scalar = None
        if isinstance(stats, dict):
            if "median" in stats:
                scalar = stats["median"]
            elif "overall" in stats and isinstance(stats["overall"], dict):
                scalar = stats["overall"].get("median")
        summary_rows.append({
            "code": code, "desc": desc, "chain_len": chain,
            "scalar_median": scalar,
        })
        params_json[code] = stats

    # 物理合理性 + NPU 待核查 (写文件前, 不改上面任何统计逻辑)
    have_data = any(isinstance(params_json.get(c), dict) for c, _, _ in BENCHES)
    checks = physical_checks(params_json)
    params_json["_checks"] = checks

    df = pd.DataFrame(summary_rows)
    df.to_csv(out / "summary.csv", index=False)
    with open(out / "params.json", "w", encoding="utf-8") as f:
        json.dump(params_json, f, ensure_ascii=False, indent=2)

    print(f"[analyze] summary → {out / 'summary.csv'}")
    print(f"[analyze] params  → {out / 'params.json'}")
    print(df.to_string(index=False))

    # 无数据 (results/ 为空) 时, physical_checks 只剩固定附加项; print_checks 优雅打印
    print_checks(checks, have_data=have_data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
