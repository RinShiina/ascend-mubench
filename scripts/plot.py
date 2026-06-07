#!/usr/bin/env python3
"""产出报告所需的图表 (seaborn 风格).

每张图独立函数, 复用统一 style/save 流程. 输出到 results/figures/,
文件名与报告里引用的 markdown 链接对齐.

频率/单位说明 (与 analyze.py 同源):
    GetSystemCycle 频率 = 50 MHz (SYS_TICK_HZ)
    带宽 GB/s = bytes / (sys_cycles / 50e6) / 1e9

用法:
    python3 scripts/plot.py [--raw results/raw] [--out results/figures]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)

SYS_TICK_HZ = 50_000_000


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {path}")


def plot_lat_dist(raw: Path, out: Path, code: str, csv_name: str, title: str) -> None:
    """通用 latency 分布 (cycle_total - baseline). 适用 S1/V1/V2/C1/M6."""
    p = raw / csv_name
    if not p.exists():
        return
    df = pd.read_csv(p)
    if "cycle_total" not in df.columns:
        return
    cyc = df["cycle_total"].to_numpy(dtype=float)
    if "baseline" in df.columns:
        cyc = cyc - df["baseline"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(5, 3))
    sns.histplot(cyc, bins=40, ax=ax, color="steelblue")
    ax.set_xlabel("system cycles (raw, before / chain_len)")
    ax.set_ylabel("count")
    ax.set_title(f"{code}: {title}")
    _save(fig, out / f"{code.lower()}_distribution.png")


def plot_v4_pipeline(raw: Path, out: Path) -> None:
    """V4: 扫 K 条独立 Add 找 vector pipeline depth.
    内层结构: for i in CHAIN_LEN { for lane in K { Add(...) } } → 每 sample 共 CHAIN_LEN*K 个 Add.
    Baseline 同骨架空循环, cycle_net = cycle_total - baseline ≈ 纯 Add 吞吐成本.
    画 cycles_per_op = cycle_net / (CHAIN_LEN * K) vs K:
      - K ≤ depth D: 流水重叠, cycles_per_op ≈ L/K 线性下降
      - K > D: throughput-bound 平台 ≈ T_issue
      - 拐点 K* = pipeline depth 下界 (Wong 2010 / Jia 2018 / Accel-Sim lat_float 标准)."""
    p = raw / "v4_vec_pipeline_depth.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    CHAIN_LEN = 1024
    df = df.copy()
    base = df["baseline"] if "baseline" in df.columns else 0
    df["cycles_per_op"] = (df["cycle_total"] - base) / (CHAIN_LEN * df["K"])
    fig, ax = plt.subplots(figsize=(5, 3.2))
    sns.lineplot(data=df, x="K", y="cycles_per_op", marker="o", ax=ax,
                 errorbar=("ci", 95))
    ax.set_xscale("log", base=2)
    ax.set_xlabel("independent instructions K")
    ax.set_ylabel("system cycles per Add")
    ax.set_title("V4: cycles/Add vs K (knee = vector pipeline depth)")
    _save(fig, out / "v4_pipeline_depth.png")


def plot_c3_pipeline(raw: Path, out: Path) -> None:
    """C3: 扫 K 条独立 Mmad 找 cube pipeline depth.
    内层结构: for i in CHAIN_LEN { for lane in K { Mmad(c[lane], a, b) } } → CHAIN_LEN*K 个 Mmad.
    注: 同一 lane 跨 i 仍构成 WAW 串行 (见 kernel 头部注释), 绝对 cycle 偏高但拐点位置可信.
    Baseline 同骨架空循环.
    画 cycles_per_op = cycle_net / (CHAIN_LEN * K) vs K, 拐点 K* = cube pipeline depth 下界."""
    p = raw / "c3_cube_pipeline_depth.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    CHAIN_LEN = 1024
    df = df.copy()
    base = df["baseline"] if "baseline" in df.columns else 0
    df["cycles_per_op"] = (df["cycle_total"] - base) / (CHAIN_LEN * df["K"])
    fig, ax = plt.subplots(figsize=(5, 3.2))
    sns.lineplot(data=df, x="K", y="cycles_per_op", marker="o", ax=ax,
                 color="darkorange", errorbar=("ci", 95))
    ax.set_xscale("log", base=2)
    ax.set_xlabel("independent Mmad K")
    ax.set_ylabel("system cycles per Mmad")
    ax.set_title("C3: cycles/Mmad vs K (knee = cube pipeline depth)")
    _save(fig, out / "c3_pipeline_depth.png")


def plot_c5_scaling(raw: Path, out: Path) -> None:
    p = raw / "c5_cube_scaling.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    df = df.copy()
    CHAIN_LEN = 1024
    base = df["baseline"] if "baseline" in df.columns else 0
    df["cycle_net"] = (df["cycle"] - base) / CHAIN_LEN   # per-tile, 与 analyze.py parse_scan_dim 同口径
    df["dim_label"] = df["dim"].map({0: "M", 1: "N", 2: "K"})
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.lineplot(data=df, x="size", y="cycle_net", hue="dim_label",
                 marker="o", ax=ax)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("dimension size")
    ax.set_ylabel("system cycles per Mmad")
    ax.set_title("C5: Cube latency vs M/N/K scaling")
    _save(fig, out / "c5_scaling.png")


def plot_c4_l0(raw: Path, out: Path) -> None:
    """C4: buf, cycle, baseline → 三类 L0 拷贝延迟箱型图."""
    p = raw / "c4_l0_lat.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    df = df.copy()
    if "baseline" in df.columns:
        df["lat"] = df["cycle"] - df["baseline"]
    else:
        df["lat"] = df["cycle"]
    df["buf_label"] = df["buf"].map({0: "L0A", 1: "L0B", 2: "L0C"})
    fig, ax = plt.subplots(figsize=(5, 3))
    sns.boxplot(data=df, x="buf_label", y="lat", ax=ax)
    ax.set_xlabel("L0 buffer")
    ax.set_ylabel("system cycles per fractal copy")
    ax.set_title("C4: MTE1/Fixpipe channel issue interval (non cache lookup)")
    _save(fig, out / "c4_l0_lat.png")


def plot_bw_curve(raw: Path, out: Path, code: str, csv_name: str, title: str) -> None:
    """M1-M5 通用带宽曲线: size_bytes, cycle_total, repeats, baseline."""
    p = raw / csv_name
    if not p.exists():
        return
    df = pd.read_csv(p)
    if not {"size_bytes", "cycle_total"}.issubset(df.columns):
        return
    df = df.copy()
    base = df["baseline"] if "baseline" in df.columns else 0
    reps = df["repeats"] if "repeats" in df.columns else 1
    cyc = df["cycle_total"] - base
    bytes_total = df["size_bytes"] * reps
    df["gbps"] = bytes_total / (cyc / SYS_TICK_HZ) / 1e9
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    sns.lineplot(data=df, x="size_bytes", y="gbps", marker="o", ax=ax)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("transfer size (bytes)")
    ax.set_ylabel("bandwidth (GB/s)")
    ax.set_title(f"{code}: {title}")
    _save(fig, out / f"{code.lower()}_bw_curve.png")


def plot_m8_dma_startup(raw: Path, out: Path) -> None:
    """M8: size_halfs, cycle_total, repeats, baseline → per-DMA sys cycles + GB/s."""
    p = raw / "m8_dma_startup.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    df = df.copy()
    base = df["baseline"] if "baseline" in df.columns else 0
    reps = df["repeats"] if "repeats" in df.columns else 1
    cyc = df["cycle_total"] - base
    df["sys_cyc_per_dma"] = cyc / np.maximum(reps, 1)
    df["bytes"] = df["size_halfs"] * 2
    df["gbps"] = (df["bytes"] * reps) / (cyc / SYS_TICK_HZ) / 1e9
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    sns.lineplot(data=df, x="size_halfs", y="sys_cyc_per_dma",
                 marker="o", ax=ax, color="purple")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("transfer size (halfs)")
    ax.set_ylabel("system cycles per DMA")
    ax.set_title("M8: DMA startup overhead")
    _save(fig, out / "m8_dma_startup.png")


def plot_m7_capacity(raw: Path, out: Path) -> None:
    p = raw / "m7_buffer_capacity.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    if not {"buf_name", "declared_kb", "observed_kb"}.issubset(df.columns):
        return
    fig, ax = plt.subplots(figsize=(5, 3.2))
    width = 0.4
    x = np.arange(len(df))
    ax.bar(x - width / 2, df["declared_kb"], width=width, label="declared")
    ax.bar(x + width / 2, df["observed_kb"], width=width, label="observed")
    ax.set_xticks(x)
    ax.set_xticklabels(df["buf_name"])
    ax.set_ylabel("KB")
    ax.set_title("M7: Buffer capacity (declared vs observed)")
    ax.legend()
    _save(fig, out / "m7_buffer_capacity.png")


def plot_s3_loadstore(raw: Path, out: Path) -> None:
    p = raw / "s3_scalar_loadstore_lat.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    # S3 拆双 baseline 后 CSV 只有 baseline_load/baseline_store, 没 baseline 列
    if "baseline_load" in df.columns and "baseline_store" in df.columns:
        load_net  = df["load_cycle"]  - df["baseline_load"]
        store_net = df["store_cycle"] - df["baseline_store"]
    else:
        base = df["baseline"] if "baseline" in df.columns else 0
        load_net  = df["load_cycle"]  - base
        store_net = df["store_cycle"] - base
    long_df = pd.DataFrame({
        "kind":  ["load"] * len(df) + ["store"] * len(df),
        "cycle": pd.concat([load_net, store_net], ignore_index=True),
    })
    fig, ax = plt.subplots(figsize=(5, 3))
    sns.boxplot(data=long_df, x="kind", y="cycle", ax=ax)
    ax.set_ylabel("system cycles (chain total)")
    ax.set_title("S3: Scalar load vs store dep-chain cycles")
    _save(fig, out / "s3_loadstore.png")


def plot_m6_stride(raw: Path, out: Path) -> None:
    """M6: 按 stride_halfs 分组画 latency lineplot, 暴露 HBM 延迟随 stride 增大的趋势.
    分 stride 用 lineplot 而非直方图, 保留各档 stride 的 latency 走向.
    """
    p = raw / "m6_hbm_lat.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    if not {"stride_halfs", "cycle_total"}.issubset(df.columns):
        return
    df = df.copy()
    base = df["baseline"] if "baseline" in df.columns else 0
    df["lat_net"] = df["cycle_total"] - base
    df["stride_kb"] = df["stride_halfs"] * 2 / 1024
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    sns.lineplot(data=df, x="stride_kb", y="lat_net", marker="o", ax=ax, errorbar=("ci", 95))
    ax.set_xscale("log", base=2)
    ax.set_xlabel("stride (KB)")
    ax.set_ylabel("system cycles (chain total - baseline)")
    ax.set_title("M6: HBM latency vs access stride")
    _save(fig, out / "m6_stride_sweep.png")


def plot_v5_rot_sweep(raw: Path, out: Path) -> None:
    """V5: rot, cycle_total, baseline.
    画 cycles/Add (= (cycle_total - baseline) / CHAIN_LEN) vs ROT 折线图,
    主结论 = 向量寄存器访问延迟 = ROT=1 暴露的端到端 RAW 依赖延迟 (必要时减大 ROT 吞吐平台值);
    大 ROT 处的平台 = throughput-bound 间隔, sweep 仅作佐证 (参考 Jia 2018 Volta, Accel-Sim lat_float)."""
    p = raw / "v5_vec_reg_lat.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    if not {"rot", "cycle_total"}.issubset(df.columns):
        return
    CHAIN_LEN = 1024
    df = df.copy()
    base = df["baseline"] if "baseline" in df.columns else 0
    df["cycles_per_add"] = (df["cycle_total"] - base) / CHAIN_LEN
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    sns.lineplot(data=df, x="rot", y="cycles_per_add", marker="o", ax=ax,
                 color="steelblue", errorbar=("ci", 95))
    ax.set_xlabel("RAW distance ROT")
    ax.set_ylabel("system cycles per Add")
    ax.set_title("V5: cycles/Add vs ROT (RAW-distance sweep)")
    _save(fig, out / "v5_rot_sweep.png")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()

    raw = Path(args.raw)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 每个图独立兜底: 单条数据异常 (如某 bench 全 0, log 轴无正值) 只跳过该图,
    # 不连累其余图 —— 一趟实验来之不易, 不让一条坏曲线把所有 figure 全废掉。
    def _try(fn, *a):
        try:
            fn(raw, out, *a)
        except Exception as e:
            print(f"  [skip] {fn.__name__}({', '.join(map(str, a))}): {type(e).__name__}: {e}")

    # latency 分布 (cycle_total + baseline)
    _try(plot_lat_dist, "S1", "s1_scalar_add_lat.csv",   "scalar add latency")
    _try(plot_lat_dist, "V1", "v1_vec_fp32_add_lat.csv", "vector fp32 add latency")
    _try(plot_lat_dist, "V2", "v2_vec_fp32_mul_lat.csv", "vector fp32 mul latency")
    _try(plot_lat_dist, "C1", "c1_cube_tile_lat.csv",    "cube single tile latency")

    # 流水线/缩放
    _try(plot_v4_pipeline)
    _try(plot_c3_pipeline)
    _try(plot_c5_scaling)
    _try(plot_c4_l0)

    # 带宽曲线 (M1-M5)
    _try(plot_bw_curve, "M1", "m1_l1_read_bw.csv",  "L1 read bandwidth")
    _try(plot_bw_curve, "M2", "m2_l1_write_bw.csv", "L1 write bandwidth")
    _try(plot_bw_curve, "M3", "m3_l0a_bw.csv",      "L0A bandwidth")
    _try(plot_bw_curve, "M4", "m4_l0b_bw.csv",      "L0B bandwidth")
    _try(plot_bw_curve, "M5", "m5_l0c_bw.csv",      "L0C bandwidth")

    # M8 DMA startup
    _try(plot_m8_dma_startup)

    # 容量
    _try(plot_m7_capacity)

    # 两个特殊 read/write 分量
    _try(plot_s3_loadstore)
    _try(plot_v5_rot_sweep)

    # M6 stride sweep (lineplot, 分 stride 显示)
    _try(plot_m6_stride)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
