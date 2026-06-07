# ascend-mubench

昇腾 910B AI Core 微基准测试套件。21 个微基准参数（M7 拆为各级 buffer 容量子探测，共 25 个独立可执行）分四组覆盖 Scalar / Vector / Cube / MTE 单元，输出 cycle 数与带宽，参考 Accel-Sim GPU Microbenchmark 方法论。

## 目录结构

```
ascend-mubench/
├── CMakeLists.txt
├── common/                 # cycle counter wrapper + host runner
├── benchmarks/
│   ├── scalar/             # S1-S3
│   ├── vector/             # V1-V5
│   ├── cube/               # C1-C5（AIC-only）
│   └── mte/                # M1-M8
├── scripts/
│   ├── build.sh            # 一键编译 25 个可执行 (21 参数, M7 拆多子)
│   ├── run_all.sh          # 跑全部并落 CSV 到 results/
│   ├── analyze.py          # 聚合 21 参数 + 中位数/方差
│   └── plot.py             # seaborn 出 18 张图（latency 分布/拐点/缩放/带宽/容量/DMA 启动/V5 ROT sweep）
├── results/                # CSV 与图（gitignore）
└── report/
    └── report.md           # 报告 markdown 模板
```

## 用法

任意装有 CANN 的昇腾 NPU 主机上，直接：

```bash
bash scripts/build.sh           # 编译 25 个独立可执行文件 (21 参数, M7 拆多子) 到 build/
bash scripts/run_all.sh         # 跑全部 bench，落 CSV 到 results/raw/
python3 scripts/analyze.py      # 聚合到 results/summary.csv 与 results/params.json
python3 scripts/plot.py         # 出 results/figures/ 下若干图
```

提交脚本（`run_mubench.sh` / `probe_timer.sh` / `check_910b_compile.sh`）里的 `#CBATCH` 指令是针对 https://scow-zy.pku.edu.cn/ 这套集群（CraneSched 调度器，`cbatch` 提交）写的；换到其它调度器按需改头即可，benchmark 本体不依赖调度器。

## 测量学说明

部分参数（M1-M5 / C4 / V5）测的是昇腾物理通路对应的量，与 GPU 同名指标的物理量不同，方法对齐 Accel-Sim；逐项对照与依据见报告 §3.5。

## 编号对应表

| 编号 | 项 | 单位 | 文件 |
|---|---|---|---|
| S1 | 标量加法延迟 | cycles | benchmarks/scalar/s1_scalar_add_lat.cpp |
| S2 | 标量吞吐率 | ops/cycle | benchmarks/scalar/s2_scalar_throughput.cpp |
| S3 | 标量访存延迟 | cycles | benchmarks/scalar/s3_scalar_loadstore_lat.cpp |
| V1 | FP32 向量加法延迟 | cycles | benchmarks/vector/v1_vec_fp32_add_lat.cpp |
| V2 | FP32 向量乘法延迟 | cycles | benchmarks/vector/v2_vec_fp32_mul_lat.cpp |
| V3 | 向量吞吐率 | ops/cycle | benchmarks/vector/v3_vec_throughput.cpp |
| V4 | 向量流水线深度 | 条 | benchmarks/vector/v4_vec_pipeline_depth.cpp |
| V5 | 向量寄存器访问延迟（ROT=1 依赖延迟，ROT sweep 佐证） | cycles | benchmarks/vector/v5_vec_reg_lat.cpp |
| C1 | 矩阵乘单 tile 延迟 | cycles | benchmarks/cube/c1_cube_tile_lat.cpp |
| C2 | 矩阵乘吞吐率 | TFLOPS | benchmarks/cube/c2_cube_throughput.cpp |
| C3 | 矩阵乘流水线深度 | 条 | benchmarks/cube/c3_cube_pipeline_depth.cpp |
| C4 | MTE1/Fixpipe 通道 issue interval（非 cache lookup） | cycles | benchmarks/cube/c4_l0_lat.cpp |
| C5 | 矩阵乘规模缩放 | 折线 | benchmarks/cube/c5_cube_scaling.cpp |
| M1 | L1 Buffer 读带宽 | GB/s | benchmarks/mte/m1_l1_read_bw.cpp |
| M2 | L1 Buffer 写带宽（实测 GM→L1 MTE2 路径，HBM 读 cap） | GB/s | benchmarks/mte/m2_l1_write_bw.cpp |
| M3 | L0A 带宽 | GB/s | benchmarks/mte/m3_l0a_bw.cpp |
| M4 | L0B 带宽 | GB/s | benchmarks/mte/m4_l0b_bw.cpp |
| M5 | L0C 写出带宽（CO1→GM via Fixpipe，HBM 写 cap） | GB/s | benchmarks/mte/m5_l0c_bw.cpp |
| M6 | DDR/HBM 访存延迟 | cycles | benchmarks/mte/m6_hbm_lat.cpp |
| M7 | 各级 Buffer 容量 | KB | benchmarks/mte/m7_*_capacity.cpp (5 files) |
| M8 | DMA 启动开销 | cycles | benchmarks/mte/m8_dma_startup.cpp |

## 设计原则

- 隔离性：每个 bench 只测一种操作，PipeBarrier 严格隔离
- 可控性：扫描参数（链长 / 数据量 / 重复次数）暴露规律
- 可重复性：依 bench 类型 32-256 次取中位数（单点重复测量类 S1-S3/V1-V3/C1 用 256；拐点/容量扫描类 V4=64/V5=256/C3=32/C4=128/C5=32/M6=64/M8=64 /档；带宽类 M1-M5 用 32/size；M7 单 InitBuffer probe）
- 可验证性：每个参数有物理上下界，超界即标红警告
- 防优化：dependency chain + 伪写回 GM

## 环境

- 昇腾 910B AI Core（AIC×20 + AIV×40）
- CANN 8.0+
- Bisheng 编译器
- Python 3.9+（numpy / pandas / seaborn / matplotlib）

## 参考

- Accel-Sim GPU Microbenchmark 套件（accel-sim/accel-sim-framework）
- Wong et al., "Demystifying GPU Microarchitecture", ISPASS 2010
- Jia et al., "Dissecting the NVIDIA Volta GPU Architecture", arXiv:1804.06826
- 华为 Ascend C 编程手册（hiascend.com）
