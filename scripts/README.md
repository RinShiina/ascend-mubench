# scripts/

工作流（NPU 主机）：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 注入 ASCEND_HOME_PATH
bash scripts/build.sh                                # 编译 25 个可执行 (默认 SOC=Ascend910B3)
bash scripts/run_all.sh                              # 跑全部 → results/raw/
python3 scripts/analyze.py                           # 聚合 → results/summary.csv + params.json
python3 scripts/plot.py                              # 出图 → results/figures/
```
（更省事：在 https://scow-zy.pku.edu.cn/ 集群上直接 `cbatch run_mubench.sh`（CraneSched 调度器）一条龙跑完上面四步 + 自动装 Python 依赖；其它调度器按需改脚本头。）

## build.sh
- KernelLaunch 直调编法：device kernel (`benchmarks/*/*_kernel.cpp`) 交给 CANN 的 `ascendc_library` 编进 `libmubench_kernels.so`；host (`*_host.cpp`) 用 g++ 编，经 `xxx_do(...)` 调 kernel
- `SOC_VERSION` 可用环境变量覆盖：`Ascend910B3`（cntrain 真机出数据）/ `Ascend310P3`（cninfer 仅验证编译+管道）
- 产出 `build/bin/ubench_*` + `build/lib/libmubench_kernels.so`（run 时 `run_all.sh` 会把 .so 目录加进 `LD_LIBRARY_PATH`）

## run_all.sh
- 顺序跑 25 个 bench (21 参数, M7 含 5 个独立可执行)，每个 stdout/stderr → `results/raw/<name>.log`
- 每个 bench 自己写 `results/raw/<name>.csv`
- 末尾打印 pass/fail 计数

## analyze.py
- 读取 raw CSV，按 bench 类型（latency / throughput / bandwidth / scan）应用不同公式
- 关键常量在文件顶部：`SYS_TICK_HZ = 50e6`（GetSystemCycle 频率，对应 50 MHz tick）+ `AI_CORE_HZ = 1.8e9`（910B AI Core 标称频率，sys cycle × SYS_TO_AICORE=36 换算到 AI Core cycle）
- 输出：
  - `results/summary.csv` — 21 行参数表
  - `results/params.json` — 给报告引用的结构化数据

## plot.py
- 用 seaborn whitegrid 风格；每张图独立函数；共出 18 张
- 主要图：
  - latency 分布（S1/V1/V2/C1，4 张 `*_distribution.png`）
  - 流水线深度曲线（V4/C3，2 张 `*_pipeline_depth.png`）
  - C5 三维 scaling（1 张 `c5_scaling.png`）
  - C4 三 buf 延迟箱型（1 张 `c4_l0_lat.png`）
  - 带宽曲线（M1-M5，5 张 `m*_bw_curve.png`）
  - M6 stride sweep 折线（1 张 `m6_stride_sweep.png`，stride 收敛）
  - M7 容量柱状（1 张 `m7_buffer_capacity.png`）
  - M8 DMA 启动开销 + α+β 拟合（1 张 `m8_dma_startup.png`）
  - S3 load/store 箱型（1 张 `s3_loadstore.png`）
  - V5 RAW 距离 sweep 折线（1 张 `v5_rot_sweep.png`，cycles/Add vs ROT；寄存器访问延迟 = ROT=1 依赖延迟，大 ROT 平台佐证）
- 输出到 `results/figures/`，文件名与 `report/report.md` 引用对齐

## 不画图的情况
若只需要数字不出图，可单独跑 `analyze.py`。
