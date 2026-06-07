# Lab2 — 昇腾 NPU 微基准测试

## 一、实验目的

设计并实现 21 个微基准参数（M7 含 5 个 buffer 子探测，共 25 个独立可执行），在昇腾 910B AI Core 上实测 Scalar / Vector / Cube / MTE 四类微架构组件的延迟、吞吐率与带宽。方法论参考 Accel-Sim GPU Microbenchmark 套件和 Wong et al. ISPASS 2010 的依赖链构造，结合昇腾 in-order + 显式流水的特点做了调整。

## 二、实验环境

| 项 | 值 |
|---|---|
| 计算卡 | 昇腾 910B |
| AI Core | AIC×20 + AIV×40 |
| 主频 | ~1.8 GHz（标称，host event 标定） |
| 片上存储 | UB 192 KB / L1 512 KB / L0A 64 KB / L0B 64 KB / L0C 128 KB |
| 工具链 | CANN 8.0 + Bisheng |
| Host 框架 | ACL Runtime + 自写 main |

## 三、整体设计

### 3.1 通用范式

参考 Accel-Sim 套件，每个 μbench 遵循四原则：

| 原则 | 实现 |
|---|---|
| 隔离性 | 单核单 pipe，前后 `PipeBarrier<PIPE_ALL>` 排空 |
| 可控性 | 测量段长度 N、扫描步长由 host 参数控制 |
| 可重复性 | 单点重复测量类（S1-S3, V1-V3, C1, C2）256 样本；拐点/容量扫描类（V4, V5, C3, C4, C5, M6, M8）32-256 样本/档；带宽类（M1-M5）32 样本/size；取中位数 + 四分位 |
| 可验证性 | 每个参数标注理论上下界，超界标红 |

### 3.2 四类基础模式

| 模式 | 用途 | 公式 |
|---|---|---|
| Dependency Chain | 延迟（S1/V1/V2/C1/M6 等） | `latency = (cycle_end - cycle_start - baseline) / N` |
| ILP 拉满 | 吞吐（S2/V3/C2） | `ops_per_cycle = K_indep * N / cycle` |
| Linear Sweep | 流水线深度 / 缩放（V4/C3/C5） | 拟合拐点 |
| Streaming + 线性拟合 | 带宽 / DMA 启动（M1-M5/M8） | M1-M5: `GB/s = bytes / time`；M8: `T(n) = α + β·n` 解启动开销 α |
| Declared Check + SDK Query | 容量（M7） | declared: `InitBuffer(declared_kb)` 编译通过 + kernel 跑通；observed: host `aclrtGetSocName()` → SoC 表查 KB（非动态写满探边界） |

### 3.3 防优化

- 防 DCE：累加器最终值通过 `mubench::SinkToGM` 真写 GM（`GlobalTensor.SetValue`），编译器不能 DCE 整段
- 常量传播 / strength reduction 阻断：每轮 mutation 用 `sd[i & 15]`，其中 16 个 seed 是 host `std::random_device` 生成、运行时从 GM 加载（DataCopyPad → UB → scalar reg），编译期不可推断，LLVM SCEV 推不出闭式和
- `#pragma unroll 1` 阻止激进展开污染 cycle 计数
- 同 buffer 自依赖（`Add(x, x, x, 64)`）比异 buffer（`Add(y, x1, x2, 64)`）更难被 reorder
- 防 L2 命中：HBM 路径 bench（M2 / M5 / M6 / M8）的访问 window 一律拉到 ≥ 384 MB = 2× L2（910B L2 ≈ 192 MB），对齐 Accel-Sim `mem_lat` 标准（array ≥ 2× L2），确保测真 HBM 而非 L2 命中；各 bench 的 walk 构造见对应节

### 3.4 工程结构

```
ascend-mubench/
├── CMakeLists.txt          统一编译 25 个独立 executable (21 参数, M7 拆 5 子)
├── common/                 cycle counter + ACL runtime wrapper
├── benchmarks/{scalar,vector,cube,mte}/   25 个 .cpp (21 参数, M7 拆 5)
├── scripts/                build/run/analyze/plot
└── report/                 本报告
```

### 3.5 与 Accel-Sim GPU Microbenchmark 套件的对照表

为防止物理量被混淆，下表列出每个 bench 在 Accel-Sim 中的等价物（如有）以及"物理量是否真正相同"。

注：本项目 L1→L0A/L0B 搬运（c1-c5 + m1/m3/m4/m5）统一用 `LoadData`（`LoadData2dParams`，走 PIPE_MTE1）——这是 Atlas A2 上 A1/B1→A2/B2 的合法通路（`api_07_0103` 的 Local→Local 通路表不含该方向，官方 matmul example `api_07_0251` 亦用 `LoadData`/`LoadDataWithTranspose` 而非 DataCopy）；GM→L1 仍用 `DataCopy`（合法通路），L0C→GM 用 `Fixpipe`。cube bench 只测 cycle 不校验 Mmad 数值，故 `LoadData` 用非转置最小 fractal 即可。

| bench | Accel-Sim 等价 | 物理量同否 | 说明 |
|---|---|---|---|
| S1 | `ubench/core/lat_int32/lat_int32.h` | 是 | 标量 add self-chain，RAW dep |
| S2 | `ubench/core/MaxIops_int32/MaxFlops_int32.h` | 是 | ILP 标量 throughput |
| S3 | `ubench/l1_cache/l1_lat/l1_lat.h` (近似) | 部分 | 我们测 UB scalar load/store；GPU 测 L1 cache pointer-chasing；UB 是 scratchpad 而非 cache |
| V1 | `ubench/core/lat_float/lat_float.h` | 是 | FMA / Add self-chain；本测显式 `PipeBarrier<PIPE_V>`、baseline 对称扣 barrier；GPU 是编译器隐式串行 |
| V2 | 无 | N/A | GPU 上 mul ≡ FMA(0+a·b)，Accel-Sim 不单独测；NPU `Mul` 是独立 vector op，单独测可与 V1 对比分离 mul/add ALU 是否独占 |
| V3 | `ubench/core/MaxFlops_float/MaxFlops_float.h` | 是（单位需注明） | ops/cycle = vector-op/cycle（1 vector-op = 64 elements），换 element-op/cycle 需 ×64 |
| V4 | 无 | N/A | 扩展（Wong 2010 思路扫宽度找拐点） |
| V5 | `ubench/core/lat_float/lat_float.h` (近似) | 部分 | 向量寄存器访问延迟(cycles)：取 ROT=1 的依赖延迟，必要时减大 ROT 吞吐平台值；读写不分离（NPU 操作数全 UB LocalTensor、in-order forwarding；Accel-Sim 亦不分 reg R/W 端口） |
| C1 | `ubench/core/tensor_lat_half/...` | 是 | 单 tile MMA / Mmad self-chain |
| C2 | `ubench/core/tensor_bw_half/...` | 是 | 张量核 throughput |
| C3 | 无 | N/A | 扩展（V4 思路移到 Cube） |
| C4 | `ubench/l1_cache/l1_lat/l1_lat.h` | 否 | GPU 测 L1 cache pointer-chasing；本测 MTE1 串行 issue interval（staging buffer 非 cache，L0 不可寻址，无 pointer-chasing 等价物） |
| C5 | 无 | N/A | 扩展（Sun 2022 H100 tensor core 缩放同思路） |
| M1 | `ubench/l1_cache/l1_bw_32f/l1_bw_32f.cu` | 否 | GPU 是 thread-level LDG 并发的 L1 总带宽；本测是 MTE1 单通道 `LoadData` 流水重叠的稳态峰值带宽 |
| M2 | 无直接对应 | N/A | L1 无标量直写口，写 L1 只能经搬运指令；本 bench 测主路径 GM→L1（经 MTE2，`TPosition::A1`, `PIPE_MTE2`）的写带宽，受 HBM 读带宽 cap |
| M3 | `ubench/l1_cache/l1_bw_32f/l1_bw_32f.cu` | 否 | 与 M1 同物理通道 (L1→L0A via MTE1) 的 sanity check |
| M4 | `ubench/l1_cache/l1_bw_32f/l1_bw_32f.cu` | 否 | 与 M1/M3 共用 MTE1 通道，dst 改 L0B；数值应接近，差值反映 dst routing |
| M5 | 无 | N/A | 910B(A2)/A3 的 Fixpipe 只支持 V220 接口 = CO1(L0C)→GM，无 CO1→UB，被 HBM 写 cap 限制（CO1→UB 属 Atlas 200I/500 A2(M300)，L0C→UB 属 Atlas 310P 推理系列） |
| M6 | `ubench/mem/mem_lat/mem_lat.h` | 是 | HBM 首字延迟，data-dep pointer-chasing |
| M7 | `cudaGetDeviceProperties(&prop,dev).sharedMemPerMultiprocessor` | 部分 | GPU `cudaGetDeviceProperties` 是 driver 实测/记录返回；NPU 是 `aclrtGetSocName()` → SoC 静态 spec 表 (`runner.cpp::kSocTable`, dav-c220 spec) 查表，等效（同样是 device-identity → 容量），但非同一 API 类（不走 driver 实测，走 SoC 静态规格表）；declared 侧用 ccec static_assert 编译期校验 |
| M8 | 无直接对应 | N/A | DMA 启动 α 拟合，扩展 |

Accel-Sim 文件均位于 accel-sim/gpu-app-collection 仓库 `src/cuda/GPU_Microbenchmark/` 下。

### 3.6 测量学约定

各参数报告值相对真值的方向统一约定如下，单 bench 段不再展开：

- 吞吐类（S2 / V3 / C2 / C3）：四者均不减空循环 baseline——该空循环骨架（标量取数或 `operator[]` 指针算术，无稳态发射）与主测流水不等价，相减会系统性偏置，对齐 Accel-Sim `MaxFlops` / `tensor_bw_half` 直接除总指令数的做法；又因 ILP 未必填满 issue 宽度、cube 另含 lane 内复用同 L0C tile 的 WAW 串行（C2 `cmatrixInitVal=true` 每轮覆盖写是 WAW；Accel-Sim `tensor_bw_half` 用 c_frag 累加是 RAW，机制不同但同把单 tile 连续写串行化），故报告值是单调下界，真峰值 ≥ 观测。
- 含同步的延迟（M6）：每跳含一次 MTE2→S 跨 pipe 同步（pointer-chase 取回地址必需，NPU 特有不可消除），故 M6 是 HBM 首字延迟的单调上界。
- 距离 / 差值类（S3 / V5）：差值/N 是延迟下界（Wong 2010），真延迟上界 = baseline issue interval + 差值；V5 报向量寄存器访问延迟（ROT=1 依赖延迟，必要时减大 ROT 吞吐平台值），ROT sweep 仅作佐证。

## 四、Scalar Unit（S1-S3）

### 4.1 S1 — 标量加法延迟

测什么：单条标量加法指令从发射到完成的周期数。

怎么测：构造长度 1024 的强依赖链 `b = b + sd[i & 15]`（`sd[]` 是 GM 加载的 16 个伪随机 seed，编译期不可知 → 阻止 SCEV 把 chain 折叠成闭式和），前后 `PipeBarrier<PIPE_ALL>` 包夹读 `GetSystemCycle`。`(cycle_total - baseline) / chain_len` 即单 add 延迟。

为什么这样设计：Scalar pipe in-order 单发射，dep chain 强制串行，cycle 累加均匀；baseline 减去 cycle counter 自身读延迟（~10-20 cycle）。

结果（待实验）：median / mean / std = TODO cycles。

物理上界：常见 RISC scalar add 1-4 cycle，> 8 cycle 即异常。

图：`results/figures/s1_distribution.png`

### 4.2 S2 — 标量吞吐率

测什么：单位时间内可完成的标量加法运算次数（ops/cycle）。

怎么测：四条独立累加器 `a/b/c/d += mut`（`mut = sd[i&15]`，sd 是 GM 加载的 16 个伪随机种子防 SCEV 折叠）同步推进，每轮 4 ops；不加 PipeBarrier 让 Scalar pipe 自由发射；`ops_per_cycle = 4·CHAIN_LEN / cycle_total`（不减 baseline，见 §3.6；analyze.py 侧等价于 `4 / scalar_median`）。

为什么这样设计：4 个独立累加器去 RAW 依赖暴露 scalar pipe issue 宽度；4 lane 固定（不扫），4 已触及 scalar 单元 issue 上界。

结果（待实验）：median = TODO ops/cycle。

物理上界：标量单元单发射 → 接近 1.0 ops/cycle。

### 4.3 S3 — 标量访存延迟

测什么：标量 Load 和 Store 的访问延迟（区分读写两种）。

怎么测：pointer-chasing 经 `LocalTensor.GetValue`，步长 257 与 1024 互素形成单环；数据 UB-resident（非 GM Load/Store），实测的是 UB scalar 访问延迟而非 HBM。每个 chain length 1024。

为什么这样设计：pointer chasing 防 prefetch（编译期不能知道下一个地址），暴露真实 load latency。

结果（待实验）：load = TODO，store = TODO cycles。

图：`results/figures/s3_loadstore.png`

物理上界：UB 单 hit 4-10 cycles。

测量学约定：差值/N 是延迟下界（Wong 2010），真 L_load 上界 = baseline issue interval + 差值（见 §3.6）。

## 五、Vector Unit（V1-V5）

### 5.1 V1 — FP32 向量加法延迟

测什么：单条 FP32 向量加法指令（`Add(x, x, y, 64)`）从发射到完成的周期数。

怎么测：`LocalTensor<float>` 一段 UB（64 elem = 256B），dep chain N=1024 次 `Add(x, x, y, 64)`（x 累加 y，y 是 GM 加载的常向量，dst==src=x 形成 RAW 强依赖），每次中间 `PipeBarrier<PIPE_V>` 强制 RAW 暴露 latency；baseline 是 N 次空 PipeBarrier。

为什么这样设计：Vector 单条指令固定处理 256B（FP32 64 elem），不需要扫数据量；`PipeBarrier<PIPE_V>` 强制串行让 latency 不被流水隐藏。

结果（待实验）：TODO cycles。

物理上界：现代 SIMD FP32 ADD 4-8 cycles（参考 Volta FFMA = 4）。Accel-Sim 对照见 §3.5 V1 行。

图：`results/figures/v1_distribution.png`

### 5.2 V2 — FP32 向量乘法延迟

测什么：单条 `Mul(x, x, y, 64)` 延迟（dst==src1=x，src2=y 形成 RAW 强依赖）。

怎么测：同 V1 但操作改 Mul；y 是 GM 加载的常向量（host 端写 `nextafterf(1.0f, 2.0f)` ≈ 1+1.19e-7），编译期不可知 → 防 Mul-by-constant 化简，同时让 x 从 1.0 累乘 1024 次后变成 ≈ 1.0001+ 可由 SinkToGM 验证 chain 真跑过。

结果（待实验）：TODO cycles。

物理上界：通常与 Add 同量级（同一 ALU）；与 V1 对比可判断 mul 与 add 是否共享 ALU 端口（GPU 上 mul 被编译器 fold 进 FMA 无法分离，NPU 上 Mul 是独立向量指令，单独测有学术价值，见 §3.5 V2 行）。

图：`results/figures/v2_distribution.png`

### 5.3 V3 — 向量吞吐率

测什么：去 PipeBarrier 情况下，每 cycle 完成的向量加法数。

怎么测：4 条独立 `LocalTensor<float>` 同时跑 `Adds(xi, xi, mut, 64)`（`Adds` 是向量+标量广播加法，与 vector+vector `Add` 同走 vector 加法 ALU、throughput 等价；标量 `mut = sd[i & 15]` 取自 GM 加载的伪随机数防 SCEV/DCE），lane 间无 RAW；`ops_per_cycle = 4·CHAIN_LEN / cycle_total`（对齐 Accel-Sim `MaxFlops_float.h`，不减空循环 baseline——空骨架与稳态 Adds 流水不等价，相减会系统性偏置；稳态下骨架开销摊到 4096 条指令上趋于零）。

结果（待实验）：TODO ops/cycle。单位口径：`ops_per_cycle` = vector-op/cycle，1 vector-op = 1 条 `Adds` 处理 64 个 FP32 元素，换 element-op/cycle 需 ×64（Accel-Sim `MaxFlops_float.h` 同口径）。

物理上界：910B AIV 理论 256B/cycle → FP32 单 Add 是 1.0 vector-op/cycle = 64 element-op/cycle。throughput 是单调下界（real ≥ measured，见 §3.6）。

### 5.4 V4 — 向量流水线深度

测什么：Vector pipe 能同时容纳的指令数。

怎么测：扫 K = 1, 2, 4, 8, 16, 32 条无依赖独立 `Add`，无 PipeBarrier，测总 cycle；曲线在 K = 流水线深度 处出现拐点（cycle 不再随 K 线性增长）。

结果（待实验）：拐点 K ≈ TODO。

图：`results/figures/v4_pipeline_depth.png`

物理上界：典型 4-8 级（参考 GPU FFMA pipeline）。

### 5.5 V5 — 向量寄存器访问延迟（cycles）

测什么：向量寄存器访问延迟（cycles）= ROT=1 的依赖延迟（必要时减去大 ROT 的吞吐平台值得到纯访问开销）。ROT sweep 曲线作为佐证：cycles/Add 从 ROT=1 端到端延迟下降到大 ROT 的 throughput-bound 平台。

怎么测：扫 ROT ∈ {1, 2, 3, 4, 6, 8, 16}, 每档跑 CHAIN_LEN=1024 次 `Add(x[(i+1)%rot], x[i%rot], y, 64)` 内层无 PipeBarrier；ROT=1 退化成 V1 自累加 RAW 串行（cycles/Add = 端到端访问延迟 L_v，即所求寄存器访问延迟）；ROT 增大足够时 RAW 距离把延迟流水隐藏，cycles/Add 趋平台 = 1/throughput（用于从 ROT=1 值扣出纯访问开销）。baseline 同骨架空循环 + 对称 `LocalTensor` `operator[]` 构造扣循环开销（V5 是延迟/距离量，扣 baseline 标定与 S1/V1 同口径）。CSV 列：`rot, cycle_total, baseline`，每档 256 样本。

为什么这样设计：ROT=1 强 RAW 自依赖让单 Add 的端到端访问延迟不被流水隐藏，即寄存器访问延迟；扫多档 ROT 画曲线（不止 ROT=1 vs ROT=4 两点）给出大 ROT 吞吐平台值用于扣除，方法对齐 Jia 2018 Volta 和 Accel-Sim `lat_float.h`。

结果（待实验）：ROT ∈ {1,2,3,4,6,8,16} 每档 cycles/Add = TODO；寄存器访问延迟 = ROT=1 依赖延迟（必要时减大 ROT 平台值）= TODO cycles。

物理上界：ROT=1 依赖延迟应与 V1 单条 Add 延迟同量级（4-8 cycle 常见 SIMD）；大 ROT 平台 cycles/Add 应 ≥ V3 的吞吐 per-op（吞吐由 vector issue 宽度决定）。

图：`results/figures/v5_rot_sweep.png`

为何不区分读写：两重理由。(a) NPU 物理——昇腾 Vector 单元无暴露的架构寄存器，`Add`/`Mul` 等操作数全是 LocalTensor（UB，TPosition VECIN/VECCALC/VECOUT），in-order forwarding 下读半/写半不可分离观测；(b) GPU 黄金标准同样不分——Accel-Sim `regfile_bw` 把 `reg_ports` 硬编（=2）、`lat_float` 用 RAW 自依赖链测整体单步延迟，均不分离寄存器读/写端口延迟。

## 六、Cube Unit（C1-C5）

注：Cube `Mmad` 只能在 AIC 跑，工程模板与 AIV-only 算子不同；数据流是 GM → MTE2 → L1 → MTE1 → L0A/L0B → Cube → L0C → FixPipe → GM/UB。

### 6.1 C1 — 单 tile 矩阵乘延迟

测什么：16×16×16 FP16 `Mmad`（最小 fractal tile）从发射到完成的周期数。

怎么测：L0A/L0B 预填好，dep chain N=1024 次 `Mmad` 累加到同一 L0C（`cmatrixInitVal=false` 形成 RAW），cycle / N 即单 tile latency。

结果（待实验）：TODO cycles。

物理上界：16×16×16 systolic 单 tile 16-32 cycles（启动 + drain）。

图：`results/figures/c1_distribution.png`

### 6.2 C2 — 矩阵乘吞吐率

测什么：MAC/s（每秒完成的 MAC 操作数）。

怎么测：LANES 条独立 `Mmad` 写不同 L0C tile（ILP 拉满），跑 CHAIN_LEN 步；单核 `mac/s = LANES·M·N·K·CHAIN_LEN / (cycle_total / 50e6)`（cycle_total 为 50 MHz system tick），全片投影 `chip_TFLOPS = mac/s × CORE_NUM_AIC(20) × 2 / 1e12`（不减 baseline，见 §3.6）。

结果（待实验）：单核实测 mac/s → 按 20 个 AIC 投影 TODO TFLOPS（`params.json["C2"]["chip_tflops_projected"]`；理论 ~376 TFLOPS FP16）。

含 lane 内 WAW 串行，真峰值 ≥ 观测（见 §3.6）。

### 6.3 C3 — 矩阵乘流水线深度

测什么：Cube 单元支持的最大流水线并行度。

怎么测：V4 思路移到 Cube，扫 K 条独立 `Mmad`，画 cycle vs K 找拐点。

结果（待实验）：K ≈ TODO。

图：`results/figures/c3_pipeline_depth.png`

含 lane 内同 tile 跨轮 WAW 串行，K_observed 偏保守（WAW 可能压低拐点可见度，真拐点 ≥ 观测，见 §3.6）。

### 6.4 C4 — MTE1 / Fixpipe 通道 issue interval（端到端 LoadData / Fixpipe 延迟）

测什么：MTE1 / Fixpipe 通道在真 RAW dep chain 模式下的串行 issue 间隔（L1→L0A / L1→L0B / L0C→GM 通道端到端 latency）。L0A/L0B/L0C 是 staging buffer 非 cache，无 pointer-chasing 等价物，物理量与 Accel-Sim `l1_lat`（cache lookup）不同，见 §3.5 C4 行。

怎么测：`LoadData(L0A, L1A, ...)` 拷一个最小 fractal tile（PIPE_MTE1），dep chain N=1024 次，dst 固定单格（后一条覆盖前一条）形成 WAW，中间 `PipeBarrier<PIPE_MTE1>` 串行 issue；L0C 段改用 `Fixpipe(gC, l0c, fp)` + `PipeBarrier<PIPE_FIX>`；baseline 用同结构空 PipeBarrier 循环扣骨架，latency = (cycle_total − baseline) / N。

结果（待实验）：MTE1 L1→L0A / MTE1 L1→L0B / Fixpipe L0C→GM 三通道 issue interval = TODO cycles。

图：`results/figures/c4_l0_lat.png`

### 6.5 C5 — 不同规模缩放关系

测什么：M / N / K 增大时 `Mmad` 总 cycle 的增长规律。

怎么测：固定其他两维 = 16；M / N / K 各维独立扫 ∈ {16, 32, 64, 128, 256}（各 5 档）；每点取中位数。三条曲线绘 size vs cycle。注：K=256 时 L0A=L0B=16×256×2=8 KB ≪ 64 KB，三档全段 L0 容量充裕，无容量约束。

结果（待实验）：见图。

图：`results/figures/c5_scaling.png`

预期：M/N 线性，K 也线性（systolic 启动 + (K/16) 次累加）。

## 七、MTE（M1-M8）

### 7.1 M1 — L1 Buffer 读带宽（MTE1 通道 L1→L0A 稳态带宽）

测什么：L1 → L0A 经 MTE1 通道连续搬运、循环内不串行（dst 轮转）的稳态峰值带宽（GB/s）；测的是单 AIC 单 MTE1 流水重叠吞吐，与 GPU thread-level LDG 聚合带宽物理来源不同（见 §3.5 M1 行）。

注（M1/M3/M4 共通）：官方 `GetCoreMemBw` 对 L0/L1/UB 标注预留暂不支持，未提供该级带宽规格，故此处为单搬运通道实测稳态带宽（μbench 实测量，非官方文档常数），物理量与 GPU thread 级聚合带宽不同。

怎么测：AIC kernel `LoadData(L0A, L1, ...)` 反复跑稳态，扫 size = 4 KB..64 KB（L0A 容量上限，源码 `L0A_CAP_BYTES = 64*1024`），每 size 取中位数；`GB/s = bytes / (cycles / 50e6) / 1e9`（`cycles` 是 `GetSystemCycle()` 50 MHz tick）。

结果（待实验）：峰值 TODO GB/s。

图：`results/figures/m1_bw_curve.png`

### 7.2 M2 — L1 Buffer 写带宽（实测 GM→L1 MTE2 路径，受 HBM 读 cap）

测什么：GM → L1 写带宽（即 L1 的写入侧）。

怎么测：`DataCopy(L1, gSrc, halfCount)` (PIPE_MTE2) 循环内不插 barrier、dst 轮转防合并、测段尾仅一次 `PipeBarrier<PIPE_MTE2>` 排空后读 cycle（对齐 M1 稳态范式，测 MTE2 单通道稳态峰值而非串行 issue-interval），扫 chunk size = 4 KB..512 KB（L1 上限 512 KB）。

注：L1 无标量直写口，写 L1 只能经搬运指令（除 GM→L1 经 MTE2 外，官方 `api_07_0103` 还有 UB→L1 即 TSCM 通路）。本 bench 测主路径 GM→L1（经 MTE2，`TPosition::A1` + `PIPE_MTE2`）的写带宽，实测同时受 HBM 读 cap 限制，非 L1 写入端物理峰值，需对照 M6 一起看。

防 L2 命中（见 §3.3）：扫 6 档 size ∈ {4, 16, 64, 128, 256, 512} KB；srcCap = 384 MB，REPEATS size-aware = max(64, srcCap/size/4) ∈ [192, 24576]，stride = max(halfCount, srcHalfs/REPEATS)，walk window ≥ srcCap → 测真 HBM→L1 BW。

图：`results/figures/m2_bw_curve.png`

### 7.3.1 M3 — L0A 入带宽（与 M1 同通道的 sanity check）

测什么：L1 → L0A 写带宽（即 L0A 入侧），与 M1 是同一 MTE1 物理通道的复测（仅 L1 出侧 vs L0A 入侧视角不同）。数值显著偏离 M1 即测量噪声或 baseline 标定问题，构成 sanity check。物理量同 M1，见 §3.5 M3 行。

怎么测：`LoadData(L0A, L1, ...)` (PIPE_MTE1)，扫 size ∈ {4 KB, 8 KB, 16 KB, 32 KB, 64 KB} (L0A 上限 64 KB)；REPEATS 次写不同 L0A dst 偏移防 dst 合并；`GB/s = bytes / (cycles / 50e6) / 1e9`。

结果（待实验）：峰值 TODO GB/s（期望 ≈ M1）。

物理上界：≤ L1↔L0A 理论 MTE1 通道峰值。

图：`results/figures/m3_bw_curve.png`

### 7.3.2 M4 — L0B 入带宽（同 MTE1 通道，dst 切到 L0B）

测什么：L1 → L0B 写带宽。L0A 与 L0B 共用同一 MTE1 通道（仅 dst routing 不同），数值应与 M1/M3 接近；显著偏离即 MTE1 通道 dst 选择 A2 vs B2 的路由开销或 port 偏差信号。物理量同 M1，见 §3.5 M4 行。

怎么测：同 M3 框架，dst 改 L0B (PIPE_MTE1)，扫 4 KB..64 KB。

结果（待实验）：峰值 TODO GB/s（期望 ≈ M1 / M3）。

物理上界：与 M3 对称（A2 / B2 共用 MTE1 流水）。

图：`results/figures/m4_bw_curve.png`

### 7.4 M5 — L0C 写出带宽（CO1→GM via Fixpipe，受 HBM 写 cap；910B 无 L0C→UB，只能 L0C→GM）

测什么：L0C (CO1) 经 Fixpipe 排空到 GM 的带宽。

怎么测：`Fixpipe(gDst[dstOff], l0c, fp)` (PIPE_FIX) 循环内不插 barrier、dst 轮转写不同 GM 偏移防合并（src l0c 固定只读无 hazard）、测段尾仅一次 `PipeBarrier<PIPE_FIX>` 排空（对齐 M1 稳态范式），扫 size = 4 KB..128 KB。

防 L2 命中（见 §3.3）：dstCap = 384 MB；kernel 端 `slotStride = dstSlots/REPEATS`，`dstOff = (r*slotStride % dstSlots)*mnElems`，REPEATS=64 次 walk 跨越整个 dstCap → 测真 HBM 写 cap 而非 L2 写。

注：910B(A2)/A3 的 Fixpipe 只支持 V220 接口 = CO1(L0C)→GM，无 CO1→UB（`api_07_0251`/`0104`）；CO1→UB 属 Atlas 200I/500 A2(M300) 的 `FixpipeParamsM300`，L0C→UB（增强 DataCopy 的 CO1→CO2）属 Atlas 310P 推理系列。核心结论：910B 无 L0C→UB、只能 L0C→GM，实测被 HBM 写 cap 约束，不可直接与 L0A/L0B 对照。

图：`results/figures/m5_bw_curve.png`

### 7.5 M6 — DDR/HBM 访存延迟

测什么：HBM 首字延迟。

怎么测：`DataCopyPad` 32B 最小粒度 GM → UB，每次完成后 `SetFlag<MTE2_S>`/`WaitFlag<MTE2_S>`（eventID 主测段循环外 `AllocEventID<MTE2_S>` 申请一次，循环内 1024 次复用同一 ID，段后 `ReleaseEventID`，规避 `FetchEventID` 反复获取的 api_07_0116 软警告）+ `ub.GetValue(i%COPY_HALF)` 把读回的标量 `p` 混入下次 GM offset（xorshift32 + `p` 决定），形成真 RAW data dep — 下次 MTE2 发射地址须等当前 MTE2 完成；dep chain N=1024 次取均值。baseline 不调同步原语，只跑 GetValue + xorshift 骨架，主测对称扣 `i%COPY_HALF` modulo 开销。测量学上是 HBM 首字延迟的单调上界（含一次 MTE2→S 同步开销，见 §3.6）。

防 L2 命中（见 §3.3）：stride ∈ {4, 8, 16, 64, 256, 512} KB 共 6 档；gmHalfs = maxStride × (CHAIN_LEN + 2) ≈ 537 MB；地址迭代 `off = (off + xorshift32) % addrCap`（`addrCap = (gmHalfs - COPY_HALF) / stride`），再乘 stride 落 GM，random walk window ≈ gmHalfs ≈ 537 MB → 暴露 HBM 首字延迟。

结果（待实验）：TODO cycles。

图：`results/figures/m6_stride_sweep.png`（按 stride 分组 lineplot，stride ≪ L2 时仍可能命中，stride ≫ L2 时收敛到 HBM 首字延迟）。

物理上界：HBM 首字延迟典型 200-500 cycles。

### 7.6 M7 — 各级 Buffer 容量

测什么：L1 / L0A / L0B / L0C 四级片上 buffer 的实际可用容量（PDF 要求项；代码另带一个 UB 子探测，列于表内供参考）。

怎么测：分两层。(1) declared 上限校验：每个 buf 单独 kernel 把 `InitBuffer` 写到文档值，ccec 编译期 static_assert 不让超界，能编通且 SyncStream 不报错即视为 declared 上限可用。(2) observed_kb 走 SDK runtime 查询：host 端 `aclrtGetSocName()` 拿 SoC 字符串（如 `Ascend910B1`），按前缀查 `runner.cpp::kSocTable`（dav-c220 spec）返回 KB。物理量类比 `cudaGetDeviceProperties.sharedMemPerMultiprocessor`，但非同一 API 类（见 §3.5 M7 行）。

为什么不直接调 `PlatformAscendC::GetCoreMemSize()`：该类公开构造器仅 `explicit PlatformAscendC(fe::PlatFormInfos*)`，`PlatFormInfos*` 只能从 `gert::TilingContext` 拿，而 `TilingContext` 仅存在于算子 tiling host 域（OpDef 注册路径），普通 ACL host binary 不可构造。fallback 链：`aclrtGetSocName` → `ASCEND_SOC_VERSION` env → declared；若 SoC 不在 `kSocTable` + env 未设，`QueryCoreMemSizeKB` 返回 `fallback_kb`（即 declared），observed_kb 退化为 declared_kb 与原始校验等价。

| Buffer | declared | observed (SDK runtime) |
|---|---|---|
| L1  | 512 KB | TODO |
| L0A | 64 KB  | TODO |
| L0B | 64 KB  | TODO |
| L0C | 128 KB | TODO |
| UB（参考子探测） | 192 KB | TODO (运行后填) |

图：`results/figures/m7_buffer_capacity.png`

### 7.7 M8 — 数据搬运启动开销

测什么：MTE 启动一次 DMA 的固定开销。

怎么测：单次 `DataCopy(count=1)` cycle 即固定开销；同时扫 N ∈ {1, 2, 4, 8, 16, 64, 256, 1024, 4096} half 拟合 `T(n) = α + β·n`（`np.polyfit`，最小二乘），截距 α 是启动开销，斜率 β 是每 half 的边际 cycle。baseline 与主测段结构对称（同款 uint64 offset 取模算式 + 空 barrier，仅不发 DataCopyPad），α 已扣除每轮地址计算的 scalar 余量，即 DMA 真启动开销。

防 L2 命中（见 §3.3）+ 样本去相关：srcCap = 384 MB；`stepHalfs = max(halfCount, srcCap/REPEATS) = 6 MB`；offset `off = ((uint64_t)s*7919 + r)*stepHalfs % srcCapHalfs`（7919 素数 stride 让 64 个 sample 起点错开，避免重复访问同 64 个 offset 导致 L2 命中拉低 α，`uint64_t` 防中间溢出）；每 sample walk window = 64 × stepHalfs ≫ L2 → 真 HBM 路径开销。

结果（待实验）：α ≈ TODO cycles（`results/params.json["M8"]["fit"]["alpha_sys_cycles"]`）。

图：`results/figures/m8_dma_startup.png`

## 八、统计与分析

### 8.1 数据采集

采样数依 bench 类型而异：单点重复测量类（S1-S3, V1-V3, C1, C2）256 样本；带宽类（M1-M5）32 样本/size × 5-6 size/bench（M1=5、M2=6、M3=5、M4=5、M5=6 档）；拐点/容量扫描类（V4=64, V5=256, C3=32, C4=128, C5=32, M6=64, M8=64 样本/档）每档 32-256 样本；M7 五个子探测各 1 单条 InitBuffer probe。每档取中位数 / 四分位数。原始 CSV 在 `results/raw/`，聚合表 `results/summary.csv`，结构化 JSON `results/params.json`。

### 8.2 主要结果汇总表

（实验完成后填入数值）

| 编号 | 参数 | 数值 | 单位 | 备注 |
|---|---|---|---|---|
| S1 | 标量加法延迟 | TODO | cycles | |
| S2 | 标量吞吐率 | TODO | ops/cycle | |
| S3 | 标量访存延迟（读/写） | TODO / TODO | cycles | |
| V1 | FP32 向量加法延迟 | TODO | cycles | |
| V2 | FP32 向量乘法延迟 | TODO | cycles | |
| V3 | 向量吞吐率 | TODO | vector-op/cycle | 1 vector-op = 64 element；× 64 即 element-op/cycle |
| V4 | 向量流水线深度 | TODO | 条 | |
| V5 | 向量寄存器访问延迟 | TODO | cycles | ROT=1 依赖延迟（必要时减大 ROT 平台值）；读写不分离 |
| C1 | 矩阵乘单 tile 延迟 | TODO | cycles | 16×16×16 FP16 |
| C2 | 矩阵乘吞吐率 | TODO | TFLOPS | |
| C3 | 矩阵乘流水线深度 | TODO | 条 | |
| C4 | MTE1/Fixpipe 通道 issue interval | TODO / TODO / TODO | cycles | L1→L0A / L1→L0B / L0C→GM；非 cache lookup |
| C5 | 规模缩放 | 折线图 | — | |
| M1 | L1 读带宽（MTE1 单通道 issue×tile） | TODO | GB/s | 非 GPU thread-level LDG 聚合带宽 |
| M2 | L1 写带宽（受 HBM 读 cap） | TODO | GB/s | |
| M3 | L0A 入带宽（与 M1 同通道 sanity） | TODO | GB/s | 期望 ≈ M1 |
| M4 | L0B 入带宽（同 MTE1 通道，dst→B2） | TODO | GB/s | 期望 ≈ M1/M3 |
| M5 | L0C 带宽 | TODO | GB/s | |
| M6 | HBM 访存延迟 | TODO | cycles | |
| M7 | Buffer 容量 | 见 § 7.6 | KB | |
| M8 | DMA 启动开销 | TODO | cycles | |

### 8.3 物理合理性 sanity check

实验后按下表检查；任何指标越界即标红并讨论原因。

| 类别 | 合理范围 |
|---|---|
| Scalar add | 1-4 cycles |
| Vector FP32 add | 4-8 cycles |
| Cube 16×16×16 | 16-32 cycles |
| Vector throughput | ≥ 0.7 ops/cycle |
| Cube throughput | ≥ 0.7 × 376 TFLOPS |
| L1 / L0 bandwidth | ≤ 理论峰值 |
| HBM bandwidth | ≤ 1.6 TB/s |
| HBM latency | 200-500 cycles |
| Buffer capacity | UB/L1/L0A/L0B/L0C 声明值 |

## 九、讨论

### 9.1 测量难点

- Cube `Mmad` 必须 AIC kernel，工程结构与 AIV-only 不同
- 跨 pipe 时序由 `SetFlag/WaitFlag<HardEvent::X_Y>` 控制，PipeBarrier 不跨 pipe
- baseline 标定关键：`GetSystemCycle` 自身 10-20 cycle，`PipeBarrier` 10-50 cycle，必须减去
- AIC / AIV 各自独立 cycle counter，不可跨核相减

### 9.2 与 Accel-Sim GPU 套件的差异

| GPU 套路 | 昇腾对应 |
|---|---|
| `&lt;&lt;&lt;1,1&gt;&gt;&gt;` 单 warp | `blockDim=1` 单 AIV/AIC |
| `%clock` register | `GetSystemCycle()` |
| OoO 隐藏延迟 → 需 dep chain | in-order，dep chain 仍有效但更直接 |
| ILP 拉吞吐 | 双 buffer / 多 LocalTensor 同时跑 |
| pointer chasing → cache 自动管理 | UB / L1 是显式 scratchpad，扫不同搬运路径（DataCopy/LoadData/Fixpipe） |
| wmma 隐式 tile | Mmad(M, N, K) 显式 |

### 9.3 局限与改进

- 主频用标称 1.8 GHz，实际可被 thermal throttling 影响；后续可在 `analyze.py` 里读 host event 标定真实频率
- M7 容量探测只到 declared 上限，没逼近真正物理界
- C5 受 L0A/L0B 64KB 限制，单维最多扫到 256
- V4 拐点法与 V5 的 ROT=1 依赖延迟均依赖硬件在无显式 barrier 时强制同 pipe RAW 串行；上卡若 cycles/op vs K/ROT 曲线无拐点或 ROT=1 不暴露延迟，需改显式 barrier 暴露延迟
- L1→L0 搬运用 `LoadData`（合法通路）；C5/M5 非方阵时 fractal 在 L0 的几何排布需上卡核对（只测 cycle，不影响 timing）

## 十、参考

- Accel-Sim GPU Microbenchmark 套件：accel-sim/accel-sim-framework
- H. Wong et al., "Demystifying GPU Microarchitecture through Microbenchmarking", ISPASS 2010
- Z. Jia et al., "Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking", arXiv:1804.06826, 2018
- Z. Jia et al., "Dissecting the NVidia Turing T4 GPU via Microbenchmarking", arXiv:1903.07486, 2019
- W. Sun et al., "Dissecting Tensor Cores via Microbenchmarks", IEEE TPDS 2023
- X. Mei and X. Chu, "Dissecting GPU Memory Hierarchy through Microbenchmarking", IEEE TPDS 2017
- S. Williams et al., "Roofline: An Insightful Visual Performance Model", CACM 2009
- 华为 Ascend C 编程指南（hiascend.com）

## 附录

- `ascend-mubench/` 完整源码与脚本（25 个 μbench 独立可运行，21 参数）
- `results/raw/` 原始测量 CSV（样本数依 bench 类型 32-256，见 §8.1）
- `results/figures/` 报告引用的全部图
- `results/summary.csv` + `results/params.json` 21 参数汇总
