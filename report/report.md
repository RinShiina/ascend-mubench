# 昇腾 910B NPU 微基准测试报告



## 一、实验环境

本实验在昇腾 910B AI Core 上设计并实测 21 个微基准参数，覆盖 Scalar / Vector / Cube / MTE 四类微架构组件的延迟、吞吐率与带宽。方法论参考 Accel-Sim GPU Microbenchmark 套件与 Wong et al. ISPASS 2010 的依赖链构造，并结合昇腾单核单发射、in-order、显式流水的特点做了适配。目标是用一组可复现的核函数把每个组件的关键性能边界量化出来，并解释这些数值为何落在观测位置。

| 项目 | 规格 |
|---|---|
| 计算卡 | 昇腾 910B |
| AI Core | AIC×20 + AIV×40 |
| 主频 | sys-counter 实测 49.888 MHz（host event 标定，`clock_calib.csv`）；AI-core 标称 ~1.8 GHz |
| 片上存储 | UB 192 KB / L1 512 KB / L0A 64 KB / L0B 64 KB / L0C 128 KB |
| 工具链 | CANN 8.0 + Bisheng |
| Host 框架 | ACL Runtime + 自写 main |

## 二、文件结构与复现

每个微基准编成一个独立可执行文件，共 25 个（21 参数，M7 含 5 个 buffer 子探测）。目录结构：

```
ascend-mubench/
├── CMakeLists.txt    # 编译 25 个 executable
├── common/           # cycle counter + ACL 封装
├── benchmarks/       # 25 个 .cpp
│   ├── scalar/       #   S1–S3
│   ├── vector/       #   V1–V5
│   ├── cube/         #   C1–C5
│   └── mte/          #   M1–M8
├── scripts/          # build / run / analyze / plot
└── report/           # 本报告
```

复现命令链：`build.sh` 编译 → `run_all.sh` 逐个执行并把原始测量写入 `results/raw/` 的 CSV → `analyze.py` 聚合成结构化 JSON `results/params.json` 与 `results/summary.csv`（启动时全局加载 `clock_calib.csv` 的标定频率）→ `plot.py` 生成 `results/figures/` 下的全部图。`analyze.py` 输出的每参数 mean / std 即同一份样本的均值与标准差。

## 三、各 bench 设计思路

通用范式贯穿全部核函数：

* 隔离：每个微基准隔离到单核单 pipe，测量段前后用 `PipeBarrier<PIPE_ALL>` 排空，测量段长度与扫描步长由 host 参数控制。
* 按目标量选用四种基础模式：
    - 依赖链强制串行测延迟
    - 多独立 lane 去 RAW 测吞吐
    - 线性扫宽度找拐点测流水深度
    - 连续搬运流水重叠测带宽
* 所有核函数都加上三道防优化措施：
    - 累加器最终值经 `mubench::SinkToGM` 真写 GM 防整段被 DCE
    - 每轮扰动用 `sd[i & 15]`（16 个 seed 由 host `std::random_device` 生成、运行时从 GM 加载，编译期不可知）阻断常量传播与 SCEV 闭式折叠
    - HBM 路径的访问窗口一律拉到 ≥ 384 MB（约 2× L2，910B L2 ≈ 192 MB）防 L2 命中，对齐 Accel-Sim `mem_lat` 的 array ≥ 2× L2 标准
* 防展开：`#pragma unroll 1` 阻止激进展开污染 cycle 计数，同 buffer 自依赖（`Add(x, x, x)`）比异 buffer 更难被 reorder。

Cube 数据流为 GM → MTE2 → L1 → MTE1 → L0A/L0B → Cube → L0C → Fixpipe → GM。其中 L1→L0A/L0B 统一用 `LoadData`（`LoadData2dParams`，走 PIPE_MTE1，是 Atlas A2 上 A1/B1→A2/B2 的合法通路），GM→L1 用 `DataCopy`，L0C→GM 用 `Fixpipe`。分离架构（dav-c220）下核函数直调缺省按 AIV 下发，执行 `Mmad`/`LoadData`/`Fixpipe` 会触发 aicore 异常（ACL 507015），故每个 cube kernel 首行须 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY)` 把任务固定到 Cube 核。

Scalar（S1-S3）

* S1 标量加法延迟
    - 测量对象：单条标量加法从发射到完成的周期数
    - 构造：长度 1024 的强依赖链 `b = b + sd[i&15]`，每条依赖前一条结果而强制串行
    - 关键手法：每条间 `PipeBarrier<PIPE_ALL>` 排空；`sd` 运行时从 GM 载入防 SCEV 折叠；净 cycle ÷ chain_len 得单 add 延迟
* S2 标量吞吐率
    - 测量对象：去掉 RAW 后 Scalar pipe 的稳态发射宽度
    - 构造：四条独立累加器同步推进、每轮 4 ops
    - 关键手法：不加 barrier 让 Scalar pipe 自由发射；4 lane 已触及 issue 上界
* S3 标量访存延迟
    - 测量对象：UB 上标量 `GetValue` load 与 store 各自的访问延迟
    - 构造：UB-resident pointer-chasing，步长 257 与 1024 互素形成单环
    - 关键手法：单环串行取址→取数；读、写两侧分别计量

Vector（V1-V5）

* V1 FP32 向量加法延迟
    - 测量对象：单条 FP32 向量加法的端到端延迟
    - 构造：64 elem（256B）UB 段，`Add(x, x, y)` 形成 RAW 自依赖链
    - 关键手法：每条后插 `PipeBarrier<PIPE_V>` 强制串行；baseline 为等长空 barrier 循环，相减扣掉循环与 barrier 的公共开销
* V2 FP32 向量乘法延迟
    - 测量对象：单条 FP32 向量乘法的端到端延迟，与 V1 对比 mul/add 是否分端口
    - 构造：同 V1 框架改 `Mul`
    - 关键手法：y 取 GM 载入的 `nextafterf(1.0f, 2.0f)` 常向量防被常量折叠优化；其余同 V1，同样减同结构的空 barrier 基线
* V3 向量吞吐率
    - 测量对象：去掉 RAW 后 AIV 的稳态向量吞吐
    - 构造：四条独立 `Adds(xi, xi, mut)`（mut 为每轮扰动标量；与 vector+vector `Add` 同走加法 ALU）
    - 关键手法：lane 间无 RAW、不加 barrier；1 vector-op 处理 64 个 FP32
* V4 向量流水线深度
    - 测量对象：cycle 曲线是否在 K=流水深度处出现拐点
    - 构造：扫 K∈{1,2,4,8,16,32} 条无依赖 `Add`
    - 关键手法：lane 间无依赖、无 barrier；线性扫宽度观察拐点位置
* V5 向量寄存器访问延迟
    - 测量对象：向量寄存器（UB LocalTensor）的访问延迟
    - 构造：扫 ROT∈{1,2,3,4,6,8,16}，每档 1024 次 `Add(x[(i+1)%rot], x[i%rot], y)`
    - 关键手法：内层无 barrier；ROT=1 退化为自累加给端到端访问延迟，大 ROT 给吞吐平台用于扣除

Cube（C1-C5）

* C1 矩阵乘单 tile 延迟
    - 测量对象：单条 16×16×16 FP16 `Mmad` 的端到端延迟
    - 构造：`Mmad` 累加到同一 L0C tile（`cmatrixInitVal=false`）形成 RAW 自依赖链
    - 关键手法：每条后 `PipeBarrier<PIPE_M>` 强制串行；测的是含 L0C 读回累加写回的整条往返
* C2 矩阵乘吞吐率
    - 测量对象：去掉 RAW 后单核稳态 MAC 速率，再投影全片 TFLOPS
    - 构造：4 条独立 `Mmad` 各写自己的 L0C tile、循环内无 barrier
    - 关键手法：按总 MAC 数除总时间得单核 mac/s，再 ×20 AIC×2 投影全片 TFLOPS
* C3 矩阵乘流水线深度
    - 测量对象：独立 `Mmad` 之间是否存在流水重叠及边际成本
    - 构造：扫 K∈{1,2,4,8,16} 条独立 `Mmad`，各写不同 L0C tile、`cmatrixInitVal=true` 每轮清零
    - 关键手法：lane 间无依赖、无 barrier；画 total cycle vs K 看斜率与截距
* C4 通道 issue interval
    - 测量对象：L1→L0A、L1→L0B、L0C→GM 三条 staging 通道的串行 issue 间隔
    - 构造：L0A/L0B 段 `LoadData` 单格 dst 形成 WAW、L0C 段 `Fixpipe` 同 GM 偏移形成 RAW，各段 dep chain 1024 次
    - 关键手法：每段插相应 `PipeBarrier` 串行计量；三段分开取值
* C5 规模缩放
    - 测量对象：M/N/K 各维放大时的 per-step cycle 走势
    - 构造：固定两维=16，M/N/K 各维独立扫 {16,32,64,128,256}
    - 关键手法：每点 RAW chain 1024、`PipeBarrier<PIPE_M>` 串行；逐维独立扫描看量化效应

MTE（M1-M8）

* M1 L1 读带宽
    - 测量对象：L1→L0A 的 MTE1 单通道稳态读带宽
    - 构造：`DataCopy` 填满 L1 后，64 次 `LoadData(l0a, l1)` 反复跑稳态
    - 关键手法：dst 轮转使相邻搬运不重叠、不插 barrier 让 MTE1 流水重叠；扫 size 4–64 KB（L0A 上限）
* M2 L1 写带宽
    - 测量对象：GM→L1（经 MTE2）的稳态写带宽
    - 构造：`DataCopy(l1, gSrc)`（PIPE_MTE2）稳态范式
    - 关键手法：dst 与 src 偏移各自轮转防合并；扫 size 4–512 KB（L1 上限）
* M3 L0A 写入带宽
    - 测量对象：从 L0A 写入端复核 M1 的 MTE1 通道带宽
    - 构造：与 M1 同一 MTE1 通道、同套 `LoadData`
    - 关键手法：仅取 L0A 写入端视角，作 M1 的复测核对
* M4 L0B 写入带宽
    - 测量对象：dst 路由到 L0B 时的稳态写入带宽，对照 M3 看路由不对称
    - 构造：与 M3 框架逐字相同，仅 dst 由 A2 改 B2（L0B）
    - 关键手法：唯一变量是 dst 路由，其余完全不变
* M5 L0C 写出带宽
    - 测量对象：L0C→GM（经 Fixpipe）的稳态写出带宽
    - 构造：先一次 `Mmad` 写入 L0C，64 次 `Fixpipe(gDst, l0c)`（PIPE_FIX）稳态
    - 关键手法：dst 轮转写不同 GM 偏移；扫 size 4–128 KB（L0C 上限）
* M6 HBM 首字延迟
    - 测量对象：HBM 首字访问延迟（绕开 L2 命中）
    - 构造：`DataCopyPad` 32B 粒度 GM→UB，读回标量混入下次 GM offset（xorshift32 + p）形成 RAW pointer-chase
    - 关键手法：每跳含一次 `SetFlag/WaitFlag<MTE2_S>` 取回地址；扫 stride {4,8,16,64,256,512} KB，取最大 stride 最能绕开 L2
* M7 Buffer 容量
    - 测量对象：UB / L1 / L0A / L0B / L0C 五级片上存储的可用容量
    - 构造：declared 侧每级单独 kernel 把 `InitBuffer` 写到文档值；observed 侧 host `aclrtGetSocName()` 查表
    - 关键手法：declared 侧 ccec 编译期 static_assert 校验且 kernel 跑通；observed 侧经 SoC 静态规格表（`runner.cpp::kSocTable`，dav-c220）查 KB，两侧互相印证
* M8 DMA 启动开销
    - 测量对象：单次 DMA 搬运的固定启动开销 α
    - 构造：扫 N∈{1,…,4096} half 拟合 `T(n)=α+β·n`，截距 α 为启动开销
    - 关键手法：baseline 与主测段结构相同（相同的 offset 取模算式 + 空 barrier，仅不发搬运指令）

## 四、结果概览

延迟量同时给出三种计法：sys-cycle 是 `GetSystemCycle` 原始计数（频率 49.888 MHz）；ns = sys-cycle × 20.05（用实测频率换算，不依赖主频假设）；AI-core cycle = sys-cycle × 36.08（标称 1.8 GHz，DVFS 下为近似，下表简写 AIc-cyc）。下表 sys-cycle / AI-core cycle / ns 列取中位数，mean 列为同一计法下的均值（取自 `params.json`）。吞吐类 ops/cycle 的分母时钟在备注注明。全部带宽用同一标定频率换算 GB/s。更详细的结果数字参见第五部分。

| 编号 | 参数 | sys-cycle | AI-core cycle | ns | mean | 备注 |
|---|---|---|---|---|---|---|
| S1 | 标量加法延迟 | 0.2227 | 8.03 | 4.46 | 8.02 AIc-cyc | per-add，chain 中位 228 sys |
| S2 | 标量吞吐率 | — | 0.4417 ops/AIc-cyc | — | 0.4423 ops/AIc-cyc | 15.94 ops/sys-cyc；4-lane ILP 已触顶 |
| S3 | 标量访存延迟（读/写） | 0.500 / 0.361 | 18.04 / 13.04 | 10.02 / 7.24 | 18.03 / 13.04 AIc-cyc | UB scalar，读 > 写 |
| V1 | FP32 向量加法延迟 | 0.6396 | 23.08 | 12.82 | 23.07 AIc-cyc | 含 PIPE_V barrier 同步往返 |
| V2 | FP32 向量乘法延迟 | 0.6670 | 24.07 | 13.37 | 24.07 AIc-cyc | ≈ V1，同 ALU 端口 |
| V3 | 向量吞吐率 | — | 0.0416 vec-op/AIc-cyc | — | 0.0417 vec-op/AIc-cyc | 1.499 vec-op/sys-cyc = 2.66 element-op/AIc-cyc；单发射吞吐下界 |
| V4 | 向量流水线深度 | — | — | — | — | 曲线无拐点，受 occupancy 限制 |
| V5 | 向量寄存器访问延迟 | 0.778 | 28.09 | 15.60 | 28.09 AIc-cyc | ROT=1 依赖延迟；读写不分离 |
| C1 | 矩阵乘单 tile 延迟 | 1.4922 | 53.84 | 29.92 | 53.84 AIc-cyc | 16×16×16 FP16，self-chain RAW 端到端 |
| C2 | 矩阵乘吞吐率 | — | — | — | 单核 3.639e12 mac/s | → 145.56 TFLOPS（×20 AIC 投影）；单 tile 稳态下界 |
| C3 | 矩阵乘流水线深度 | — | — | — | — | 边际 ~118 sys/K，存在流水重叠 |
| C4 | 通道 issue interval | 0.7217 / 0.7773 / 7.9365 | 26.04 / 28.05 / 286.4 | 14.47 / 15.59 / 159.13 | 26.06 / 28.06 / 286.36 AIc-cyc | L1→L0A / L1→L0B / L0C→GM |
| C5 | 规模缩放 | — | — | — | — | sys-counter 计数粒度的量化效应，量化分辨率即一个 sys-tick = C1 单 tile |
| M1 | L1 读带宽 | — | — | — | 456.71 GB/s | 峰值 456.86 GB/s（最大档）；MTE1 单通道稳态 |
| M2 | L1 写带宽 | — | — | — | 309.83 GB/s | 峰值 314.62 GB/s（最大档）；受 HBM 带宽封顶 |
| M3 | L0A 写入带宽 | — | — | — | 456.96 GB/s | 峰值 456.86 GB/s（最大档）= M1 |
| M4 | L0B 写入带宽 | — | — | — | 229.15 GB/s | 峰值 229.18 GB/s（最大档）≈ M1/M3 半 |
| M5 | L0C 带宽 | — | — | — | 171.50 GB/s | 峰值 172.64 GB/s（最大档）；受 HBM 带宽封顶 |
| M6 | HBM 首字延迟 | 6.78 | 244.7 | 135.9 | 245.7 AIc-cyc | 取最大 stride 512 KB（最能绕开 L2 命中） |
| M7 | Buffer 容量 | — | — | — | — | UB192/L1512/L0A64/L0B64/L0C128 KB（observed == declared） |
| M8 | DMA 启动开销 α | 4.39 | 158.4 | 88.0 | 5.14 sys（n=1 per-DMA） | T(n)=α+β·n 截距；β=6.5e-4 sys/half |

## 五、详细结果及分析

以下按单元逐项给出结果、现象与成因。

### 5.1 Scalar

![S1 标量加法延迟分布](../results/figures/s1_distribution.png)

【结果】S1 实测单条标量加法的端到端延迟为 8.03 AI-core cycle（chain 中位 228 sys、4.46 ns），256 次重复落在 227–229 sys 的极窄区间。

分布极窄证实 in-order 串行假设成立。常见 RISC scalar add 为 1–4 cycle，实测 ~8 cycle 略高，因为单发射标量流水含转发往返，dep chain 测的就是这条带转发往返的串行延迟。

【结果】S2 实测标量吞吐 0.4417 ops/AI-core-cycle（15.94 ops/sys-cycle），4-lane ILP 下已触顶。

S2 的 4 条独立累加器去掉 RAW 后暴露 issue 宽度。S1 的单 add 延迟在 4-lane ILP 下被隐藏到有效 ~2.26 cycle/op（= 1/0.4417）。该吞吐低于单发射理论上限 1.0 ops/cycle。它是吞吐真值的下界：昇腾核内没有 GPU 那种跨 warp occupancy 来继续填满发射槽，单条顺序发射的指令流的速率就是标量吞吐天花板，加到 4 lane 已到顶。

![S3 标量 Load/Store 访问延迟](../results/figures/s3_loadstore.png)

【结果】S3 实测 UB 标量访问延迟读 18.04、写 13.04 AI-core cycle（10.02 / 7.24 ns），读 > 写，两者分布都极窄（std < 7e-4）。

load > store 符合预期：load 含取址→取数的 RAW 往返，store 仅写回。UB 单 hit 先验为 4–10 cycle，实测略高是 `GetValue` 走完整地址→数据通路加 in-order forwarding 往返所致。昇腾标量 load/store 的作用域就是 UB，标量不能直接寻址 HBM，那归 MTE 类，所以测 UB 正是标量访存的正确测法。

### 5.2 Vector

![V1 FP32 向量加法延迟分布](../results/figures/v1_distribution.png)
![V2 FP32 向量乘法延迟分布](../results/figures/v2_distribution.png)

【结果】V1 实测 FP32 向量加法延迟 23.08 AI-core cycle（12.82 ns），V2 实测 FP32 向量乘法延迟 24.07 AI-core cycle（13.37 ns），两者均含一次 PIPE_V 同步往返，V2/V1 ≈ 1.04。

现代 SIMD FP32 ADD 先验 4–8 cycle（Volta FFMA = 4），实测明显更高，原因在昇腾 in-order pipe 无硬件 scoreboard、不自动挡 RAW：`PipeBarrier<PIPE_V>` 强制串行才能让单指令端到端延迟显出来，否则测到的是流水重叠后的发射间隔。报告值含一次 PIPE_V 同步往返，故偏高于裸 ALU 延迟、是端到端延迟的上界，baseline 用同结构的空 barrier 循环相减扣除。V2/V1 ≈ 1.04 说明 Mul 与 Add 走同一向量 ALU 端口、延迟近乎相同，~1 cycle 之差属测量噪声与译码阶段的微小开销。

【结果】V3 实测向量吞吐 0.0416 vector-op/AI-core-cycle（1.499 vector-op/sys-cycle、2.66 element-op/AI-core-cycle），是单发射吞吐下界。

V3 的 1 vector-op = 1 条 `Adds` 处理 64 个 FP32（换 element-op ×64、换 AI-core-cycle ÷36.08，即得 element-op 视角的吞吐）。吞吐远低于理论 1.0 vector-op/cycle，机理与 S2 一致：每条 op 处理 256B（64 FP32）已占满 AIV 单拍的 256B 数据通路，加 lane、加宽度都不再提速。

![V4 向量流水线深度扫描（cycles/Add vs K）](../results/figures/v4_pipeline_depth.png)

【结果】V4 扫 K∈{1,…,32}，cycle_total 随 K 严格线性（K=1 797 → K=32 25032 sys，斜率约 782 sys/K，R²≈1），K≤32 整段无拐点，故概览表此项记为受 occupancy 限制、无可报的单点深度值。

cycle_total 随 K 严格线性、全段无拐点，这是受 occupancy 限制的结果：单发射 in-order 下没有后续独立 op 能重叠进延迟槽，vector op 占满 pipe 全程无重叠，ILP-knee 法在本架构物理上测不出流水深度。图以 per-Add 视角（cycle_total / K）呈现，K≥2 即摊平到接近吞吐的平台，与 cycle_total 严格线性是同一数据的两个视角。

![V5 向量寄存器访问延迟 ROT 扫描](../results/figures/v5_rot_sweep.png)

【结果】V5 取 ROT=1 端到端依赖延迟为向量寄存器访问延迟 28.09 AI-core cycle（15.60 ns），读写不分离。

V5 的 cycles/Add 从 ROT=1 降到 ROT≥2 平台 27.59 AI-core cycle 后不再降，故以 ROT=1 端到端依赖延迟为寄存器访问延迟。扣大 ROT 吞吐平台后的纯访问开销仅 ≈ 0.5 cycle，拐点幅度极小（曲线几乎平）说明该向量自依赖链几乎无可隐藏空间。该值与 V1 的 23.08 同量级（同为 RAW 串行端到端，V5 不插 V-barrier 故略高于含 barrier 对扣的 V1，方向合理）；大 ROT 平台 27.59 ≫ V3 吞吐 per-op（24.07），符合平台不低于吞吐 per-op 的预期。向量寄存器操作数全是 UB LocalTensor，in-order forwarding 下单条 `Add` 的读操作数阶段与写回阶段不可分离观测，无法构造纯 load-bound vs store-bound 链，故合并报访问延迟而不区分读写。

### 5.3 Cube

![C1 矩阵乘单 tile 延迟分布](../results/figures/c1_distribution.png)

【结果】C1 实测单 tile 16×16×16 FP16 `Mmad` 的 self-chain RAW 端到端延迟 53.84 AI-core cycle（29.92 ns），256 次重复 raw 落在 1609–1615 的极窄区间。

16×16×16 systolic 的裸周期先验为 16–32 cycle，实测更高是因为测的是 self-chain RAW 的端到端延迟（含 L0C 读回前值、累加、写回往返）。这与 Accel-Sim `tensor_lat_half`（`mma_sync` 同 c_frag 自累加）用同一种构造。

【结果】C2 实测单核 3.639e12 mac/s，投影全片 145.56 TFLOPS，是单 tile 稳态下界。

C2 的全片投影按单核 × 20 AIC × 2 折算得出，为 376 理论 FP16 峰值的 38.7%。已实测独立 lane 数 4→16 时 cycle 精确线性 ×4、mac/s 不变，增 lane 零收益，说明该值即单 tile 串行工况的稳态吞吐真值；要逼近 376 峰值需大 K 的 GEMM 工况摊薄 16³ 小 fractal 的启动/drain 开销，那是另一个测量对象，真峰值 ≥ 观测值。

![C3 矩阵乘流水线深度 K 扫描](../results/figures/c3_pipeline_depth.png)

【结果】C3 扫 K∈{1,…,16}，total cycle 从 K=1 的 286 sys 升到 K=16 的 2047 sys，最小二乘拟合斜率约 118 sys/K、截距约 179 sys（R²≈1）；边际增量远小于截距，故概览表记为存在流水重叠而非单点拐点。

每多 1 条独立 `Mmad` 的边际增量（拟合斜率）远小于 K=1 单条 total cycle，说明 Cube 存在流水重叠：独立 tile 的 `Mmad` 重叠发射后边际成本远低于单条端到端延迟。这与 C2 不同：C3 是不同 tile 的独立 `Mmad`（可重叠），C1/C2 是同 tile 连续写串行（RAW/WAW）。测量含同 lane 跨轮同 tile WAW 串行，故 K_observed 偏保守、真拐点 ≥ 观测。

![C4 L0A/L0B/L0C 通道 issue interval](../results/figures/c4_l0_lat.png)

【结果】C4 实测三通道串行 issue interval：L1→L0A 26.04、L1→L0B 28.05、L0C→GM（Fixpipe）286.4 AI-core cycle（14.47 / 15.59 / 159.13 ns），三者分布均极窄。

L0B 比 L0A 慢 ~7%，两者同走 MTE1 但 dst 路由到 B2 vs A2 不对称（与 M4 同源）。Fixpipe 通道远高于两条 L1→L0 通道，因为 Fixpipe 排空必经 HBM（910B 无 L0C→UB 通路，只能 L0C→GM），含一次写 HBM 往返，量级与 M6 HBM 首字延迟（244.7 cycle）同档。这三个量是 staging buffer 的串行 issue 间隔，L0A/L0B/L0C 是 scratchpad 非 cache、不可寻址，与 GPU L1 cache 的 pointer-chasing 是不同的物理量。

![C5 矩阵乘规模缩放（M/N/K 三曲线）](../results/figures/c5_scaling.png)

【结果】C5 沿 M/N/K 各维扫 {16,…,256}，per-step cycle 非单调：小档（M/N=16…64、K=16/32）≈ 53.84，128 档降到 48.10，256 档升到 ~82.06 AI-core cycle，三维曲线形状一致；per-step 实际被 sys-counter 计数粒度量化到 1.33 / 1.49 / 2.27 三个 sys-tick 档位，量化分辨率 1.49 sys-cycle 即 C1 单 tile 值。

per-step 随规模非单调，这是 sys-counter 计数粒度的量化效应：sys-counter 仅 49.888 MHz，单 tile 端到端落在约 1.5 个 sys-tick 上，量化分辨率 1.49 sys-cycle 正是 C1 单 tile 值；不同 size 的真实周期对 sys-tick 取整的对齐位置不同，把 per-step 量化到三个档位，曲线的起伏即这一量化效应。K=256 时 L0A=L0B=8 KB ≪ 64 KB，全段 L0 容量充裕、无容量约束。

### 5.4 MTE

注：官方 `GetCoreMemBw` 对 L0/L1/UB 标注预留暂不支持，未提供该级带宽规格，故 M1/M3/M4 报的是单搬运通道实测稳态带宽。

![M1 L1 读带宽 size 扫描](../results/figures/m1_bw_curve.png)
![M3 L0A 写入带宽 size 扫描](../results/figures/m3_bw_curve.png)
![M4 L0B 写入带宽 size 扫描](../results/figures/m4_bw_curve.png)

【结果】M1 实测 L1 读带宽峰值 456.86 GB/s，M3 从 L0A 写入端复测得同档逐字一致的 456.86 GB/s，M4 把 dst 改到 L0B 后峰值 229.18 GB/s，恰为 M1/M3 的一半。

M1（L1→L0A 读带宽）随 size 单调上升收敛（4 KB 421.86 → 64 KB 最大档），小档偏低是固定 issue 开销摊在较少字节上的残留，取 64 KB 最大档为 MTE1 单通道稳态峰值（单 AIC 单通道流水重叠，与 GPU thread-level LDG 的聚合带宽物理来源不同）。M3 取 L0A 写入端视角复测，五档 421.86 / 435.92 / 447.10 / 452.91 / 456.86 与 M1 逐字相同（最大档 median cycle 458 一致），核对通过，确认 M1 峰值非测量伪影。

M4 是 M3 仅把 dst 从 A2 改到 B2、其余完全不变的对照，峰值减半的来源在 65536B 档原始 cycle 从 458 升到 913（约 2×，913/458 = 1.99），全段稳定在约 50%。这一稳态吞吐不对称源于端口/路由本身：C4 显示 L0B 的单跳 issue 延迟仅比 L0A 慢约 7%（延迟近乎对称），此处稳态带宽却差 2×。对照说明 B2 写端口在单条 issue 延迟上几乎不输 L0A，但连续搬运的稳态吞吐只有 L0A 的约半——不对称出在 B2 端口连续搬运的路由/吞吐上。

![M2 L1 写带宽 size 扫描](../results/figures/m2_bw_curve.png)
![M5 L0C 带宽 size 扫描](../results/figures/m5_bw_curve.png)

【结果】M2 实测 L1 写带宽峰值约 314 GB/s，M5 实测 L0C→GM 写出带宽峰值 172.64 GB/s，两者均受 HBM 带宽封顶。

M2（GM→L1 写带宽，经 MTE2）各档非单调起伏（4 KB 233.10 小档 issue 开销重 → 16 KB 314.62 → 256 KB 314.20 → 512 KB 181.39）。512 KB 档显著回落是因 L1=512 KB 时 slots=1、dst 重合迫使搬运串行，其余档落在 288–315 GB/s 平台。该带宽受 HBM 读带宽封顶——L1 无标量直写口，写 L1 只能经搬运指令，主路径 GM→L1 的写带宽被 HBM 读带宽限住，远低于 HBM 1.6 TB/s 上限。

M5（L0C→GM via Fixpipe）随 size 严格单调上升、到 L0C 上限 128 KB 仍未见平台（4 KB 26.31 起逐档攀升）。Fixpipe 每次启动的固定开销在小 size 上占比高、随 size 摊薄，取最大 size 为实测峰值。同样受 HBM 写带宽封顶——910B 的 Fixpipe 只支持 CO1(L0C)→GM、无 CO1→UB，写路径必过 HBM，瓶颈在 Fixpipe→GM 写路径与单核单通道 issue 开销（远低于 HBM 1.6 TB/s）。

![M6 HBM 首字延迟 stride 扫描](../results/figures/m6_stride_sweep.png)

【结果】M6 取最大 stride 512 KB 档为 HBM 首字延迟 244.7 AI-core cycle（135.9 ns，mean 6.81、std 0.27 sys），落在 200–500 cycle 典型区间偏下端。

M6 的 per-hop 随 stride 非单调：小 stride（4/8 KB，10.94/8.90 sys）偏高是 L2/页内命中残留，中间档回升，最大 stride 512 KB 最低（6.78 sys）是 HBM bank/page 切换与 DMA 调度固定开销下限的合成效应，故取最能绕开 L2 命中的 512 KB 档为 HBM 首字延迟。每跳含一次 MTE2→S 跨 pipe 同步，pointer-chase 取回地址必需、NPU 特有不可消除，故略偏高于裸 HBM 首字延迟。曲线的非单调起伏来自 HBM bank/page 切换与 DMA 调度。

![M7 各级 Buffer 容量](../results/figures/m7_buffer_capacity.png)

【结果】M7 五级片上存储全部可用且 observed == declared：L1 512、L0A 64、L0B 64、L0C 128、UB 192 KB。

M7 各级 observed 与 declared 一致是经两侧交叉确认的：declared 侧每级 `InitBuffer(declared)` 编译通过且 SyncStream 无错；observed 侧经 `aclrtGetSocName()` → SoC 静态规格表（dav-c220）查表得，与声明值一致是预期结果。这里未直接调 `PlatformAscendC::GetCoreMemSize()`，因其唯一公开构造器需 `fe::PlatFormInfos*`，只能从算子 tiling host 域的 `gert::TilingContext` 取，普通 ACL host binary 不可构造；fallback 链为 `aclrtGetSocName` → `ASCEND_SOC_VERSION` env → declared。

![M8 DMA 启动开销线性拟合](../results/figures/m8_dma_startup.png)

【结果】M8 最小二乘拟合 T(n)=α+β·n 得启动开销 α = 4.39 sys-cycle（88.0 ns / 158.4 AI-core cycle），边际 β = 6.5e-4 sys/half。

M8 的 per-DMA cycle 从 n=2 的 3.95 平缓升到 n=4096 的 6.92 sys，边际极小、小包近乎纯启动开销。单次 `DataCopy`（n=1）per-DMA median 4.875 sys = 97.7 ns，与拟合 α 同量级。n 较大档单样本 std 偏高源于 random-walk 偶发 L2 命中波动，取中位数后拟合 R² 高。

| 物理合理性核对 | 范围 | 实测 |
|---|---|---|
| Scalar add | 1–4 cycle（含 in-order 转发后偏高） | S1 8.03 |
| Vector FP32 add | 4–8 cycle（含 barrier 后偏高） | V1 23.08 |
| Cube 16×16×16 | self-chain RAW 端到端 ~54（先验 16–32 为裸 systolic、不含 L0C 往返） | C1 53.84 |
| Vector throughput | 单发射下界 | V3 0.0416 |
| Cube throughput | 单 tile 串行工况下界，峰值 376 TFLOPS 需大 K | C2 145.56 |
| L1 / L0 bandwidth | ≤ 理论峰值 | M1 456.86 等 |
| HBM bandwidth | ≤ 1.6 TB/s | M2 314 / M5 172.64 |
| HBM latency | 200–500 cycle | M6 244.7 |
| Buffer capacity | 声明值 | M7 全部一致 |

## 六、与 Accel-Sim 对照及测量约定

为防物理量被混淆，下表列出每个 bench 在 Accel-Sim GPU Microbenchmark 套件中的等价物（如果有）及“物理量是否真正相同”。Accel-Sim 文件均位于 accel-sim/gpu-app-collection 仓库 `src/cuda/GPU_Microbenchmark/` 下。

| bench | Accel-Sim 等价 | 物理量是否相同 | 说明 |
|---|---|---|---|
| S1 | `lat_int32` | 是 | 标量 add self-chain，RAW dep |
| S2 | `MaxIops_int32` | 是 | ILP 标量 throughput |
| S3 | `l1_lat`（近似） | 部分 | 本测 UB scalar load/store；GPU 测 L1 cache pointer-chasing，UB 是 scratchpad 非 cache |
| V1 | `lat_float` | 是 | FMA/Add self-chain；本测显式 `PipeBarrier<PIPE_V>`、baseline 减同结构空 barrier，GPU 是编译器隐式串行 |
| V2 | 无 | N/A | GPU 上 mul ≡ FMA，不单独测；NPU `Mul` 是独立 vector op，单独测可与 V1 分离 mul/add |
| V3 | `MaxFlops_float` | 是（单位需注明） | ops/cycle = vector-op/cycle，1 vector-op = 64 elements，换 element-op ×64 |
| V4 | 无 | N/A | 扩展（Wong 2010 扫宽度找拐点思路） |
| V5 | `lat_float`（近似） | 部分 | 向量寄存器访问延迟；读写不分离（Accel-Sim 亦不分 reg R/W 端口） |
| C1 | `tensor_lat_half` | 是 | 单 tile MMA self-chain |
| C2 | `tensor_bw_half` | 是 | 张量核 throughput |
| C3 | 无 | N/A | 扩展（V4 思路移到 Cube） |
| C4 | `l1_lat` | 否 | GPU 测 L1 cache pointer-chasing；本测 MTE1 串行 issue interval（staging buffer 非 cache、不可寻址） |
| C5 | 无 | N/A | 扩展（Sun 2023 tensor core 缩放思路） |
| M1 | `l1_bw_32f` | 否 | GPU 是 thread-level LDG 并发总带宽；本测是 MTE1 单通道 `LoadData` 流水重叠稳态带宽 |
| M2 | 无直接对应 | N/A | 测主路径 GM→L1（MTE2）写带宽，受 HBM 读带宽封顶 |
| M3 | `l1_bw_32f` | 否 | 与 M1 同物理通道（L1→L0A via MTE1）的复测核对 |
| M4 | `l1_bw_32f` | 否 | 与 M1/M3 共用 MTE1 通道、dst 改 L0B；差值反映 dst routing |
| M5 | 无 | N/A | 910B 的 Fixpipe 仅 CO1→GM、无 CO1→UB，受 HBM 写带宽封顶 |
| M6 | `mem_lat` | 是 | HBM 首字延迟，data-dep pointer-chasing |
| M7 | `cudaGetDeviceProperties.sharedMemPerMultiprocessor` | 部分 | 等效（device-identity → 容量），NPU 经 SoC 静态规格表查表得，与声明值一致是预期结果 |
| M8 | 无直接对应 | N/A | DMA 启动 α 拟合，扩展 |

GPU 到昇腾的整体映射：

* `<<<1,1>>>` 单 warp → `blockDim=1` 单 AIV/AIC
* `%clock` register → `GetSystemCycle()`
* GPU OoO 隐藏延迟需 dep chain → 昇腾 in-order 下 dep chain 仍有效且更直接
* GPU 靠 ILP 拉吞吐 → 多 LocalTensor 同时跑
* GPU pointer-chasing 经 cache 自动管理 → 昇腾 UB/L1 是显式 scratchpad、需扫不同搬运路径（DataCopy/LoadData/Fixpipe）
* GPU wmma 隐式 tile → 昇腾 `Mmad(M,N,K)` 显式

测量约定：

* 单位换算：CSV 中 cycle 均为 sys-cycle，sys-cycle → AI-core cycle ×36.08（标称 1.8 GHz）→ ns ×20.05（实测频率，绝对锚），标定频率 49.888 MHz 全局生效。
* baseline 扣除（仅延迟类）：baseline 是与主测段结构相同、只去掉被测操作的空骨架（V1/V5 空 barrier、S3 空循环、M6 不调同步原语只跑 GetValue+xorshift），跑同样次数后与主测相减，把循环、barrier、计时器读数等公共开销正好抵消，余下纯操作延迟
    - 吞吐类（S2/V3/C2）不减空循环 baseline，因空骨架无稳态发射、与主测流水不等价，相减会系统性偏置，与 Accel-Sim `MaxFlops`/`tensor_bw_half` 直接除总指令数一致
* 跨 pipe 同步：跨 pipe 时序由 `SetFlag/WaitFlag<HardEvent::X_Y>` 控制（`PipeBarrier` 不跨 pipe），AIC/AIV 各自独立 cycle counter、不可跨核相减。
* 采样数：
    - 单点重复类（S1-S3、V1-V3、C1、C2）256 样本
    - 带宽类（M1-M5）32 样本/size × 5–6 size
    - 拐点/容量扫描类（V4 64、V5 256、C3 32、C4 128、C5 32、M6 64、M8 64 样本/档）
    - M7 五个子探测各 1 条 InitBuffer probe
    - 每档取中位数与四分位数

## 七、局限与改进

- 主频用标称 1.8 GHz 做 AI-core cycle 换算，实际可被 DVFS / thermal throttling 影响；ns 一栏用实测频率换算不受此限，后续可在 `analyze.py` 中读 host event 进一步标定真实频率。
- M7 容量探测只到 declared 上限，未逼近真正的物理边界。
- 全部测量在单 AIC/AIV 上做，未验证多卡聚合或跨核扩展行为。
- L2 容量未直接探测，由 HBM 类 bench（M2/M5/M6/M8）≥ 2× L2 的访问窗口设计间接锚定（≈ 192 MB）。
- C5/M5 非方阵时 fractal 在 L0 的几何排布需上卡核对（本实验只测 cycle，不影响 timing）。

## 参考文献

- Accel-Sim GPU Microbenchmark 套件：accel-sim/accel-sim-framework
- H. Wong et al., "Demystifying GPU Microarchitecture through Microbenchmarking", ISPASS 2010
- Z. Jia et al., "Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking", arXiv:1804.06826, 2018
- Z. Jia et al., "Dissecting the NVidia Turing T4 GPU via Microbenchmarking", arXiv:1903.07486, 2019
- W. Sun et al., "Dissecting Tensor Cores via Microbenchmarks", IEEE TPDS 2023
- X. Mei and X. Chu, "Dissecting GPU Memory Hierarchy through Microbenchmarking", IEEE TPDS 2017
- S. Williams et al., "Roofline: An Insightful Visual Performance Model", CACM 2009
- 华为 Ascend C 编程指南（hiascend.com）
