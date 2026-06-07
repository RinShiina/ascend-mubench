#!/bin/bash
#CBATCH --job-name=ascend_ubench
#CBATCH --partition=cntrain          # 出真数据用cntrain是910B3 验证管道时换cninfer是310P3
#CBATCH --nodes=1
#CBATCH --ntasks-per-node=1
#CBATCH --cpus-per-task=8
#CBATCH --gres=npu:1                 # 申请一张昇腾NPU 不行试gres等于ascend冒号1
#CBATCH --time=01:30:00
#CBATCH --output=ubench_%j.out
#CBATCH --error=ubench_%j.err

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# ---------- CANN 环境 ----------
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${PYTHONPATH:-}"
# CANN 环境: 试多个路径, 都没有就靠作业 --get-user-env 已带进来的环境, 不硬退出
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null \
  || source /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash 2>/dev/null \
  || echo "[env] 未找到 CANN set_env 脚本 依赖作业环境里已有的 CANN 变量"

# ---------- SoC 目标 ----------
#   cntrain 出真数据 用 Ascend910B3 (默认)
#   cninfer 仅验证编译与管道 用 Ascend310P3 (310P 计数器不走表 数据会全 0 属正常)
export SOC_VERSION="${SOC_VERSION:-Ascend910B3}"
echo "=== [soc] SOC_VERSION=$SOC_VERSION ==="

# ---------- Python 依赖 ----------
echo "=== [py] 准备 Python 依赖 ==="
PYENV="$ROOT/.venv"
rm -rf "$PYENV"   # 清掉可能损坏的旧 venv
if python3 -m venv "$PYENV" 2>/dev/null && [ -f "$PYENV/bin/activate" ]; then
    source "$PYENV/bin/activate"
    python3 -m pip install --upgrade pip >/dev/null 2>&1 || true
    python3 -m pip install -r "$ROOT/requirements.txt" || echo "[py] WARN venv pip 失败"
else
    echo "[py] venv 不可用 退回 user 安装"
    python3 -m pip install --user -r "$ROOT/requirements.txt" || echo "[py] WARN user pip 失败"
fi
python3 -c "import numpy,pandas,seaborn,matplotlib,scipy; print('[py] deps OK')" \
    || echo "[py] WARN 依赖仍缺 analyze plot 会 ModuleNotFound 但 build run 的 CSV 仍会出"

# ---------- 编译 ----------
echo "=== [build] 编译 25 个 μbench ==="
if ! bash scripts/build.sh; then
    echo "=== [build] 失败 上面有 cmake 编译报错 终止"
    echo "=== UBench ABORTED build failed at $(date) ==="
    exit 1
fi

# ---------- 计时器探针 + 频率标定 (第一时间给判决, 并落 clock_calib.csv) ----------
# 先回读连续 raw cycle 判定本卡 GetSystemCycle 是否走表(cntrain 一上来就知道计时可不可用),
# 同时用墙钟标定实测 tick 频率写 results/raw/clock_calib.csv —— 一次跑就把校频原料带回,
# 即使文档 50MHz 不准, 事后也能用原始 cycle 反算, 不必再排一次队。310P 预期 FROZEN, 910B 预期 ADVANCES。
mkdir -p "$ROOT/results/raw"
PROBE="$ROOT/build/bin/ubench_timer_probe"
if [ -x "$PROBE" ]; then
    KLIB_DIR=$(find "$ROOT/build" -name "libmubench_kernels.so" -exec dirname {} \; 2>/dev/null | head -1)
    export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
    export LD_LIBRARY_PATH="${KLIB_DIR}:${ASCEND_HOME_PATH}/lib64:${LD_LIBRARY_PATH:-}"
    echo "=== [probe] 计时器走表自检 + 频率标定 ==="
    "$PROBE" "$ROOT/results/raw" || echo "[probe] 探针运行失败, 继续跑 bench"
fi

# ---------- 跑 bench ----------
echo "=== [run] 跑全部 bench 到 results/raw ==="
bash scripts/run_all.sh || echo "[run] 部分 bench 失败 详见 results/raw/*.log"

# ---------- 聚合 加 画图 ----------
echo "=== [analyze] 聚合到 results/summary.csv 加 params.json ==="
python3 scripts/analyze.py || echo "[analyze] 失败 多半 Python 依赖没装上"
echo "=== [plot] 出图到 results/figures ==="
python3 scripts/plot.py || echo "[plot] 失败 多半 Python 依赖没装上"

echo "=== UBench FINISHED at $(date) ==="
