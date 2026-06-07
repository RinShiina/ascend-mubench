#!/bin/bash
#CBATCH --job-name=ascend_timer_probe
#CBATCH --partition=cninfer          # 默认丢 cninfer 实测 310P 计时器; 想测 910B 就改 cntrain 并设 SOC_VERSION=Ascend910B3
#CBATCH --nodes=1
#CBATCH --ntasks-per-node=1
#CBATCH --cpus-per-task=8
#CBATCH --gres=npu:1
#CBATCH --time=00:20:00
#CBATCH --output=probe_%j.out
#CBATCH --error=probe_%j.err
#
# 只做一件事: 编出 ubench_timer_probe 并实跑, 回读连续 raw cycle 判定本卡 GetSystemCycle 是否走表。
# 用途: 实证"310P 数据全 0 = 计时器没接"而非测量逻辑 bug; 同一探针也内嵌在 run_mubench.sh 开头。

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${PYTHONPATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null \
  || source /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash 2>/dev/null \
  || echo "[env] 用作业已有的 CANN 环境"

# 默认测 310P; 测 910B 时提交前设 SOC_VERSION=Ascend910B3 且把 partition 改 cntrain
export SOC_VERSION="${SOC_VERSION:-Ascend310P3}"
echo "=== [probe] SOC_VERSION=$SOC_VERSION ==="

echo "=== [probe] 编译 (含 timer probe) ==="
if ! bash scripts/build.sh; then
    echo "=== [probe] 编译失败, 上面有报错 ==="
    exit 1
fi

PROBE="$ROOT/build/bin/ubench_timer_probe"
if [ ! -x "$PROBE" ]; then
    echo "=== [probe] 没找到 $PROBE, build 没产出探针 ==="
    exit 1
fi

# 运行时让可执行找到 kernel .so
KLIB_DIR=$(find "$ROOT/build" -name "libmubench_kernels.so" -exec dirname {} \; 2>/dev/null | head -1)
export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
export LD_LIBRARY_PATH="${KLIB_DIR}:${ASCEND_HOME_PATH}/lib64:${LD_LIBRARY_PATH:-}"

mkdir -p "$ROOT/results/raw"
echo "=== [probe] 实跑探针 (走表自检 + 频率标定) ==="
"$PROBE" "$ROOT/results/raw"
echo "=== PROBE DONE at $(date) ==="
