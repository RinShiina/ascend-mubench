#!/bin/bash
#CBATCH --job-name=ascend_910b_check
#CBATCH --partition=cninfer
#CBATCH --nodes=1
#CBATCH --ntasks-per-node=1
#CBATCH --cpus-per-task=8
#CBATCH --gres=npu:1
#CBATCH --time=00:30:00
#CBATCH --output=check910b_%j.out
#CBATCH --error=check910b_%j.err
#
# 只编译 不运行 为 910B dav_c220 编全部 25 个含 cube
# 目的 在 cninfer 上提前确认 910B 能不能编过 免得排一天 cntrain 才发现编译错
# 编译只需 c220 头文件 在同一个 8.2.RC1 安装里 cninfer 也能访问 不需要 910B 真卡

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${PYTHONPATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null \
  || source /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash 2>/dev/null \
  || echo "[env] 用作业已有的 CANN 环境"

echo "=== 为 910B (dav_c220) 编全部 25 个 bench 含 cube 只编不跑 ==="
SOC_VERSION=Ascend910B3 bash scripts/build.sh
RC=$?
echo ""
if [ "$RC" -eq 0 ]; then
    echo "=== 成功 910B 全部编过 含 cube cntrain 那次不会再有编译错 只剩执行 ==="
    ls build/bin/ 2>/dev/null
else
    echo "=== 失败 910B 编译有错 把上面 error 贴回 这就在 cninfer 上修 不浪费 cntrain ==="
fi
echo "=== CHECK DONE at $(date) ==="
