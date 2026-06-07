#!/usr/bin/env bash
# 编译 25 个 μbench (KernelLaunch 直调, 用 CANN 自带 ascendc_library)
#
# 用法:
#   bash scripts/build.sh                          # 默认 SOC=Ascend910B3 (cntrain 卡)
#   SOC_VERSION=Ascend310P3 bash scripts/build.sh  # 在 cninfer(310P) 上验证编译/管道
#
# 前置: 已 source CANN set_env.sh (设好 ASCEND_HOME_PATH)

set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/build"

if [ -z "$ASCEND_HOME_PATH" ]; then
    if [ -d /usr/local/Ascend/ascend-toolkit/latest ]; then
        export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
        echo "[build] 默认 ASCEND_HOME_PATH=$ASCEND_HOME_PATH"
    else
        echo "[build] ERROR: ASCEND_HOME_PATH 未设, 先 source set_env.sh"; exit 1
    fi
fi

SOC_VERSION="${SOC_VERSION:-Ascend910B3}"   # 真机 cntrain=910B3; 310P 验证管道用 Ascend310P3
RUN_MODE="${RUN_MODE:-npu}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 8)}"

echo "[build] SOC_VERSION=$SOC_VERSION  RUN_MODE=$RUN_MODE  CANN=$ASCEND_HOME_PATH"
rm -rf "$BUILD"
cmake -B "$BUILD" -S "$ROOT" \
    -DRUN_MODE="$RUN_MODE" \
    -DSOC_VERSION="$SOC_VERSION" \
    -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH" \
    -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD" -j "$JOBS"

echo "[build] OK → $BUILD/bin/ubench_*"
ls -1 "$BUILD/bin/" 2>/dev/null | head -30
echo "[build] kernel .so:"; find "$BUILD" -name "libmubench_kernels.so" 2>/dev/null
