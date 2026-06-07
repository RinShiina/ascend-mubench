#!/usr/bin/env bash
# 顺序跑全部 μbench, 输出 CSV 到 results/raw/
# 用法: bash scripts/run_all.sh [outDir]
#
# 注: M7 拆成 5 个独立可执行 (UB→AIV, L1/L0A/L0B/L0C→AIC),
#     每个写一份单行 CSV, 本脚本最后把它们合成 m7_buffer_capacity.csv

set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_BIN="$ROOT/build/bin"
OUT="${1:-$ROOT/results/raw}"

mkdir -p "$OUT"

if [ ! -d "$BUILD_BIN" ]; then
    echo "[run] build/ not found, running build.sh first"
    bash "$ROOT/scripts/build.sh"
fi

# executable 运行时要能找到 kernel .so (ascendc_library 产出) + acl runtime
KLIB_DIR=$(find "$ROOT/build" -name "libmubench_kernels.so" -exec dirname {} \; 2>/dev/null | head -1)
export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
export LD_LIBRARY_PATH="${KLIB_DIR}:${ASCEND_HOME_PATH}/lib64:${LD_LIBRARY_PATH:-}"
echo "[run] LD_LIBRARY_PATH 含 kernel .so 目录: $KLIB_DIR"

# 二进制计数: 910B 全量 = 25; 310P 跳过 cube C1-C5 + M5 = 19. 缺的在下面循环里自动 skip, 不硬退出.
BIN_COUNT=$(ls "$BUILD_BIN"/ubench_* 2>/dev/null | wc -l | tr -d ' ')
echo "[run] 找到 $BIN_COUNT 个 ubench_* (910B 全量=25; 310P=19, cube+M5 是 910B 专属)"
if [ "$BIN_COUNT" -eq 0 ]; then
    echo "[run] ERROR: 一个二进制都没有, build 没成功; 检查 build 阶段报错"
    exit 1
fi

BENCHES=(
    s1_scalar_add_lat s2_scalar_throughput s3_scalar_loadstore_lat
    v1_vec_fp32_add_lat v2_vec_fp32_mul_lat v3_vec_throughput v4_vec_pipeline_depth v5_vec_reg_lat
    c1_cube_tile_lat c2_cube_throughput c3_cube_pipeline_depth c4_l0_lat c5_cube_scaling
    m1_l1_read_bw m2_l1_write_bw m3_l0a_bw m4_l0b_bw m5_l0c_bw
    m6_hbm_lat m8_dma_startup
    m7_ub_capacity m7_l1_capacity m7_l0a_capacity m7_l0b_capacity m7_l0c_capacity
)

PASS=0
FAIL=0
for b in "${BENCHES[@]}"; do
    EXE="$BUILD_BIN/ubench_$b"
    if [ ! -x "$EXE" ]; then
        echo "[skip] $b (binary missing)"
        FAIL=$((FAIL + 1))
        continue
    fi
    echo "[run ] $b"
    if "$EXE" "$OUT" > "$OUT/$b.log" 2>&1; then
        PASS=$((PASS + 1))
    else
        echo "  ! failed, log in $OUT/$b.log"
        FAIL=$((FAIL + 1))
    fi
done

# 合并 M7 5 份 → 一份 m7_buffer_capacity.csv
M7_OUT="$OUT/m7_buffer_capacity.csv"
echo "buf_name,declared_kb,observed_kb" > "$M7_OUT"
for sub in m7_ub_capacity m7_l1_capacity m7_l0a_capacity m7_l0b_capacity m7_l0c_capacity; do
    if [ -f "$OUT/$sub.csv" ]; then
        # 跳过表头, 取后面行
        tail -n +2 "$OUT/$sub.csv" >> "$M7_OUT"
    fi
done
echo "[run ] merged → $M7_OUT"

echo "[run ] done: $PASS pass, $FAIL fail"
echo "[run ] CSV at $OUT/"
