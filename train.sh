#!/usr/bin/env bash

set -e
cd "$(dirname "$0")"

# ==================== 参数区（只改这一段） ====================
DATA="mvtec"                                   # 数据集根目录
PROJECT="mvtec"
OUT="results"                                  # 结果根目录
CLASSES="bottle cable"                         # 要跑的类别

GPU=0
SEED=0
WORKERS=2

# ↓ 以下都参与拼实验名
SIZE=224; RESIZE=256                           # 输入尺寸：Resize 256 再 CenterCrop 224
BACKBONE="wideresnet50"                        # 骨干
LAYERS="layer2 layer3"                         # 取哪几层
P=0.1                                          # coreset 比例（0.1=10%，0.01=1%）
PRETRAIN_DIM=1024
TARGET_DIM=1024
PATCHSIZE=3
NN=1                                           # 恒为1，代码写死了

# =============================================================

# ---------- 用参数拼出实验名 ----------
case "$BACKBONE" in
  wideresnet50)  BB=WR50   ;;
  wideresnet101) BB=WR101  ;;
  resnet50)      BB=R50    ;;
  resnet101)     BB=R101   ;;
  resnext101)    BB=RNX101 ;;
  densenet201)   BB=DN201  ;;
  *)             BB=$(printf '%s' "$BACKBONE" | tr '[:lower:]' '[:upper:]') ;;
esac

L="";  for x in $LAYERS;  do L="${L:+$L-}${x#layer}"; done   # layer2 layer3 -> 2-3
PP="${P/./}"                                                 # 0.1 -> 01；0.01 -> 001
GROUP="IM${SIZE}_${BB}_L${L}_P${PP}_D${PRETRAIN_DIM}-${TARGET_DIM}_PS-${PATCHSIZE}_AN-${NN}_S${SEED}"

echo "实验名: $GROUP"

export PYTHONPATH=src                        # 让 bin/ 下的脚本能 import patchcore

D="";   for c in $CLASSES; do D="$D -d $c"; done      # -d bottle -d cable ...
LE="";  for x in $LAYERS;  do LE="$LE -le $x"; done   # -le layer2 -le layer3

python bin/run_patchcore.py --gpu "$GPU" --seed "$SEED" --save_patchcore_model \
  --log_group "$GROUP" --log_project "$PROJECT" "$OUT" \
  patch_core -b "$BACKBONE" $LE \
    --pretrain_embed_dimension "$PRETRAIN_DIM" --target_embed_dimension "$TARGET_DIM" \
    --anomaly_scorer_num_nn "$NN" --patchsize "$PATCHSIZE" \
  sampler -p "$P" approx_greedy_coreset \
  dataset --resize "$RESIZE" --imagesize "$SIZE" --num_workers "$WORKERS" $D mvtec "$DATA"
