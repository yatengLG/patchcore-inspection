#!/usr/bin/env bash

set -e
cd "$(dirname "$0")"

# ==================== 参数区（只改这一段） ====================
DATA="mvtec"                                                     # 数据集根目录
MODELS="results/mvtec/IM224_WR50_L2-3_P01_D1024-1024_PS-3_AN-1_S0"  # 训练产物（到「实验名」这一层）
                                                                 # train.sh 生成的目录带 _S0 后缀，按实际改
EVAL_ROOT="evaluated_results/mvtec"                              # 评估结果根目录
CLASSES="bottle cable"                                           # 要评估的类别
SAVE_SEG=0                                                       # 0只进行测评，1测评并保存三联图

GPU=0
SEED=0
WORKERS=2
SIZE=224; RESIZE=256                                             # 必须与模型训练时一致

# =============================================================

# ---------- 预检：模型目录与每个类别 ----------
[[ -d "$MODELS/models" ]] || { echo "找不到模型目录: $MODELS/models" >&2; exit 1; }
for c in $CLASSES; do
  [[ -f "$MODELS/models/mvtec_$c/patchcore_params.pkl" ]] \
    || { echo "缺少模型: $MODELS/models/mvtec_$c" >&2; exit 1; }
done

# ---------- 尺寸自检：读 pkl 里的 input_shape ----------
first=${CLASSES%% *}
TRAINED=$(python - "$MODELS/models/mvtec_$first/patchcore_params.pkl" <<'PY'
import pickle, sys
with open(sys.argv[1], "rb") as f:
    print(pickle.load(f)["input_shape"][-1])
PY
)
if [[ "$TRAINED" != "$SIZE" ]]; then
  echo "警告: 模型是按 $TRAINED 训练的，但 SIZE=$SIZE —— 请把 SIZE/RESIZE 改成配套值" >&2
fi

# 展开成 "-d bottle -d cable ..." 和 "-p <模型目录> ..."
D="";  for c in $CLASSES; do D="$D -d $c"; done
PF=""; for c in $CLASSES; do PF="$PF -p $MODELS/models/mvtec_$c"; done

OUT="$EVAL_ROOT/$(basename "$MODELS")"

echo "模型目录: $MODELS"
echo "输出目录: $OUT"

EXTRA=""; [[ "$SAVE_SEG" == "1" ]] && EXTRA="--save_segmentation_images"

# 注意：不要加 --faiss_on_gpu（本机是 faiss-cpu）
python /patchcore/bin/load_and_evaluate_patchcore.py --gpu "$GPU" --seed "$SEED" $EXTRA "$OUT" \
  patch_core_loader $PF --faiss_on_gpu\
  dataset --resize "$RESIZE" --imagesize "$SIZE" --num_workers "$WORKERS" $D mvtec "$DATA"
