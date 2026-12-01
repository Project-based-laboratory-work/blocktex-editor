#!/bin/bash
# operator_ai の採点表のうち、EasyOCR の5設定を GPU で読む（Tesseract の5設定は手元の Mac で読む）。
# ジョブ配列で画像を N 個に分け、1ジョブ = 1つ分。途中で止まっても、もう一度投げれば続きから読む。
#
#   cd ~/blocktex-editor/ai
#   mkdir -p operator_ai/data/server-logs   # Slurm はログのフォルダを作らないので、先に作る
#   sbatch -J opai_easy -p a100 --gres=gpu:a100:1 --array=0-3 operator_ai/server/score_easyocr.sbatch image_dataset/data/train 4
#
#SBATCH --output=operator_ai/data/server-logs/%x-%A_%a.out
#SBATCH --open-mode=append
set -euo pipefail
DATASET=${1:?image_dataset のディレクトリ}
N=${2:?分ける数（--array の数と同じ）}
I=${SLURM_ARRAY_TASK_ID:-0}
OUT=operator_ai/data/$(basename "$DATASET")

echo "ジョブ $SLURM_JOB_ID（$I/$N）$(hostname) $SLURM_JOB_PARTITION"
nvidia-smi -L
# low QoS は上位のジョブに中断されると最初から再実行される。中断で残った「読んでいる途中」の目印があっても
# 読み直す（--retry-crashed）。そのため Segmentation fault で落ちた画像も、再実行のたびに1回読み直す

source .venv-server/bin/activate
SETTINGS="easyocr:base easyocr:invert easyocr:up2 easyocr:lowtext easyocr:up2_lowtext"
set +e
python -m operator_ai.score_all "$DATASET" --gpu --retry-crashed --shard "$I/$N" --out "$OUT" --settings $SETTINGS
status=$?
# EasyOCR が Segmentation fault で落ちたら、その画像は目印で飛ばして続きから（--retry-crashed なし）。最大20回
tries=0
while [ $status -ne 0 ] && [ $tries -lt 20 ]; do
  echo "終了コード $status。落ちた画像を飛ばして続きから読む（$((tries + 1)) 回目）"
  python -m operator_ai.score_all "$DATASET" --gpu --shard "$I/$N" --out "$OUT" --settings $SETTINGS
  status=$?
  tries=$((tries + 1))
done
exit $status
