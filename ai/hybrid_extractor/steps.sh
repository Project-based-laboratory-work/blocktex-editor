# 長い実験のスクリプト（data/*.sh）を「途中から再開できる」形で書くための部品。ai/ で、スクリプトの先頭で読み込む:
#
#     source hybrid_extractor/steps.sh
#     step "学習データ" $D/wide_x_train/manifest.json \
#         $PY -m hybrid_extractor.build_dataset --out $D/wide_x_train --docs 1500 --seed 0 --content wide
#
# step <名前> <できあがりの印> <コマンド…>
#   印のファイルがもうあれば、そのコマンドは飛ばす（前に終わっている）。無ければコマンドを動かし、
#   失敗したら（終了コードが 0 でなければ）スクリプトをそこで止める。
#   印には、コマンドが最後に書くファイルを使う（途中で止まると無いままになるので、次は作り直しになる）:
#     build_dataset・make_eval_dataset → <出力先>/manifest.json
#     train labels → <checkpoints>/labels/summary.json、levels → levels/level3.lgb、boundary → boundary.lgb、level-crf → levels/transitions.json
#     generalization --out → その JSON（名前は実験ごとに変える。前の実験の JSON と同じ名前だと「済み」になる）
#
# WSL は、PC のスリープや窓を閉じたときに電源ごと止まることがある（nohup でも止まる。FINDINGS.md 5 節）。
# 止まったら、同じスクリプトをもう一度動かせば、終わっていない段から続く。

set -u
PY=${PY:-.venv/bin/python}
D=${D:-hybrid_extractor/data}
E=${E:-evaluation/data}
C=${C:-hybrid_extractor/checkpoints}

stamp() { echo "[$(date +%H:%M)] $*"; }

step() {
  local name=$1 marker=$2
  shift 2
  if [ -e "$marker" ]; then
    # 印の日時も出す（前の別の実験の同じ名前のファイルを、印と取り違えたときに気づけるように。印の名前は実験ごとに変える）
    stamp "済み: $name（$marker がある。$(date -r "$marker" '+%m/%d %H:%M') に作られた）"
    return 0
  fi
  stamp "$name"
  # 出力はそのまま見せ、成功かどうかはコマンド自身の終了コードで決める（PIPESTATUS[0]。パイプの最後の tail などではなく）
  "$@" 2>&1 | grep -v "epoch"
  local status=${PIPESTATUS[0]}
  if [ "$status" -ne 0 ]; then
    stamp "失敗: $name（終了コード $status）。ここで止める"
    exit "$status"
  fi
  if [ ! -e "$marker" ]; then
    stamp "失敗: $name は終わったが、印 $marker ができていない。ここで止める"
    exit 1
  fi
}
