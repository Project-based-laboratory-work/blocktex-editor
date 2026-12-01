#!/bin/bash
# IS計算サーバのログインノードで1回だけ実行する: EasyOCR を GPU で動かす Python 環境を作る。
# （ガイド 4章: uv はログインノードで使う。計算ノードでは作った .venv を有効化して python を直接実行する）
#
#   cd ~/blocktex-editor/ai && bash operator_ai/server/setup.sh
set -euo pipefail
cd "$(dirname "$0")/../.."   # ai/
uv venv --python 3.12 .venv-server
# torch は CUDA 13.2 版（A100 と PRO 6000 の両方で動く。ガイド 8章）
uv pip install --python .venv-server/bin/python --index-url https://download.pytorch.org/whl/cu132 torch torchvision
uv pip install --python .venv-server/bin/python easyocr opencv-python-headless numpy pillow pymupdf  # pymupdf は score_all が読む evaluation が使う
.venv-server/bin/python -c "import easyocr, torch; print('easyocr', easyocr.__version__, 'torch', torch.__version__, 'arch', torch.cuda.get_arch_list())"
# EasyOCR のモデル（日本語・英語）を先にダウンロードしておく（~/.EasyOCR/。計算ノードからネットにつながらなくても動くように）
.venv-server/bin/python -c "import easyocr; easyocr.Reader(['ja', 'en'], gpu=False, verbose=False); print('EasyOCR のモデルを用意しました')"
