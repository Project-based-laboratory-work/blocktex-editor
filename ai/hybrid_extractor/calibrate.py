"""ラベルの専門家の自信の目盛り合わせ（Platt scaling。精度を上げる手法.md 2.3、FINDINGS.md 4.25）。

オペレータは「一番自信のある専門家」を選ぶので、専門家ごとに自信の目盛りがずれていると、そのまま間違いになる。
検証用データで、専門家ごとに p → sigmoid(a·logit(p) + b) の a・b を合わせ、<labels>/calibration.json に書く
（アンサンブル（ensemble.json）があれば、平均した自信に合わせる）。

    python -m hybrid_extractor.calibrate --labels checkpoints/ens_cal/labels --data-prefix wide_gapped_ai_
"""

import argparse
import json
from pathlib import Path

import numpy as np

from hybrid_extractor import train as T
from hybrid_extractor.ai_experts import label_experts


def fit_platt(p: np.ndarray, y: np.ndarray, steps: int = 50) -> tuple[float, float]:
    """sigmoid(a·logit(p) + b) の対数尤度が一番大きい a・b（ニュートン法）"""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p))
    ab = np.array([1.0, 0.0])
    for _ in range(steps):
        q = 1 / (1 + np.exp(-(ab[0] * z + ab[1])))
        w = q * (1 - q) + 1e-9
        grad = np.array([((q - y) * z).sum(), (q - y).sum()])
        hess = np.array([[(w * z * z).sum(), (w * z).sum()], [(w * z).sum(), w.sum()]]) + 1e-6 * np.eye(2)
        ab = ab - np.linalg.solve(hess, grad)
    return float(ab[0]), float(ab[1])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="ラベルの専門家の自信の目盛り合わせ（Platt）")
    parser.add_argument("--labels", required=True, help="ラベルの専門家のフォルダ（calibration.json をここに書く）")
    parser.add_argument("--data-prefix", default="wide_gapped_ai_")
    args = parser.parse_args(argv)
    directory = Path(args.labels)
    (directory / "calibration.json").unlink(missing_ok=True)   # 目盛り合わせの前の自信で合わせる
    experts = {e.label: e for e in label_experts(directory)}
    T.SETTINGS["prefix"] = args.data_prefix
    val = T.label_examples(T.load_docs("val"))
    out = {}
    for label, expert in experts.items():
        p = np.asarray(expert.judge_many(val["x"].tolist()))
        out[label] = fit_platt(p, (val["labels"] == label).astype(float))
        print(f"{label:9} a={out[label][0]:.2f} b={out[label][1]:.2f}")
    (directory / "calibration.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
