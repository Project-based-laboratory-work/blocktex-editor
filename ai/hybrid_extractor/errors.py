"""通しの採点で外したブロックを、1つずつ「どこで外したか」に分けて数える（FINDINGS.md 4.17）。

記録の上の比べ方（正解の区切りで切ったブロック）と通しの採点がずれるとき、間違いがラベルの決め方にあるのか、
その前のブロックの切り方にあるのかを見分けるため。正解のブロック（--label のラベル）ごとに、予測を見て分ける:

    当たり       枠が合う（IoU 0.5 以上）予測があり、ラベルも同じ
    ラベル違い   枠が合う予測があるが、ラベルが違う（何と答えたかも数える）
    つながった   正解の 8割以上を覆う予測が1つあるが、枠は合わない（前後のブロックと1つにされた）
    割れた       正解の中に、半分以上が入っている予測が2つ以上ある
    枠がずれた   重なる予測はあるが、上のどれでもない
    見つからない 重なる予測が無い
逆向き（正解はそのラベルではないのに、そのラベルと答えた予測）も、正解が何だったかを数える。

    python -m hybrid_extractor.errors --label list --models ai --dataset evaluation/data/gen_real_text_nat_s4 ...
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from common.ir import load_ir
from evaluation.metrics import area, iou
from evaluation.models import predict
from hybrid_extractor.generalization import model_spec

COVER = 0.8      # 「つながった」: 正解の面積のこの割合以上を、1つの予測が覆う
INSIDE = 0.5     # 「割れた」: 予測の面積のこの割合以上が、正解の中にある


def inter(a, b) -> float:
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def classify(gt_el, preds) -> tuple[str, str | None]:
    """(分け方, そのとき答えたラベル)"""
    g = gt_el.bbox
    best = max(preds, key=lambda p: iou(p.bbox, g), default=None)
    if best is not None and iou(best.bbox, g) >= 0.5:
        return ("当たり", best.label) if best.label == gt_el.label else ("ラベル違い", best.label)
    covering = [p for p in preds if area(g) > 0 and inter(p.bbox, g) / area(g) >= COVER]
    if covering:
        return "つながった", covering[0].label
    inside = [p for p in preds if area(p.bbox) > 0 and inter(p.bbox, g) / area(p.bbox) >= INSIDE]
    if len(inside) >= 2:
        return "割れた", Counter(p.label for p in inside).most_common(1)[0][0]
    if any(inter(p.bbox, g) > 0 for p in preds):
        return "枠がずれた", None
    return "見つからない", None


def run(datasets: list[Path], name: str, label: str, examples: int) -> dict:
    spec = model_spec(name)
    kinds, answered, false_pos, samples = Counter(), Counter(), Counter(), {}
    neighbors = Counter()   # 「つながった」とき、同じ予測に入っていたほかの正解のラベル
    for dataset in datasets:
        manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
        for case in manifest["cases"]:
            case_dir = dataset / "cases" / case["id"]
            gt = load_ir(str(case_dir / "gt.labeled.json"))
            pred = predict(spec, str(case_dir / "input.pdf"))
            pred_pages = {p.page: p.elements for p in pred.pages}
            for page in gt.pages:
                preds = pred_pages.get(page.page, [])
                for el in page.elements:
                    if el.label != label:
                        continue
                    kind, said = classify(el, preds)
                    kinds[kind] += 1
                    if said is not None and kind != "当たり":
                        answered[(kind, said)] += 1
                    if kind == "つながった":
                        cover = next(p for p in preds if inter(p.bbox, el.bbox) / max(area(el.bbox), 1e-9) >= COVER)
                        for other in page.elements:
                            if other is not el and area(other.bbox) > 0 and inter(cover.bbox, other.bbox) / area(other.bbox) >= COVER:
                                neighbors[other.label] += 1
                    if kind != "当たり" and len(samples.setdefault(kind, [])) < examples:
                        samples[kind].append(f"{dataset.name}/{case['id']} p{page.page} 「{(el.text or '')[:40]}」 → {said}")
                # 逆向き: そのラベルと答えたが、枠の合う正解はそのラベルではない
                for p in preds:
                    if p.label != label:
                        continue
                    g = max(page.elements, key=lambda e: iou(p.bbox, e.bbox), default=None)
                    if g is None or iou(p.bbox, g.bbox) < 0.5:
                        false_pos["（枠の合う正解なし）"] += 1
                    elif g.label != label:
                        false_pos[g.label] += 1
    total = sum(kinds.values())
    print(f"== {name}: 正解の {label} {total} 個")
    for kind, n in kinds.most_common():
        said = ", ".join(f"{s} {c}" for (k, s), c in answered.most_common() if k == kind)
        print(f"  {kind:8} {n:5d} ({n / max(total, 1):.1%})" + (f"  答えたラベル: {said}" if said else ""))
    if neighbors:
        print(f"  つながった相手（同じ予測に入っていた正解）: " + ", ".join(f"{k} {v}" for k, v in neighbors.most_common()))
    print(f"  逆向き（{label} と答えたが正解は別）: " + ", ".join(f"{k} {v}" for k, v in false_pos.most_common()))
    for kind, lines in samples.items():
        print(f"  例（{kind}）:")
        for line in lines:
            print(f"    {line}")
    return {"kinds": dict(kinds), "answered": {f"{k}:{s}": c for (k, s), c in answered.items()},
            "neighbors": dict(neighbors), "false_positive": dict(false_pos), "examples": samples}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="通しの採点で外したブロックを、どこで外したかに分けて数える")
    parser.add_argument("--dataset", required=True, action="append")
    parser.add_argument("--models", nargs="+", default=["ai"])
    parser.add_argument("--label", default="list")
    parser.add_argument("--examples", type=int, default=6, help="分け方ごとに出す例の数")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    report = {name: run([Path(d) for d in args.dataset], name, args.label, args.examples) for name in args.models}
    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
