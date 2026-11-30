import csv

from operator_ai import train
from operator_ai.tests.test_analyze import row, write_scores
from operator_ai.tests.test_features_evaluate import write_features


def dark_light_data(tmp_path, n_docs=20):  # 決定木の葉は10枚以上なので、暗いページが学習に16枚ある数
    """文書ごとに明るいページ2枚・暗いページ1枚。A は明るいページに強く、B は暗いページに強い"""
    rows, dark = [], {}
    for d in range(n_docs):
        for p, is_dark in ((1, False), (2, False), (3, True)):
            case = f"doc_{d:06d}_p{p}_v0"
            dark[case] = is_dark
            rows += [row(case, "t:A", 50 if is_dark else 5), row(case, "t:B", 10 if is_dark else 30)]
    write_scores(tmp_path / "scores.csv", rows)
    write_features(tmp_path / "features.csv", dark)
    return tmp_path / "scores.csv", tmp_path / "features.csv"


def test_document_groups_pages_and_versions():
    assert train.document("doc_000123_p2_v1") == train.document("doc_000123_p1_v0") == "doc_000123"


def test_learns_the_dark_rule_in_cross_validation(tmp_path):
    scores, features = dark_light_data(tmp_path)
    for kind in ("forest", "tree"):
        md = train.train(scores, features, kind=kind, save=None)
        line = next(x for x in md.splitlines() if x.startswith("| 学習版"))
        assert "| 100% |" in line  # 暗いページだけ B を選べば、オラクルと同じ


def test_saved_model_works_as_an_operator(tmp_path):
    scores, features = dark_light_data(tmp_path)
    path = tmp_path / "model.joblib"
    train.train(scores, features, kind="tree", save=path)
    f = {k: 0 for k in train.FEATURES}
    assert train.choose({**f, "page_dark": False}, path) == "t:A"
    assert train.choose({**f, "page_dark": True}, path) == "t:B"


def test_too_few_documents_for_folds(tmp_path):
    scores, features = dark_light_data(tmp_path, n_docs=3)
    try:
        train.train(scores, features, save=None)
    except SystemExit as e:
        assert "--folds" in str(e)
    else:
        raise AssertionError("文書が分割数より少ないのにエラーにならない")


def test_sweep_keeps_f1_at_least_single_best(tmp_path):
    # B は暗いページの CER が良いが、段落を全く切れない（f1 = 0）。CER だけ（w = 1）だと暗いページで B を選び f1 が下がる
    scores, features = dark_light_data(tmp_path)
    with open(scores, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["setting"] == "t:B":
            r.update(f1=0.0, n_pairs=0)
    write_scores(scores, rows)

    md, chosen = train.sweep(scores, features, weights=[1.0, 0.5], kind="tree", seeds=(0,))
    assert chosen == 0.5
    assert "| 1.0 |" in md and "×（f1 が下がる）" in md
