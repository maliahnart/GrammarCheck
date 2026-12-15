import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from evaluate_social import read_frozen, run, score
from review_social import adjudicate, check_target, labels, split_alts
from social_eval import agreement, evaluate, kappa, relaxed, same_answer


def row(key="a", **kwargs):
    return {"id": key, "input": "tui ko đi", "target": "tui không đi",
            "error_type": "abbreviation", "error_types": ["abbreviation"], **kwargs}


def test_first_letter_only_and_internal_punctuation():
    assert relaxed('“Đây là Hà Nội”?!') == '“đây là Hà Nội”'
    assert relaxed("ĐI đi...") == "đI đi"
    assert relaxed("Đừng mà :)))") == "đừng mà :)))"
    assert relaxed("giữ, nguyên.") != relaxed("giữ nguyên")
    assert relaxed("đi Hà Nội") != relaxed("đi hà nội")
    assert relaxed("học , nhé") != relaxed("học, nhé")
    assert relaxed("NHÉ") != relaxed("nhé")


def test_main_and_strict():
    report, _ = evaluate([row()], {"a": "Tui không đi?"})
    assert report["main"] == {"n": 1, "exact_match": 1, "wer": 0, "edit_f05": 1}
    assert report["strict"]["exact_match"] == 0
    assert report["strict"]["wer"] > 0
    assert report["format_changes_vs_input"] == {"initial_case": 1, "final_punctuation": 1}
    assert evaluate([row()], {"a": "tui ko đi"})[0]["main"]["edit_f05"] == 0


def test_multiple_references_and_groups():
    r = row(alt_targets=["tui hổng đi"])
    r["error_types"] += ["informal_variant", "grammar"]
    report, _ = evaluate([r], {"a": "tui hổng đi"})
    for view in ("main", "strict"):
        assert report[view]["exact_match"] == report[view]["edit_f05"] == 1
        assert report[view]["wer"] == 0
    assert set(report["by_tag"]) == {"abbreviation", "informal_variant"}
    assert report["grammar_examples"][0]["match"]


def test_bootstrap_joins_by_id_and_counts_each_sentence_once():
    rows = [row("a"), row("b")]
    results = {"x": {"b": "Tui không đi.", "a": "tui không đi"},
               "y": {"a": "tui không đi", "b": "tui ko đi"}}
    report = score(rows, results, n_boot=50)
    assert report == score(rows, results, n_boot=50)
    delta = report["paired_main"]["x - y"]
    assert delta["delta_em"]["diff"] == 0.5
    assert delta["delta_wer"]["diff"] == pytest.approx(-1 / 6)
    assert delta["delta_f05"]["diff"] == pytest.approx(1 - 5 / 6)
    assert delta["only_A_correct"] == 1 and delta["only_B_correct"] == 0
    for bad in ({"a": "a"}, {"b": "b", "c": "c"}):
        with pytest.raises(ValueError):
            evaluate(rows, bad)
    with pytest.raises(ValueError):
        evaluate([row(), row()], {"a": ""})


def test_agreement_exclusion_alternatives_and_degenerate_kappa():
    assert split_alts("ghi chú\nĐA: a || b") == ["a", "b"]
    a = row(alt_targets=["tui hổng đi"])
    b = {**row(), "target": "Tui hổng đi!"}
    assert same_answer(a, b)
    other = {**row(), "target": "tui chưa đi", "alt_targets": ["tui hổng đi"]}
    assert not same_answer(a, other)
    types = ["abbreviation", "none", "exclude", "spelling"]
    review = {str(i): {**row(), "error_type": t} for i, t in enumerate(types)}
    report = agreement({"A": review, "B": review})["A-B"]
    assert report["n_answers"] == 3 and report["n"] == 4
    assert report["kappa_type"] == report["kappa_has_error"] == 1
    assert kappa([]) is None and kappa([(True, True)]) is None
    assert kappa([(1, 0), (0, 1)]) == -1


def test_decisions_and_labels():
    r = row(assigned_reviewers=["A", "C"])
    decision = ["a", "tui ko đi", "", "", "", "Giữ", "tui không đi", "Viết tắt", "", ""]
    decisions = {"A": {"a": r}, "C": {"a": r}}
    assert adjudicate({"a": r}, decisions, [decision])[0]["review_status"] == "adjudicated"
    decisions["C"]["a"] = dict(r, target="tui hổng đi")
    with pytest.raises(ValueError, match="lý do"):
        adjudicate({"a": r}, decisions, [decision])
    decision[-2:] = ["Cả hai hợp ngữ cảnh", "tui hổng đi"]
    assert adjudicate({"a": r}, decisions, [decision])[0]["alt_targets"] == ["tui hổng đi"]
    assert labels("Dấu tiếng Việt, Viết tắt") == ["diacritic", "abbreviation"]
    for bad in ["Tui không đi", "tui không đi.", "tui ko đi"]:
        with pytest.raises(ValueError):
            check_target(dict(r, target=bad))


def test_hash_gate_and_synthetic_run(tmp_path, monkeypatch):
    import inference
    with pytest.raises(ValueError):
        read_frozen(tmp_path)
    path = tmp_path / "social_final.jsonl"
    path.write_text(json.dumps(row(review_status="adjudicated")) + "\n")
    (tmp_path / "audit.json").write_text(json.dumps({
        "status": "frozen", "data_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "n": 1}))
    def fake(inputs, **opts):
        assert opts["normalize_abbrev"] and opts["preserve_style"]
        seen.append(opts["mode"])
        return [{"input": inputs[0], "raw_output": "Tui không đi.", "output": "Tui không đi."}]
    seen = []
    monkeypatch.setattr(inference, "correct_texts", fake)
    run(tmp_path, tmp_path / "out", ["ml"], "cpu")
    scores = json.loads((tmp_path / "out/scores.json").read_text())
    assert scores["models"]["ml"]["main"]["exact_match"] == 1
    assert seen == ["default"] and scores["run"]["mode"] == "default"
    run(tmp_path, tmp_path / "out_comment", ["ml"], "cpu", mode="comment")
    assert seen[-1] == "comment"
    assert json.loads((tmp_path / "out_comment/scores.json").read_text())["run"]["mode"] == "comment"
    assert (tmp_path / "out/ml__social_final.jsonl").exists()
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="SHA-256"):
        read_frozen(tmp_path)


def test_freeze_requires_every_reviewer_and_never_overwrites(tmp_path, monkeypatch):
    import review_social as review

    draft = tmp_path / "social_200_draft.jsonl"
    draft.write_text(json.dumps(row(assigned_reviewers=["A", "B"])) + "\n")
    (tmp_path / "audit.json").write_text(json.dumps({"data_sha256": review.sha(draft)}))
    form = ["a", "tui ko đi", "tui không đi", "Viết tắt", "", "", "", "", "", ""]
    sheets = {"Phieu_A.xlsx": [form], "Phieu_B.xlsx": [["a", "tui ko đi"] + [""] * 8],
              "Phieu_C.xlsx": [], "master.xlsx": [
                  ["a", "tui ko đi", "", "", "", "Giữ", "tui không đi", "Viết tắt", "", ""]]}
    for name in sheets:
        (tmp_path / name).touch()
    monkeypatch.setattr(review, "cells", lambda path: sheets[path.name])
    monkeypatch.setattr(sys, "argv", ["review_social.py", "--folder", str(tmp_path),
                                      "--freeze", str(tmp_path / "master.xlsx")])
    with pytest.raises(SystemExit):
        review.main()
    folder = tmp_path / "frozen"
    assert not folder.exists()
    sheets["Phieu_B.xlsx"] = [form]
    review.main()
    rows, _ = read_frozen(folder)
    assert rows[0]["agreement"]["answer"] is True
    with pytest.raises(FileExistsError):
        review.main()
