import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

COURSE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COURSE))

from demo.experiments import ExperimentRepository
from lora.lora_eval import compare, export_dashboard
from run_experiments import run_config, CONFIGS
from step3_gap_analysis import TOP1, TOP4, calibrate, choose, score
from step5_full_3219_run import split_questions


def prediction(answer, n=1):
    return {"answer": answer, "retrieved_chunk_ids": list(range(n)),
            "context_sha256": "same", "retrieved_source_ids": ["doc"], "latency_seconds": .12}


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.gold = {q: {"question_id": q, "question": "真实题干" + q,
                         "answers": ["别名", "正确"], "source_ids": ["doc"],
                         "context_sha256": "same"} for q in ["q1", "q2"]}
        self.one = {"q1": prediction("正确"), "q2": prediction("错误")}
        self.four = {"q1": prediction("错误", 4), "q2": prediction("正确", 4)}
        self.groups = {TOP1: self.one, TOP4: self.four}

    def test_score_selected_answers_instead_of_old_baseline(self):
        gaps = {"q1": .02, "q2": .001}
        threshold, _ = calibrate(self.gold, self.groups, gaps)
        selected = choose(self.groups, gaps, threshold, self.gold)
        self.assertEqual(score(self.four, self.gold)["exact_match_count"], 1)
        self.assertEqual(score(selected, self.gold)["exact_match_count"], 2)
        self.assertEqual(score(selected, self.gold)["character_f1_percent"], 100)
        reversed_gaps = {"q1": .001, "q2": .02}
        self.assertEqual(score(choose(self.groups, reversed_gaps, threshold, self.gold),
                               self.gold)["exact_match_count"], 0)

    def test_split_and_threshold(self):
        subset = split_questions(self.gold, {"q1"})
        self.assertEqual(set(subset), {"q2"})
        self.assertEqual(choose(self.groups, {"q2": .015}, .015, subset)["q2"], self.one["q2"])
        with self.assertRaises(ValueError):
            split_questions(self.gold, set(self.gold))

    def test_resume_finished_subset(self):
        class Fake:
            def answer(self, question):
                if not question.startswith("真实题干"):
                    raise AssertionError("sent id")
                return prediction("正确")
        with tempfile.TemporaryDirectory() as tmp:
            def run(factory):
                return run_config(TOP1, CONFIGS[TOP1], factory, self.gold, Path(tmp), {},
                                  SimpleNamespace(batch_size=1, score_only=False))[0]
            self.assertEqual(run(lambda _: Fake())["missing_predictions"], 1)
            completed = run(lambda _: Fake())
            self.assertEqual(run(None), completed)
            self.assertEqual(completed["mean_context_chunks"], 1)
            self.assertEqual(completed["exact_match_percent"], 100)

    def test_paired_lora(self):
        result = compare(list(self.gold.values()), self.one, self.four)
        self.assertEqual((result["improved"], result["regressed"]), (1, 1))
        self.four["q1"]["context_sha256"] = "different"
        with self.assertRaises(ValueError):
            compare(list(self.gold.values()), self.one, self.four)
        with self.assertRaises(ValueError):
            compare(list(self.gold.values()), self.one, {})

    def test_paired_lora_dashboard_export(self):
        rows = list(self.gold.values())
        for r in rows:
            r["retrieved_source_ids"] = ["doc"]
        result = compare(rows, self.one, self.four)
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "p4-paired-hybrid_top1"
            run_dir.mkdir()
            gold_path = Path(tmp) / "gold.jsonl"
            gold_path.write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                encoding="utf-8",
            )
            export_dashboard(run_dir, rows, self.one, self.four, result, "hybrid_top1")
            repo = ExperimentRepository([Path(tmp)], gold_files=[gold_path], include_sample=False)
            run, = repo.list_runs()
            self.assertEqual([c["name"] for c in run["configs"]], ["lora_base_top1", "lora_tuned_top1"])
            self.assertEqual(run["configs"][0]["retrieval_hit_at_k_percent"], 100.0)
            cases = repo.get_cases("p4-paired-hybrid_top1", "lora_tuned_top1")
            self.assertEqual(cases["stats"]["total"], 2)
            self.assertTrue(all(c["retrieval_hit"] for c in cases["cases"]))


class DashboardTests(unittest.TestCase):
    def test_packed_results_without_gold(self):
        repo = ExperimentRepository([COURSE / "p1"], include_sample=False)
        run, = repo.list_runs()
        self.assertTrue(run["has_case_viewer"])
        self.assertEqual(run["total_questions"], 3219)
        for cfg in run["configs"]:
            self.assertIsNotNone(cfg["avg_latency_seconds"])
            cases = repo.get_cases(run["run_name"], cfg["name"], query="DEV_49_QUERY_3")
            self.assertEqual(cases["filtered_total"], 1)
            self.assertEqual(cases["stats"]["total"], 3219)
            if cfg["name"] == "no_rag":
                self.assertIsNone(cases["cases"][0]["retrieval_hit"])
            if cfg["name"] == "hybrid_selected":
                self.assertEqual(cases["stats"]["em"], 743)

    def test_partial_progress_ignores_incomplete_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test-run" / TOP1
            path.mkdir(parents=True)
            (path.parent / "run.json").write_text(json.dumps({"count": 2}))
            (path / "config.json").write_text("{}")
            (path / "predictions.jsonl").write_bytes(b'{"question_id":"a"}\n{"question')
            item, = ExperimentRepository([Path(tmp)]).progress()
            self.assertEqual((item["done"], item["total"]), (1, 2))
