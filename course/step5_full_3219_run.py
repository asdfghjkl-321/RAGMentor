"""Optional fresh generation for P3. Default: all held-out questions only."""
import argparse
import json
from pathlib import Path

from evaluate import load_records
from p1.replay import ASSETS
from rag import pipeline as pipeline_module
from rag.pipeline import PipelineConfig, RagPipeline
from run_experiments import fingerprint, run_config, run_lock, write_comparison, write_json
from step3_gap_analysis import DEFAULT_DIR, TOP1, TOP4


def split_questions(gold, excluded, include_smoke=False):
    if not gold:
        raise ValueError("Empty question set")
    if include_smoke:
        return gold
    selected = {k: v for k, v in gold.items() if k not in excluded}
    if not selected:
        raise ValueError("No held-out questions")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, default=ASSETS)
    parser.add_argument("--policy", type=Path, default=DEFAULT_DIR / "policy.json")
    parser.add_argument("--gold", type=Path)
    parser.add_argument("--model-port", type=int, default=8080, help="Loopback llama-server port")
    parser.add_argument("--include-smoke", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--configs", default="hybrid_adaptive")
    parser.add_argument("--batch-size", type=int, help="Maximum new answers per group this invocation")
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size <= 0:
        parser.error("Choose a positive batch size")
    if not 1 <= args.model_port <= 65535:
        parser.error("Invalid loopback model port")
    pipeline_module.LLM_URL = f"http://127.0.0.1:{args.model_port}/v1/chat/completions"
    args.score_only = False
    policy = json.loads(args.policy.read_text("utf-8"))
    delta = policy["chosen_gap_delta"]
    configs = {TOP1: PipelineConfig(top_k=1), TOP4: PipelineConfig(top_k=4),
               "hybrid_adaptive": PipelineConfig(top_k=4, adaptive_gap_delta=delta)}
    names = list(dict.fromkeys(args.configs.split(",")))
    if not set(names) <= configs.keys() or not 0 < delta <= 2:
        parser.error("Invalid config or threshold")
    assets = args.assets_dir
    data = assets / "data/cmrc2018"
    gold_path = args.gold or data / "eval/test.jsonl"
    questions = split_questions(load_records(gold_path), set(policy["calibration_ids"]), args.include_smoke)
    out = args.output or assets / "experiments/p3-generation"
    kb = data / "knowledge/full"
    embedder = assets / "runtime/storage/models/MintplexLabs/multilingual-e5-small"
    manifest = {"gold": fingerprint([gold_path]), "policy": fingerprint([args.policy]),
                "knowledge": fingerprint(kb.glob("*.txt")), "configs": names,
                "include_smoke": args.include_smoke, "count": len(questions),
                "model_port": args.model_port, "pipeline": fingerprint(Path(__file__).with_name("rag").glob("*.py"))}
    pipeline = None

    def factory(config):
        nonlocal pipeline
        if pipeline is None:
            pipeline = RagPipeline(kb, embedder, config=config, index_dir=assets / "runtime/e5-cache")
        pipeline.config = config
        return pipeline

    with run_lock(out):
        run = out / "run.json"
        if run.exists() and json.loads(run.read_text("utf-8")) != manifest:
            parser.error("Inputs changed. Use a different --output directory.")
        write_json(run, manifest)
        summary = {}
        for name in names:
            summary[name], _ = run_config(name, configs[name], factory, questions, out, {}, args)
        write_json(out / "summary.json", summary)
        write_comparison(out / "comparison.csv", summary)


if __name__ == "__main__":
    main()
