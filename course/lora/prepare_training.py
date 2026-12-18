"""Build the two LLaMA-Factory datasets outside the repository."""
from pathlib import Path
import json
import random
import shutil

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3] / "RAGAssets/data"
    data = (root / "cmrc2018/eval/train_sft.jsonl").read_text("utf-8").splitlines()
    if len(data) != 9086 or any(not json.loads(line)["question_id"].startswith("TRAIN_") for line in data):
        raise ValueError("Expected frozen CMRC2018 train_sft split")
    dest = root / "lora"
    dest.mkdir(exist_ok=True)
    shutil.copyfile(Path(__file__).with_name("dataset_info.json"), dest / "dataset_info.json")
    for name, rows in [("train", data), ("smoke", random.Random(42).sample(data, 200))]:
        (dest / (name + "_sft.jsonl")).write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(name, len(rows))
