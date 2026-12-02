"""Run the fixed G26 experiment matrix and verify generated output."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness.common import file_hash, load_config, read_jsonl
from harness.trace_export import check_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--questions", type=Path)
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    if (args.split == "test") != (args.questions is not None):
        parser.error("--questions is required for test and prohibited for dev")
    cfg = load_config()
    questions = (args.questions or ROOT / cfg["paths"]["data_dir"] / "dev.jsonl").resolve()
    sessions = read_jsonl(questions)
    if args.split == "test" and len(sessions) != 371:
        parser.error("Expected the official 371-conversation secret file")
    expected = {
        (session["session_id"], turn)
        for session in sessions for turn in range(1, len(session["turns"]) + 1)
    }
    configs = [("M0", "A0"), ("M2", "A0")]
    if not args.baseline_only:
        if args.adapter_path is None:
            parser.error("point --adapter-path to the exported A2 adapter directory")
        args.adapter_path = args.adapter_path.resolve()
        if not all((args.adapter_path / name).is_file() for name in
                   ("adapter_config.json", "adapter_model.safetensors")):
            parser.error("missing adapter_config.json or adapter_model.safetensors")
        configs += [("M0", "A2"), ("M2", "A2")]

    results = ROOT / cfg["paths"]["results_dir"]
    traces = (ROOT / cfg["paths"]["traces_dir"]).resolve()
    results.mkdir(exist_ok=True)
    provenance = results / f"G26_{args.split}_input.sha256"
    question_hash = file_hash(questions)
    if provenance.exists():
        if provenance.read_text().strip() != question_hash:
            raise RuntimeError("Question file changed. Use a fresh output directory.")
    else:
        if any(results.glob(f"G26_*_{args.split}_s*.json")):
            raise RuntimeError("Existing runs have no recorded question-file hash")
        provenance.write_text(question_hash + "\n", encoding="ascii")
    adapter_hash = None if args.baseline_only else file_hash(args.adapter_path)
    run_ids = []
    for memory, adapter in configs:
        for seed in cfg["seeds"]:
            stem = f"G26_{memory}+{adapter}_{args.split}_s{seed}"
            manifest = results / f"{stem}.json"
            predictions = results / f"{stem}.pred.jsonl"
            if not manifest.exists():
                for partial in traces.glob(f"{stem}_*.jsonl"):
                    incomplete = traces.parent / "interrupted_traces"
                    incomplete.mkdir(exist_ok=True)
                    partial.replace(incomplete / partial.name)
                cmd = [
                    sys.executable, "-m", "harness.evaluate", "--group", "G26",
                    "--memory", memory, "--adapter", adapter, "--split", args.split,
                    "--seed", str(seed), "--backend", "hf",
                ]
                if args.questions:
                    cmd += ["--questions", str(questions)]
                if adapter == "A2":
                    cmd += ["--adapter-path", str(args.adapter_path)]
                subprocess.run(cmd, cwd=ROOT, check=True)

            record = json.loads(manifest.read_text(encoding="utf-8"))
            if record["backend"] != "hf" or record["n_sessions"] != len(sessions):
                raise RuntimeError(f"{stem}: existing manifest is not a full HF run")
            if adapter == "A2":
                if record["adapter_hash"] != adapter_hash:
                    raise RuntimeError(f"{stem}: existing run used a different adapter")
            pred_keys = [(row["session_id"], row["turn"]) for row in read_jsonl(predictions)]
            if len(pred_keys) != len(expected) or set(pred_keys) != expected:
                raise RuntimeError(f"{stem}: prediction coverage differs from the question file")
            spans, errors = check_file(traces / f'{record["run_id"]}.jsonl')
            turn_count = sum(span["name"] == "turn" for span in spans)
            if errors or turn_count != len(expected):
                raise RuntimeError(f"{stem}: trace coverage failed: {errors}")
            run_ids.append(record["run_id"])
            print(f"Verified {stem}: {len(expected)} turns", flush=True)

    if not args.baseline_only:
        actual = {path.stem for path in traces.glob(f"G26_*_{args.split}_*.jsonl")}
        if actual != set(run_ids):
            raise RuntimeError("Unexpected trace files for this split. Archive them outside traces/ before export.")
        commands = ["harness.trace_export"]
        if any(turn.get("gold") for session in sessions for turn in session["turns"]):
            commands.append("harness.summarize")
        else:
            print("Blind split: predictions and traces exported. Scores require instructor gold labels.")
        for command in commands:
            subprocess.run(
                [sys.executable, "-m", command, "--group", "G26", "--split", args.split],
                cwd=ROOT, check=True,
            )


if __name__ == "__main__":
    main()
