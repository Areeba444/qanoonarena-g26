"""Run G26 DPO from a finished SFT adapter with persistent checkpoints."""

import argparse
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from tempfile import TemporaryDirectory
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness.common import Corpus, file_hash, load_config, read_jsonl

CHECKPOINT_FILES = (
    "adapter_config.json", "adapter_model.safetensors", "optimizer.pt",
    "scheduler.pt", "rng_state.pth", "trainer_state.json",
    "sft_reference/adapter_config.json", "sft_reference/adapter_model.safetensors",
)


def build_pairs(seed_file, seed):
    corpus_ids = sorted(Corpus().docs)
    rng = random.Random(seed)
    pairs = []
    for row in read_jsonl(seed_file):
        chosen = json.loads(row["chosen"][0]["content"])
        if row["abstain"]:
            wrong = rng.choice(corpus_ids)
            rejected = {"answer": f"This is covered by {wrong}.",
                        "citations": [wrong], "abstain": False}
        else:
            gold = {citation.split("@", 1)[0] for citation in row["gold_citations"]}
            acts = {citation.split("-", 1)[0] for citation in gold} - {"SHC"}
            others = [doc for doc in corpus_ids if doc.split("@", 1)[0] not in gold]
            same_act = [doc for doc in others if doc.split("-", 1)[0] in acts]
            rejected = dict(chosen, citations=[rng.choice(same_act or others)])
        pairs.append({"prompt": row["prompt"], "chosen": row["chosen"],
                      "rejected": [{"role": "assistant", "content": json.dumps(
                          rejected, ensure_ascii=False)}]})
    return pairs


def complete_checkpoint(path):
    if not all((path / name).is_file() and (path / name).stat().st_size
               for name in CHECKPOINT_FILES):
        return False
    try:
        step = int(path.name.removeprefix("checkpoint-"))
        state = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
        return state["global_step"] == step and 0 < step <= state["max_steps"]
    except (ValueError, KeyError, TypeError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="Persistent directory containing a1 and data_sft.dpo_seed.jsonl")
    parser.add_argument("--stop-after-step", type=int,
                        help="Save and stop at this optimizer step without changing the schedule")
    parser.add_argument("--restore-drive-step", type=int,
                        help="Restore this checkpoint from the configured Google Drive backup")
    args = parser.parse_args()
    if args.stop_after_step is not None and args.stop_after_step < 1:
        parser.error("--stop-after-step must be positive")
    run_dir = args.run_dir.resolve()
    source = run_dir / "a1"
    seed_file = run_dir / "data_sft.dpo_seed.jsonl"
    if not all((source / name).is_file() and (source / name).stat().st_size
               for name in ("adapter_config.json", "adapter_model.safetensors")):
        parser.error("Complete SFT and confirm that its exported a1 adapter is present")
    if not seed_file.is_file():
        parser.error("The original training-only data_sft.dpo_seed.jsonl is missing")

    from importlib.metadata import version

    import torch
    from datasets import Dataset
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
    from trl import DPOConfig, DPOTrainer

    if version("trl") != "0.26.2" or version("transformers") != "4.57.6":
        raise RuntimeError("Install trl==0.26.2 and transformers==4.57.6 in the DPO runtime")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    cfg = load_config()
    training = cfg["training"]
    seed = cfg["seeds"][0]
    base_id = cfg["model"]["base_model"]
    if json.loads((source / "adapter_config.json").read_text())["base_model_name_or_path"] != base_id:
        raise RuntimeError("SFT adapter base model does not match harness/config.yaml")
    pairs = build_pairs(seed_file, seed)
    if not pairs:
        raise RuntimeError("No DPO pairs were built")
    pair_file = run_dir / "data_dpo.jsonl"
    pair_file.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pairs),
                         encoding="utf-8")
    subprocess.run([sys.executable, "-m", "harness.leakage_check", str(pair_file)],
                   cwd=ROOT, check=True)

    output = run_dir / "dpo"
    output.mkdir(exist_ok=True)
    identity = {"sft_adapter": file_hash(source), "pairs": file_hash(pair_file),
                "training": training, "seed": seed,
                "versions": {name: version(name) for name in
                             ("torch", "trl", "transformers", "peft", "accelerate", "bitsandbytes")}}
    identity_path = output / "run_config.json"
    candidates = [p for p in output.glob("checkpoint-*") if p.name.removeprefix("checkpoint-").isdigit()]
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise RuntimeError("DPO inputs or package versions changed since the previous launch")
    elif candidates:
        raise RuntimeError("Existing checkpoints have no run configuration")
    else:
        identity_path.write_text(json.dumps(identity, indent=2), encoding="utf-8")
    drive_remote = os.environ.get("G26_DRIVE_BACKUP_REMOTE")
    restore_step = args.restore_drive_step
    if restore_step is not None:
        if not drive_remote or restore_step < 1:
            parser.error("--restore-drive-step requires a positive step and configured Drive backup")
    elif drive_remote:
        root = drive_remote.rstrip("/")
        folders = subprocess.check_output(
            ["rclone", "lsf", "--dirs-only", root], text=True
        ).splitlines()
        local_step = max(
            (int(path.name.removeprefix("checkpoint-")) for path in candidates
             if complete_checkpoint(path)), default=0)
        remote_steps = sorted(
            (int(name[len("checkpoint-"):-1]) for name in folders
             if name.startswith("checkpoint-") and name.endswith("/")
             and name[len("checkpoint-"):-1].isdigit()), reverse=True)
        print(f"Scanning Drive checkpoint folders: {remote_steps}; latest complete local: {local_step}",
              flush=True)
        for step in remote_steps:
            if step <= local_step:
                break
            remote = f"{root}/checkpoint-{step}"
            entries = json.loads(subprocess.check_output(
                ["rclone", "lsjson", "--recursive", "--files-only", remote], text=True))
            present = {entry["Path"] for entry in entries if entry["Size"] > 0}
            if not set(CHECKPOINT_FILES).issubset(present):
                print(f"Skipping incomplete Drive checkpoint: {remote}", flush=True)
                continue
            state = json.loads(subprocess.check_output(
                ["rclone", "cat", f"{remote}/trainer_state.json"], text=True))
            if state.get("global_step") != step or step > state.get("max_steps", 0):
                print(f"Skipping Drive checkpoint with mismatched trainer state: {remote}", flush=True)
                continue
            restore_step = step
            break

    if restore_step is not None:
        target = output / f"checkpoint-{restore_step}"
        if not complete_checkpoint(target):
            remote = f"{drive_remote.rstrip('/')}/{target.name}"
            with TemporaryDirectory(prefix=".restore-", dir=output) as temporary:
                staged = Path(temporary) / target.name
                subprocess.run(["rclone", "copy", remote, str(staged)], check=True)
                if not complete_checkpoint(staged):
                    raise RuntimeError(f"Incomplete Drive checkpoint or mismatched trainer state: {remote}")
                subprocess.run(["rclone", "check", "--download", str(staged), remote], check=True)
                if target.exists():
                    target.rename(output / f".incomplete-{target.name}-{uuid4().hex}")
                staged.rename(target)
            if target not in candidates:
                candidates.append(target)
            print(f"Restored and verified Google Drive checkpoint: {target}", flush=True)

    latest = max((path for path in candidates if complete_checkpoint(path)),
                 key=lambda path: int(path.name.removeprefix("checkpoint-")), default=None)
    if candidates and latest is None:
        raise RuntimeError("Existing DPO checkpoints are incomplete")

    def backup_to_drive(checkpoint):
        if drive_remote is None:
            return
        root = drive_remote.rstrip("/")
        remote = f"{root}/{checkpoint.name}"
        folders = subprocess.check_output(
            ["rclone", "lsf", "--dirs-only", root], text=True
        ).splitlines()
        if f"{checkpoint.name}/" in folders:
            subprocess.run(["rclone", "check", "--download", str(checkpoint), remote], check=True)
        else:
            staged = f"{root}/_uploading/{checkpoint.name}-{uuid4().hex}"
            subprocess.run(["rclone", "copy", str(checkpoint), staged], check=True)
            subprocess.run(["rclone", "check", "--download", str(checkpoint), staged], check=True)
            subprocess.run(["rclone", "moveto", staged, remote], check=True)
        print(f"Verified Google Drive backup: {remote}", flush=True)

    if latest is not None:
        backup_to_drive(latest)

    paused = False
    if latest and args.stop_after_step is not None:
        saved_step = json.loads((latest / "trainer_state.json").read_text())["global_step"]
        if args.stop_after_step <= saved_step:
            parser.error(f"--stop-after-step must be greater than saved step {saved_step}")

    class CheckTraining(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            nonlocal paused
            if stop_after_step == state.global_step < state.max_steps:
                paused = True
                control.should_log = True
                control.should_save = True
                control.should_training_stop = True
            if state.global_step == 1:
                control.should_log = True
                control.should_save = True

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                for key in ("loss", "grad_norm", "rewards/margins"):
                    if key in logs and not math.isfinite(logs[key]):
                        raise FloatingPointError(f"Non-finite {key} at step {state.global_step}")

        def on_save(self, args, state, control, **kwargs):
            checkpoint = output / f"checkpoint-{state.global_step}"
            if not complete_checkpoint(checkpoint):
                raise RuntimeError(f"Incomplete checkpoint: {checkpoint}")
            print(f"Verified checkpoint: {checkpoint}", flush=True)
            backup_to_drive(checkpoint)

    # SFT loads the pinned base tokenizer and only fills a missing pad token.
    # The exported tokenizer config can use a newer Transformers schema.
    stop_after_step = args.stop_after_step
    tokenizer = AutoTokenizer.from_pretrained(base_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float32, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(
        base_id, quantization_config=quantization, device_map={"": 0}, dtype=torch.float32)
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base)
    model = PeftModel.from_pretrained(base, source, is_trainable=True)
    model.load_adapter(source, adapter_name="sft_reference", is_trainable=False)
    model.set_adapter("default")
    config = DPOConfig(
        output_dir=str(output), num_train_epochs=1, learning_rate=training["dpo_learning_rate"],
        beta=training["dpo_beta"], max_length=training["max_seq_len"],
        max_prompt_length=training["max_seq_len"] - 256, truncation_mode="keep_end",
        per_device_train_batch_size=1, gradient_accumulation_steps=8,
        logging_steps=10, save_strategy="steps", save_steps=10, save_total_limit=2,
        save_only_model=False, model_adapter_name="default", ref_adapter_name="sft_reference",
        fp16=False, bf16=False, logging_nan_inf_filter=False, gradient_checkpointing=True,
        seed=seed, report_to="none",
    )
    trainer = DPOTrainer(model=model, args=config, processing_class=tokenizer,
                         train_dataset=Dataset.from_list(pairs).shuffle(seed=seed),
                         callbacks=[CheckTraining()])
    for index, row in enumerate(trainer.train_dataset):
        if (not row["prompt_input_ids"] or not row["chosen_input_ids"]
                or not row["rejected_input_ids"]
                or row["chosen_input_ids"] == row["rejected_input_ids"]):
            raise RuntimeError(f"Invalid tokenized preference pair at row {index}")
    print(f"{len(pairs)} preference pairs on {torch.cuda.get_device_name(0)}", flush=True)
    print(f"Resuming: {latest}" if latest else "Starting checkpointed DPO", flush=True)
    started = time.monotonic()
    trainer.train(resume_from_checkpoint=str(latest) if latest else None)
    if paused:
        print(f"DPO paused at step {trainer.state.global_step}. Save the notebook outputs before resuming.",
              flush=True)
        return
    export = run_dir / "a2"
    trainer.model.save_pretrained(export, selected_adapters=["default"])
    tokenizer.save_pretrained(export)
    records = trainer.state.log_history
    (run_dir / "dpo_training_info.json").write_text(json.dumps({
        **identity, "gpu": torch.cuda.get_device_name(0), "pairs_count": len(pairs),
        "last_segment_minutes": (time.monotonic() - started) / 60,
        "global_step": trainer.state.global_step, "log_history": records,
    }, indent=2), encoding="utf-8")
    import matplotlib.pyplot as plt

    for key, name in (("loss", "dpo_loss"), ("rewards/margins", "dpo_margin")):
        points = [(record["step"], record[key]) for record in records if key in record]
        if points:
            figure, axes = plt.subplots()
            axes.plot(*zip(*points))
            axes.set(xlabel="Optimizer step", ylabel=key, title=name.replace("_", " ").upper())
            figure.savefig(run_dir / f"{name}.png", dpi=150, bbox_inches="tight")
            plt.close(figure)
    print(f"DPO done. A2 adapter saved to {export}", flush=True)


if __name__ == "__main__":
    main()
