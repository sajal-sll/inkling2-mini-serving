"""Prepare deterministic real-text workloads before allocating a GPU."""
import hashlib
import json
from pathlib import Path
from collections.abc import Mapping


def count_template_tokens(rendered):
    if isinstance(rendered, Mapping):
        rendered = rendered["input_ids"]
    if hasattr(rendered, "tolist"):
        rendered = rendered.tolist()
    if rendered and isinstance(rendered[0], list):
        if len(rendered) != 1:
            raise ValueError("Expected one rendered prompt")
        rendered = rendered[0]
    return len(rendered)


def prepare(config, destination):
    from datasets import load_dataset
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoTokenizer

    api = HfApi()
    revision = api.model_info(config["model"], revision=config.get("model_revision", "main")).sha
    dataset_revision = api.dataset_info("allenai/c4", revision=config.get("dataset_revision", "main")).sha
    model_path = snapshot_download(config["model"], revision=revision)
    print(f"Checkpoint cached at revision {revision}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    data = iter(load_dataset("allenai/c4", "en", split="validation", streaming=True,
                             revision=dataset_revision).shuffle(seed=config["seed"], buffer_size=1000))
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for target in config["input_lengths"]:
        print(f"Preparing {config['requests'] + config['warmup_requests']} prompts at {target} tokens", flush=True)
        with (destination / f"prompts-{target}.jsonl").open("w") as output:
            for index in range(config["requests"] + config["warmup_requests"]):
                ids, sources = [], []
                while len(ids) < target:
                    item = next(data)
                    text = item["text"]
                    ids.extend(tokenizer.encode(text + "\n\n", add_special_tokens=False))
                    sources.append(hashlib.sha256(text.encode()).hexdigest())
                # Re-tokenize the actual rendered messages; token boundaries can change
                # after decode/encode and chat templates add nonconstant overhead.
                n = max(1, target - 64)
                seen = set()
                for _ in range(128):
                    messages = [{"role": "user", "content": tokenizer.decode(ids[:n])}]
                    template_options = {"reasoning_effort": config["reasoning_effort"]} if "reasoning_effort" in config else {}
                    count = count_template_tokens(tokenizer.apply_chat_template(messages, tokenize=True,
                                                              add_generation_prompt=True, **template_options))
                    if count == target:
                        break
                    if n in seen:
                        raise ValueError(f"Cannot construct exact {target}-token prompt")
                    seen.add(n)
                    n += target - count
                    if not 0 < n <= len(ids):
                        raise ValueError(f"Chat template length adjustment failed: target={target}, count={count}, n={n}, source_tokens={len(ids)}")
                else:
                    raise ValueError("Prompt-length correction did not converge")
                output.write(json.dumps({"sample_id": f"c4-{target}-{index}",
                                         "messages": messages, "input_tokens": count,
                                         "source_sha256": sources}) + "\n")
    manifest = {"model": config["model"], "model_revision": revision,
                "model_path": model_path, "dataset": "allenai/c4", "dataset_revision": dataset_revision,
                "dataset_split": "en/validation", "dataset_license": "odc-by", "seed": config["seed"],
                "config": config}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Prepared workload: {destination}", flush=True)
    return manifest
