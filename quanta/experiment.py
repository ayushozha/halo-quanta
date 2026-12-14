"""Rebuild recorded tables, train with Halo or evaluate the frozen adapter."""
import argparse
import hashlib
import itertools
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
MANIFEST = yaml.safe_load((ROOT.parent / "competition/submission.yaml").read_bytes())
PIN = json.loads((ROOT / "pins.json").read_bytes())
ORDERS = ["".join(p) for p in itertools.permutations("0123")]
SEEN = [s for s in ORDERS if s not in PIN["held_orders"]]


def check(path, sha):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"Hash mismatch for {path.name}")


def write(path, rows):
    with path.open("xb") as out:
        for row in rows:
            out.write((json.dumps(row, allow_nan=False) + "\n").encode())


def prompt(counts, order):
    keys = ["++", "+-", "-+", "--"]
    pairs = "\n".join(keys[int(i)] + " : " + str(counts[int(i)]) for i in order)
    return ("ETH Bell test. Alice setting 0. Recover Bob setting 0 or 1 from joint counts. "
            "Matching signs favor 0, opposite signs favor 1. Reply with one digit.\n" + pairs + "\nBob setting:")


def rebuild(source, dest):
    check(source, PIN["archive"])
    with zipfile.ZipFile(source) as z:
        events = np.loadtxt(z.open("ETH_repo_upload/main_dataset_all_events.txt"), skiprows=3,
                            delimiter=",", dtype=np.int8).reshape(256, 4096, 4)
    train, test = [], []
    for i, block in enumerate(events):
        for y in (0, 1):
            obs = block[(block[:, 0] == 0) & (block[:, 2] == y)]
            bins = 2 * (obs[:, 1] < 0) + (obs[:, 3] < 0).astype(int)
            if i < 128:
                start = 0
                for j, n in enumerate([16, 16, 64, 64, 128, 128]):
                    counts = np.bincount(bins[start:start+n], minlength=4).tolist()
                    train.append((counts, SEEN[(i*7+j*3) % 16], y))
                    start += n
            elif i >= 160:
                for n in (8, 16, 32, 64, 128, 256):
                    counts = np.bincount(bins[512:512+n], minlength=4).tolist()
                    test.append(dict(block=i, y=y, n=n, counts=counts))
    random.Random(107).shuffle(train)
    random.Random(108).shuffle(test)
    dest.mkdir(parents=True, exist_ok=True)
    for arm in ("fixed", "varied"):
        data = [dict(messages=[dict(role="user", content=prompt(c, s if arm == "varied" else "0123")),
                               dict(role="assistant", content=str(y))]) for c, s, y in train]
        write(dest / (arm + ".jsonl"), data)
        check(dest / (arm + ".jsonl"), PIN[arm])
    full = b"".join((json.dumps(t)+"\n").encode() for t in test)
    if hashlib.sha256(full).hexdigest() != PIN["original"]:
        raise ValueError("Archive reconstruction drift")
    write(dest / "eval.jsonl", (t for t in test if t["n"] == 256))


def read(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def verify(data):
    for arm in ("fixed", "varied", "eval"):
        check(data / (arm + ".jsonl"), PIN[arm])
    rows = read(data / "eval.jsonl")
    if len(rows) != 192 or any(sum(r["counts"]) != 256 for r in rows):
        raise ValueError("Wrong evaluation population")
    return rows


def evaluate(data, adapter, dest, repeats):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = verify(data)
    if adapter.is_file():
        raise ValueError("Pass the adapter directory")
    check(adapter / "adapter_model.safetensors", PIN["weights"])
    check(adapter / "adapter_config.json", PIN["config"])
    source = MANIFEST["extra"]["model"]
    tok = AutoTokenizer.from_pretrained(source, revision=PIN["revision"], padding_side="left")
    net = AutoModelForCausalLM.from_pretrained(source, revision=PIN["revision"], dtype=torch.bfloat16,
                                               attn_implementation="sdpa")
    net = PeftModel.from_pretrained(net, str(adapter)).to("cuda").eval()
    digits = [tok.encode(c, add_special_tokens=False)[0] for c in "01"]
    questions = []
    for r in rows:
        for s in ORDERS:
            text = tok.apply_chat_template([dict(role="user", content=prompt(r["counts"], s)),
                                            dict(role="assistant", content="Z")], tokenize=False)
            prefix, sep, end = text.rpartition("Z")
            if not sep or end.strip() != tok.eos_token:
                raise ValueError("Chat template changed")
            questions.append(prefix)
    truth = np.array([r["y"] for r in rows])[:, None]
    print("GPU", torch.cuda.get_device_name(), flush=True)
    for rep in range(repeats):
        for arm in ("base", "varied"):
            start = time.monotonic()
            predictions = []
            with torch.inference_mode(), (net.disable_adapter() if arm == "base" else torch.no_grad()):
                for i in range(0, len(questions), 96):
                    batch = tok(questions[i:i+96], add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
                    logits = net(**batch, logits_to_keep=1, use_cache=False).logits[:, -1, digits].float()
                    if not torch.isfinite(logits).all():
                        raise ValueError("Invalid logits")
                    predictions.extend(logits.tolist())
            write(dest / f"{arm}-{rep}.jsonl", predictions)
            hits = np.argmax(predictions, axis=1).reshape(-1, 24) == truth
            print(json.dumps(dict(arm=arm, repeat=rep+1, correct=int(hits.sum()), views=int(hits.size),
                                  accuracy=float(hits.mean()), all_orders=int(hits.all(1).sum()),
                                  seconds=round(time.monotonic()-start, 3))), flush=True)


def location(key):
    from huggingface_hub import snapshot_download

    value = MANIFEST["finetune"][key]
    if not value:
        raise ValueError(f"Private staging requires --{key} with a local directory")
    kind = "dataset" if key == "dataset" else "model"
    repo = value.removeprefix("https://huggingface.co/").removeprefix("datasets/")
    return Path(snapshot_download(repo_id=repo, repo_type=kind, token=False,
                                  allow_patterns=["*.jsonl", "adapter_config.json", "adapter_model.safetensors"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["build", "train", "eval"])
    for key in ["archive", "dataset", "checkpoint", "output"]:
        parser.add_argument("--"+key, type=Path)
    parser.add_argument("--arm", choices=["fixed", "varied"], default="varied")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    out = (args.output or Path(tempfile.mkdtemp(prefix="quanta-"))).resolve()
    if out.is_relative_to(ROOT.parent):
        parser.error("Choose an output outside the checkout")
    out.mkdir(parents=True, exist_ok=True)
    print("Output", out, flush=True)
    if args.action == "build":
        if not args.archive:
            parser.error("Supply --archive with the original ETH ZIP")
        rebuild(args.archive, out)
        return
    data = args.dataset or location("dataset")
    if args.action == "eval":
        evaluate(data, args.checkpoint or location("checkpoint"), out, args.repeats)
        return
    verify(data)
    cfg = yaml.safe_load((ROOT / "recipe.yaml").read_bytes())
    cfg.update(model_name_or_path=MANIFEST["extra"]["model"], model_revision=PIN["revision"],
               output_dir=str(out / "weights"),
               dataset=[str((data / (args.arm + ".jsonl")).resolve())])
    job = out / "job.yaml"
    job.write_text(yaml.safe_dump(cfg))
    env = dict(os.environ, HALO_DATASET_NUM_PROC="1", HALO_DATA_ROOT=str(out), WANDB_MODE="disabled",
               PYTHONPATH=str(ROOT.parent), HF_DATASETS_CACHE=str(out / "cache"))
    subprocess.run([sys.executable, "scripts/training/sft.py", str(job)], cwd=ROOT.parent, env=env, check=True)


if __name__ == "__main__":
    main()
