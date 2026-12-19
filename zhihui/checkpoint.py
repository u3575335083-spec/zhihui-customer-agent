"""Single-file, pickle-free recovery at completed AdamW update boundaries."""
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from safetensors import safe_open
from safetensors.torch import save_file
import torch


def encode(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)


def fingerprint(args, rows, model, tokenizer):
    """Bind the ordered samples, tokenizer, base model and training recipe."""
    from .qwen import CODES, PREFIX, SYSTEM

    base = Path(args.model)
    if base.is_dir():
        digest = hashlib.sha256()
        for path in sorted(base.iterdir()):
            if path.suffix not in {".safetensors", ".json", ".txt", ".jinja", ".model"}:
                continue
            digest.update(path.name.encode())
            with path.open("rb") as src:
                for block in iter(lambda: src.read(4 * 1024 * 1024), b""):
                    digest.update(block)
        identity = digest.hexdigest()
    else:
        identity = [args.model, getattr(model.config, "_commit_hash", None)]

    dataset = hashlib.sha256()
    for row in rows:
        dataset.update(encode([row["message"], row["intent"]]).encode() + b"\n")
    prompt = encode([CODES, PREFIX, SYSTEM, tokenizer.chat_template, tokenizer.eos_token_id])
    return {
        "base": identity,
        "device": str(model.device),
        "dataset": dataset.hexdigest(),
        "prompt": hashlib.sha256(prompt.encode()).hexdigest(),
        "packages": {name: version(name) for name in ("torch", "transformers", "peft")},
        **{key: getattr(args, key) for key in
           ("lr", "rank", "seed", "accumulate", "qlora", "unsloth", "last_layers", "threads")},
    }


def trainables(net, optimizer):
    pairs = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
    groups = optimizer.param_groups
    if (not isinstance(optimizer, torch.optim.AdamW) or len(groups) != 1
            or [id(p) for _, p in pairs] != [id(p) for p in groups[0]["params"]]):
        raise ValueError("Expected one ordered AdamW group with all trainable parameters")
    return pairs


def rng(device):
    state = {"cpu_rng": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda_rng"] = torch.cuda.get_rng_state(device)
    return state


def checksum(header, tensors):
    digest = hashlib.sha256(header.encode())
    for key, tensor in sorted(tensors.items()):
        digest.update(encode([key, str(tensor.dtype), list(tensor.shape)]).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def save(path, net, optimizer, config, history):
    pairs = trainables(net, optimizer)
    tensors = rng(pairs[0][1].device)
    for name, p in pairs:
        tensors["weight." + name] = p.detach().cpu().contiguous()
        for key in ("step", "exp_avg", "exp_avg_sq"):
            tensors[key + "." + name] = optimizer.state[p][key].detach().cpu().contiguous()
    header = encode(dict(schema=1, config=config, completed=len(history), metrics=history))
    metadata = {"header": header, "sha256": checksum(header, tensors)}
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".partial") as tmp:
        staged = Path(tmp.name)
    try:
        save_file(tensors, str(staged), metadata=metadata)
        with staged.open("rb+") as file:
            os.fsync(file.fileno())
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def restore(path, net, optimizer, config, target):
    pairs = trainables(net, optimizer)
    device = pairs[0][1].device
    expected = rng(device)
    for name, p in pairs:
        expected["step." + name] = torch.zeros((), dtype=torch.float32)
        for key in ("weight", "exp_avg", "exp_avg_sq"):
            expected[key + "." + name] = p
    with safe_open(str(path), framework="pt", device="cpu") as src:
        metadata = src.metadata() or {}
        if set(src.keys()) != set(expected) or not {"header", "sha256"} <= metadata.keys():
            raise ValueError("Invalid checkpoint. Use a training snapshot, not an inference adapter.")
        header = json.loads(metadata["header"])
        if header.get("schema") != 1 or header.get("config") != config:
            raise ValueError("Model, training data, prompt, dependencies or training arguments changed")
        step = header["completed"]
        history = header["metrics"]
        if type(step) is not int or not 0 < step <= target or len(history) != step:
            raise ValueError("Invalid step count. --steps is the total target, not remaining steps.")
        for i, item in enumerate(history, start=1):
            if item["step"] != i or not all(math.isfinite(item[k]) for k in ("loss", "grad_norm", "seconds")):
                raise ValueError("Invalid metric history")
        tensors = {}
        for key, ref in expected.items():
            t = src.get_tensor(key)
            if t.shape != ref.shape or t.dtype != ref.dtype or not torch.isfinite(t).all():
                raise ValueError(f"Invalid tensor: {key}")
            if key.startswith("step.") and t.item() != step:
                raise ValueError("Inconsistent optimizer step")
            tensors[key] = t
        if checksum(metadata["header"], tensors) != metadata["sha256"]:
            raise ValueError("Checkpoint integrity check failed")

        # Keep the fresh optimizer settings. Never deserialize Python objects or
        # accept an optimizer class, hyperparameters or callable from the file.
        state = optimizer.state_dict()
        for index, (name, _) in enumerate(pairs):
            state["state"][index] = {k: tensors[k + "." + name].clone()
                                     for k in ("step", "exp_avg", "exp_avg_sq")}
        optimizer.load_state_dict(state)
        with torch.no_grad():
            for name, p in pairs:
                p.copy_(tensors["weight." + name])
        torch.set_rng_state(tensors["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(tensors["cuda_rng"], device=device)
    return history
