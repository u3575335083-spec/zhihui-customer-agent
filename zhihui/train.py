"""Small-batch Qwen3 LoRA/QLoRA SFT. Run python -m zhihui.train --help."""
import argparse
import json
import math
from pathlib import Path
from time import monotonic

from .data import CODES, read_rows


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="Local Qwen3 directory or model ID")
    p.add_argument("--output", type=Path, default=Path("runtime/lora"))
    p.add_argument("--data", type=Path, help="JSONL with message and intent, defaults to synthetic data")
    p.add_argument("--steps", type=int, default=10, help="Total optimizer updates, including resumed steps")
    p.add_argument("--checkpoint-every", type=int, default=0,
                   help="Refresh checkpoints/latest.safetensors every N updates and at completion")
    p.add_argument("--resume", type=Path, help="Resume from a trusted training snapshot")
    p.add_argument("--preflight", action="store_true", help="Check dependencies and CUDA locally then exit")
    p.add_argument("--accumulate", type=int, default=1, help="One sequence per micro-batch")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--last-layers", type=int, default=0, help="Restrict LoRA to final N layers (0 = all)")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    p.add_argument("--qlora", action="store_true", help="CUDA NF4 via bitsandbytes")
    p.add_argument("--unsloth", action="store_true", help="Use optional Unsloth backend on CUDA")
    args = p.parse_args()
    if min(args.steps, args.accumulate, args.rank, args.threads) < 1 or args.lr <= 0 or args.last_layers < 0:
        p.error("Steps, accumulation, rank, threads and LR must be positive. Layers must be >= 0.")
    if not math.isfinite(args.lr) or args.checkpoint_every < 0:
        p.error("Expected a finite LR and a nonnegative checkpoint interval")
    if args.resume and not args.resume.is_file():
        p.error("Supply an existing training snapshot with --resume")
    if args.unsloth and (args.device == "cpu" or args.last_layers):
        p.error("Unsloth path requires CUDA and LoRA in all blocks.")
    return args


def setup(args):
    if args.unsloth:
        from unsloth import FastLanguageModel

        net, tok = FastLanguageModel.from_pretrained(
            model_name=args.model, max_seq_length=2048, load_in_4bit=args.qlora,
        )
        net = FastLanguageModel.get_peft_model(
            net, r=args.rank, target_modules=["q_proj", "v_proj"],
            lora_alpha=args.rank * 2, lora_dropout=0, bias="none",
            use_gradient_checkpointing="unsloth", random_state=args.seed,
        )
        FastLanguageModel.for_training(net)
        return net, tok

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from .qwen import load_base

    net, tok = load_base(args.model, args.device, args.qlora)
    total = net.config.num_hidden_layers
    if args.last_layers > total:
        raise ValueError(f"Base has only {total} blocks")
    if args.qlora:
        net = prepare_model_for_kbit_training(net, use_gradient_checkpointing=True)
    config = LoraConfig(
        r=args.rank, lora_alpha=args.rank * 2, target_modules=["q_proj", "v_proj"],
        layers_to_transform=list(range(total-args.last_layers, total)) if args.last_layers else None,
        lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
    )
    return get_peft_model(net, config), tok


def main():
    args = arguments()
    if args.preflight:
        from .preflight import inspect_environment
        report = inspect_environment(args)
        print(json.dumps(report, indent=2))
        raise SystemExit(1 if report["errors"] else 0)
    if args.unsloth:
        import unsloth  # noqa: F401  must precede transformers / peft
    import torch
    from .qwen import code_ids, prepare

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rows = read_rows(args.data, args.seed)
    samples = len(rows)
    net, tok = setup(args)
    net.config.use_cache = False
    net.train()
    net.print_trainable_parameters()
    ids = dict(zip(CODES.values(), code_ids(tok)))
    ending = tok.encode('"}', add_special_tokens=False) + [tok.eos_token_id]
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)
    metrics = []
    if args.checkpoint_every or args.resume:
        from . import checkpoint

        config = checkpoint.fingerprint(args, rows, net, tok)
        destination = args.output / "checkpoints" / "latest.safetensors"
        if args.resume:
            metrics = checkpoint.restore(args.resume, net, opt, config, args.steps)
            print(f"Restored {len(metrics)} of {args.steps} updates", flush=True)
    elapsed = metrics[-1]["seconds"] if metrics else 0
    t0 = monotonic()
    for step in range(len(metrics), args.steps):
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for n in range(args.accumulate):
            row = rows[(step * args.accumulate + n) % samples]
            prompt = prepare(tok, row["message"])
            answer = [ids[row["intent"]]] + ending
            x = torch.tensor([prompt + answer], device=net.device)
            y = torch.tensor([[-100] * len(prompt) + answer], device=net.device)
            loss = net(input_ids=x, labels=y).loss / args.accumulate
            if not torch.isfinite(loss):
                raise ArithmeticError("Non-finite loss, adapter not saved")
            loss.backward()
            loss_sum += float(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        metric = dict(step=step+1, loss=round(loss_sum, 5), grad_norm=round(float(norm), 5),
                      seconds=round(elapsed + monotonic() - t0, 2))
        if step == 0 or step == args.steps-1 or (step+1) % 10 == 0:
            print(json.dumps(metric), flush=True)
        metrics.append(metric)
        if args.checkpoint_every and ((step + 1) % args.checkpoint_every == 0 or step + 1 == args.steps):
            checkpoint.save(destination, net, opt, config, metrics)
            print(f"Saved training snapshot after step {step + 1}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    net.save_pretrained(str(args.output), safe_serialization=True)
    (args.output / "metrics.json").write_text(json.dumps({
        "samples": samples, "accumulate": args.accumulate, "rank": args.rank,
        "learning_rate": args.lr, "seed": args.seed, "steps": metrics,
    }, indent=2), encoding="utf-8")
    print("Saved adapter to", args.output)


if __name__ == "__main__":
    main()
