"""Offline environment checks. Never download model files or allocate model weights."""
from importlib.metadata import PackageNotFoundError, version
import re


def inspect_environment(args):
    packages = ["torch", "transformers", "peft", "accelerate", "safetensors"]
    if args.qlora:
        packages.append("bitsandbytes")
    if args.unsloth:
        packages.append("unsloth")
    report = {"packages": {}, "errors": [], "warnings": []}
    for name in packages:
        try:
            report["packages"][name] = version(name)
        except PackageNotFoundError:
            report["errors"].append(f"Missing package: {name}")
    if "torch" not in report["packages"]:
        return report

    import torch

    has_cuda = torch.cuda.is_available()
    device = args.device if args.device != "auto" else ("cuda" if has_cuda else "cpu")
    report.update(device=device, cuda_runtime=torch.version.cuda)
    if device == "cpu" and (args.qlora or args.unsloth):
        report["errors"].append("QLoRA and Unsloth in this workflow require --device cuda")
    if device == "cuda" and not has_cuda:
        report["errors"].append("PyTorch cannot access a CUDA device. Check the torch wheel and driver.")
    if args.data and not args.data.is_file():
        report["errors"].append("Training JSONL file not found")

    # Deliberately a floor for nominal parameter storage, never a VRAM guarantee.
    match = re.search(r"(?i)qwen3-(\d+(?:\.\d+)?)b(?:$|[^a-z0-9])", args.model)
    floor = None
    if match:
        width = 0.5 if args.qlora else (2 if device == "cuda" else 4)
        floor = float(match.group(1)) * 1e9 * width
        report["nominal_weight_floor_gib"] = round(floor / 2**30, 2)
        report["warnings"].append("Nominal weight size excludes unquantized layers, gradients, "
                                  "activations, optimizer and runtime overhead.")
    if has_cuda and device == "cuda":
        free, total = torch.cuda.mem_get_info()
        report.update(gpu=torch.cuda.get_device_name(), free_gib=round(free / 2**30, 2),
                      total_gib=round(total / 2**30, 2), bf16=torch.cuda.is_bf16_supported())
        if floor and free <= floor:
            report["errors"].append("Available VRAM is below nominal weight storage.")
        elif floor and free < 2 * floor:
            report["warnings"].append("Limited headroom. Try a short pilot on the intended GPU.")
    return report
