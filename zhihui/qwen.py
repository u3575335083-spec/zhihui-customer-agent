"""LoRA-compatible Qwen planner shared by SFT, evaluation and online routing."""
import json
from pathlib import Path
from threading import Lock

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from .data import CODES, LABELS

TEMPLATE = Environment(
    loader=FileSystemLoader(Path(__file__).parent / "prompts"), undefined=StrictUndefined,
).get_template("intent.jinja2")
SYSTEM = TEMPLATE.render(labels={k: LABELS[v] for k, v in CODES.items()})
PREFIX = '{"task":"'


def prepare(tokenizer, text):
    # Encode the fixed prefix separately so the single decision token has the
    # exact same context at training and inference, regardless of BPE merges.
    turns = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text[:256]}]
    tokens = tokenizer.apply_chat_template(
        turns, tokenize=True, add_generation_prompt=True, enable_thinking=False,
    )
    return tokens + tokenizer.encode(PREFIX, add_special_tokens=False)


def code_ids(tokenizer):
    tokens = [tokenizer.encode(code, add_special_tokens=False) for code in CODES]
    if any(len(t) != 1 for t in tokens) or len({t[0] for t in tokens}) != len(CODES):
        raise ValueError("Qwen tokenizer required: each routing code must be one distinct token.")
    return [t[0] for t in tokens]


def load_base(model, device="auto", four_bit=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if four_bit and device != "cuda":
        raise ValueError("4-bit loading requires CUDA")
    dtype = torch.float32 if device == "cpu" else (
        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    )
    options = {"dtype": dtype, "device_map": {"": device}, "use_safetensors": True}
    if four_bit:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    tokenizer = AutoTokenizer.from_pretrained(model)
    return AutoModelForCausalLM.from_pretrained(model, **options), tokenizer


class QwenPlanner:
    """Constrained generation of one JSON enum, never arbitrary tool arguments."""

    def __init__(self, model, adapter=None, device="auto", four_bit=False):
        self.net, self.tokenizer = load_base(model, device, four_bit)
        if adapter:
            from peft import PeftModel

            if not (Path(adapter) / "adapter_model.safetensors").is_file():
                raise ValueError("Set QWEN_ADAPTER to a local safetensors adapter directory.")
            # Keep the adapter on the same device as the base. PEFT's automatic
            # redispatch may otherwise attempt disk offload on a busy CPU host.
            self.net = PeftModel.from_pretrained(
                self.net, adapter, is_trainable=False, device_map={"": str(self.net.device)}
            )
        self.net.eval()
        self.codes = code_ids(self.tokenizer)
        self.lock = Lock()
        self.name = "Qwen + LoRA" if adapter else "Qwen"

    def predict(self, text):
        import torch

        with self.lock, torch.inference_mode():
            enc = torch.tensor([prepare(self.tokenizer, text)], device=self.net.device)
            # Only the enum token is variable. The prefix is a prefill, the
            # suffix is constant. A forward pass is sufficient for decoding.
            logits = self.net(input_ids=enc, use_cache=False, logits_to_keep=1).logits[0, -1]
            scores = torch.softmax(logits[self.codes].float(), dim=-1)
            index = int(scores.argmax())
            code = list(CODES)[index]
            return {"intent": CODES[code], "command": json.loads(PREFIX + code + '"}'),
                    "score": round(float(scores[index]), 5)}
