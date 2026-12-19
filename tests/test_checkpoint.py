"""Recovery regression tests use a tiny local network. No model download required."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from zhihui.preflight import inspect_environment

HAS_MODEL = all(find_spec(k) for k in ("torch", "transformers", "peft", "safetensors"))
if HAS_MODEL:
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    from zhihui import checkpoint


@unittest.skipUnless(HAS_MODEL, "Install requirements-model.txt to run recovery tests")
class RecoveryTest(unittest.TestCase):
    def setUp(self):
        self.start_rng = torch.get_rng_state()
        self.addCleanup(torch.set_rng_state, self.start_rng)
        torch.manual_seed(47)
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "latest.safetensors"
        self.model = torch.nn.Linear(5, 3)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        self.config = {"rank": 4, "dataset": "ordered sample hash"}
        self.history = [{"step": 1, "loss": 1.0, "grad_norm": 0.5, "seconds": 0.02}]
        self.update()
        self.save()

    def update(self):
        self.opt.zero_grad()
        out = self.model(torch.randn(2, 5))
        out.square().mean().backward()
        self.opt.step()

    def save(self):
        checkpoint.save(self.path, self.model, self.opt, self.config, self.history)

    def restore(self, **changes):
        return checkpoint.restore(self.path, self.model, self.opt, {**self.config, **changes}, 2)

    def test_identical_weights_optimizer_and_rng_after_restart(self):
        self.update()
        expected = [p.detach().clone() for p in self.model.parameters()]
        expected_state = self.opt.state_dict()["state"]
        self.model = torch.nn.Linear(5, 3)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        self.assertEqual(self.restore(), self.history)
        self.update()
        for a, b in zip(expected, self.model.parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))
        for ident, state in self.opt.state_dict()["state"].items():
            for key, tensor in state.items():
                self.assertTrue(torch.equal(tensor, expected_state[ident][key]))

    def test_reject_mismatched_configuration_or_invalid_target(self):
        for change in ({"rank": 8}, {"dataset": "different"}):
            with self.assertRaisesRegex(ValueError, "changed"):
                self.restore(**change)
        with self.assertRaisesRegex(ValueError, "total target"):
            checkpoint.restore(self.path, self.model, self.opt, self.config, 0)

    def test_digest_rejects_modified_weight_without_mutating_model(self):
        with safe_open(str(self.path), framework="pt") as checkpoint_file:
            metadata = checkpoint_file.metadata()
        source = load_file(str(self.path))
        source["weight.bias"] = source["weight.bias"] + 1
        changed = self.path.with_name("modified.safetensors")
        save_file(source, str(changed), metadata=metadata)
        before = self.model.bias.detach().clone()
        with self.assertRaisesRegex(ValueError, "integrity"):
            checkpoint.restore(changed, self.model, self.opt, self.config, 2)
        self.assertTrue(torch.equal(self.model.bias, before))

    def test_failed_write_preserves_last_snapshot(self):
        previous = self.path.read_bytes()
        with patch.object(checkpoint, "save_file", side_effect=OSError("no space")):
            with self.assertRaises(OSError):
                self.save()
        self.assertEqual(previous, self.path.read_bytes())
        self.assertEqual(list(self.path.parent.glob("*.partial")), [])
        self.restore()

    def test_order_and_base_content_are_part_of_fingerprint(self):
        model = SimpleNamespace(device="cpu")
        tokenizer = SimpleNamespace(chat_template="demo", eos_token_id=0)
        rows = [{"message": "你好", "intent": "hello"}, {"message": "查单", "intent": "order"}]
        args = SimpleNamespace(model=self.folder.name, lr=.01, rank=4, seed=42, accumulate=1,
                               qlora=False, unsloth=False, last_layers=2, threads=2)
        ref = checkpoint.fingerprint(args, rows, model, tokenizer)
        self.assertNotEqual(ref, checkpoint.fingerprint(args, rows[::-1], model, tokenizer))
        (self.path.parent / "config.json").write_text("{}", encoding="utf-8")
        self.assertNotEqual(ref, checkpoint.fingerprint(args, rows, model, tokenizer))

    def test_preflight_cuda_qlora_refuses_cpu_only_environment(self):
        args = SimpleNamespace(model="Qwen/Qwen3-8B", device="cuda", qlora=True,
                               unsloth=False, data=None)
        with patch("torch.cuda.is_available", return_value=False):
            report = inspect_environment(args)
        self.assertTrue(any("CUDA" in msg for msg in report["errors"]))
        self.assertEqual(report["nominal_weight_floor_gib"], 3.73)
