"""Offline environment check. No checkpoint weights, generation or optimizer steps."""
import inspect
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", WANDB_DISABLED="true")

import torch
import torchvision
from PIL import Image
from peft import LoraConfig, get_peft_model
from qwen_vl_utils import process_vision_info
from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration
from trl import GRPOConfig, GRPOTrainer
from trl.trainer.grpo_trainer import (
    add_response_schema, is_chat_template_prefix_preserving, supports_tool_calling,
)

root = Path(__file__).resolve().parents[1]
model_path = Path(os.getenv("MODEL_PATH", root / "models/Qwen3-VL-4B-Instruct"))
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
torch.manual_seed(0)
layer = torch.nn.Sequential(torch.nn.Linear(128, 128, bias=False))
adapter = get_peft_model(layer, LoraConfig(r=4, target_modules=["0"])).cuda()
x = torch.randn(8, 128, device="cuda")
with torch.autocast("cuda", dtype=torch.bfloat16):
    y = adapter(x)
assert y.dtype == torch.bfloat16
y.float().square().mean().backward()
grads = [p.grad for p in adapter.parameters() if p.requires_grad]
assert grads and all(g is not None and g.isfinite().all() for g in grads)
assert any(g.count_nonzero() for g in grads)
torch.cuda.synchronize()

config = AutoConfig.from_pretrained(model_path, local_files_only=True)
assert Qwen3VLForConditionalGeneration.__name__ in config.architectures
processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
images = [Image.new("RGB", (384, 384), color) for color in ("red", "blue")]
messages = [
    {"role": "user", "content": [{"type": "image", "image": images[0]},
                                 {"type": "text", "text": "Read the label."}]},
    {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": "zoom", "arguments": {"row": 2, "col": 3}}}
    ]},
    {"role": "tool", "content": [{"type": "image", "image": images[1]}]},
]
batch = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                      return_dict=True, return_tensors="pt")
grid = batch["image_grid_thw"]
assert grid.shape == (2, 3)
tokens = (grid.prod(-1) // config.vision_config.spatial_merge_size**2).tolist()
assert batch["input_ids"].eq(config.image_token_id).sum().item() == sum(tokens)
separate = [processor.image_processor(images=[img], return_tensors="pt")["pixel_values"]
            for img in images]
assert not torch.equal(*separate)
torch.testing.assert_close(batch["pixel_values"], torch.cat(separate))

assert supports_tool_calling(processor) and is_chat_template_prefix_preserving(processor)
if not getattr(processor.tokenizer, "response_template", None) and not getattr(
    processor.tokenizer, "response_schema", None
):
    processor = add_response_schema(processor)
prefix = processor.apply_chat_template(messages[:1], tokenize=False, add_generation_prompt=True)
sample = '<tool_call>\n{"name": "zoom", "arguments": {"row": 2, "col": 3}}\n</tool_call><|im_end|>'
parsed = processor.tokenizer.parse_response(sample, prefix=prefix)
assert parsed["tool_calls"] == messages[1]["tool_calls"]

params = inspect.signature(GRPOTrainer.__init__).parameters
assert "tools" in params and "environment_factory" in params
args = GRPOConfig(output_dir=str(root / "runs" / "env-check"), report_to="none",
                  bf16=True, per_device_train_batch_size=1, gradient_accumulation_steps=4,
                  num_generations=4, max_tool_calling_iterations=1, use_vllm=False, beta=0.0)
print(json.dumps({
    "python": sys.version.split()[0], "executable": sys.executable,
    "packages": {pkg: version(pkg) for pkg in (
        "torch", "torchvision", "transformers", "trl", "accelerate", "peft",
        "datasets", "qwen-vl-utils", "safetensors", "pillow")},
    "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
    "toy_lora_bf16_backward": True, "processor": type(processor).__name__,
    "image_grid_thw": grid.tolist(), "image_tokens": tokens, "image_order_verified": True,
    "grpo_api": ["tools", "environment_factory"], "num_generations": args.num_generations,
    "synthetic_tool_call": parsed["tool_calls"][0]["function"],
    "checkpoint_weights_loaded": False, "optimizer_steps": 0,
}, indent=2))
