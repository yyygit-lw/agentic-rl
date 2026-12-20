"""Optional offline integration check in the agentic environment, without model weights."""
import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
from transformers import AutoConfig, AutoProcessor

from .environment import Episode, TOOLS


def main():
    torch.set_num_threads(2)
    folder = Path("data/pilot-v1")
    processor = AutoProcessor.from_pretrained(os.environ["MODEL_PATH"], local_files_only=True)
    config = AutoConfig.from_pretrained(os.environ["MODEL_PATH"], local_files_only=True)
    rows = [json.loads(line) for line in (folder/"tasks.jsonl").read_text().splitlines()]

    def encode(ep):
        return processor.apply_chat_template(
            ep.messages, tools=TOOLS, return_tensors="pt", return_dict=True,
            tokenize=True, add_generation_prompt=True,
        )

    for row in rows:
        ep = Episode(folder, row)
        first = encode(ep)
        r, c = row["target_cell"]  # Privileged diagnostic, never used for free actions.
        obs = ep.step({"name": "zoom", "arguments": {"row": r, "col": c}})
        second = encode(ep)
        tile = processor.image_processor(images=[obs["content"][0]["image"]], return_tensors="pt")
        for batch, count in ((first, 1), (second, 2)):
            assert batch["image_grid_thw"].tolist() == [[1, 24, 24]] * count
            assert batch["input_ids"].eq(config.image_token_id).sum().item() == 144 * count
        torch.testing.assert_close(second["pixel_values"], torch.cat([first["pixel_values"], tile["pixel_values"]]))
        start = first["input_ids"]
        assert torch.equal(start, second["input_ids"][:, :start.shape[1]])
    print(json.dumps(dict(scenes=len(rows), first_image_tokens=144, second_image_tokens=288,
                          prefix_and_image_order_verified=True, model_inference=False)))


if __name__ == "__main__":
    main()
