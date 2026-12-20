"""Paired single-GPU, batch-one base model evaluation. Run from project root."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
from random import Random
import re
from time import perf_counter

from .environment import Episode, TOOLS
from .scenes import digest

MODES = ("preview", "oracle", "wrong", "free")
DIRECT = "请仅根据这张图直接回答，最终只回答三位阿拉伯数字，保留前导零。"
LIMIT = 256
REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"


def decode_action(text):
    """Keep final answers strict. Accept just one Qwen JSON tool call."""
    match = re.fullmatch(r"\s*<tool_call>\s*(.*?)\s*</tool_call>\s*", text, re.S)
    if not match:
        return text
    try:
        obj = json.loads(match[1])
        return obj if isinstance(obj, dict) else None
    except ValueError:
        return None


def forced_cell(mode, record):
    r, c = record["target_cell"]
    if mode == "oracle":
        return [r, c]
    if mode != "wrong":
        raise ValueError(mode)
    choices = [[i, j] for i in range(1, 4) for j in range(1, 4) if [i, j] != [r, c]]
    return Random("wrong-v1-" + record["scene_id"]).choice(choices)


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def evaluate(folder, output):
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, GenerationConfig
    started = perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    path = Path(os.environ["MODEL_PATH"])
    meta = json.loads((folder/"manifest.json").read_text())
    tasks = (folder/"tasks.jsonl").read_bytes()
    assert meta["split"] == "pilot" and digest(tasks) == meta["tasks_sha256"]
    rows = [json.loads(line) for line in tasks.splitlines()]
    assert len(rows) == len({r["scene_id"] for r in rows}) == 80
    repo = json.loads((path.parent/f"{path.name}.{REVISION}.json").read_text())
    assert repo["revision"] == REVISION and repo["repo"] == "Qwen/Qwen3-VL-4B-Instruct"
    output.mkdir(parents=True, exist_ok=False)
    config = dict(start=timestamp(), repo=repo["repo"], revision=REVISION, modes=MODES,
                  torch=torch.__version__, transformers=transformers.__version__,
                  gpu=torch.cuda.get_device_name(0), script_sha256=digest(Path(__file__).read_bytes()),
                  environment_sha256=digest(Path("zoomrl/environment.py").read_bytes()),
                  data_sha256=digest(tasks), dtype="bf16", do_sample=False, batch=1,
                  total_new_tokens_limit=LIMIT, attention="sdpa", warmup_per_mode=1,
                  preview_prompt=DIRECT, wrong_seed="wrong-v1-<scene_id>")
    (output/"config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2)+"\n")
    print("Loading", config, flush=True)
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa", use_kernels=False).eval()
    gen = GenerationConfig(do_sample=False, num_beams=1, use_cache=True,
                           pad_token_id=model.generation_config.pad_token_id,
                           eos_token_id=model.generation_config.eos_token_id)
    stops = gen.eos_token_id
    stops = stops if isinstance(stops, list) else [stops]

    @torch.inference_mode()
    def run(row, mode):
        torch.cuda.synchronize()
        start = perf_counter()
        ep = Episode(folder, row)
        cell = None
        if mode == "preview":
            ep.messages[0]["content"][1]["text"] = DIRECT + "\n" + row["question"]
        if mode in ("oracle", "wrong"):
            cell = forced_cell(mode, row)
            ep.step({"name": "zoom", "arguments": dict(zip(("row", "col"), cell))})
        turns, left = [], LIMIT
        while ep.result is None:
            batch = processor.apply_chat_template(
                ep.messages, tools=None if mode == "preview" else TOOLS,
                tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
            visual = batch["input_ids"].eq(model.config.image_token_id).sum().item()
            assert visual == 144 * (1 + ep.calls)
            prompt_len = batch["input_ids"].shape[-1]
            inputs = batch.to("cuda:0")
            ids = model.generate(**inputs, generation_config=gen, max_new_tokens=left)
            tokens = ids[0, prompt_len:].tolist()
            left -= len(tokens)
            ended = bool(tokens and tokens[-1] in stops)
            raw = processor.tokenizer.decode(tokens[:-1] if ended else tokens, skip_special_tokens=False)
            turns.append(dict(raw=raw, input_tokens=prompt_len, visual_tokens=visual,
                              generated_tokens=len(tokens), eos=ended))
            action = decode_action(raw) if mode != "preview" else raw
            ep.step(action, truncated=not ended)
            if ep.result is None:
                cell = [action["arguments"][k] for k in ("row", "col")]
                if left == 0:
                    ep.step(None, truncated=True)
        torch.cuda.synchronize()
        ms = round((perf_counter()-start)*1000, 2)
        result = ep.result
        tile_hash = digest(ep.messages[2]["content"][0]["image"].tobytes()) if ep.calls else None
        return dict(scene_id=row["scene_id"], difficulty=row["difficulty"], mode=mode,
                    answer=row["answer"], target=row["target_cell"], cell=cell,
                    hit=cell == row["target_cell"] if cell else None, crop_sha256=tile_hash,
                    calls=ep.calls, prediction=result.prediction, correct=result.correct,
                    valid=result.valid, reason=result.reason, turns=turns, latency_ms=ms)

    for mode in MODES:
        res = run(rows[1], mode)
        print("warmup", mode, res["turns"], flush=True)
    t0 = perf_counter()
    with (output/"predictions.jsonl").open("x", buffering=1) as log:
        for mode in MODES:
            correct = calls = bad = 0
            for i, row in enumerate(rows, 1):
                res = run(row, mode)
                print(json.dumps(res, ensure_ascii=False, separators=(",", ":")), file=log)
                correct += res["correct"]
                calls += res["calls"]
                bad += not res["valid"]
                if i % 10 == 0:
                    print(mode, i, "correct", correct, "calls", calls, "invalid", bad,
                          "elapsed", round(perf_counter()-t0, 1), flush=True)
    details = dict(end=timestamp(), eval_seconds=round(perf_counter()-t0, 2),
                   total_seconds=round(perf_counter()-started, 2),
                   peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20),
                   peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20),
                   predictions_sha256=digest((output/"predictions.jsonl").read_bytes()))
    (output/"runtime.json").write_text(json.dumps(details, indent=2)+"\n")
    print(details, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path("data/pilot-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/base-pilot-v1"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    evaluate(**vars(parser.parse_args()))
