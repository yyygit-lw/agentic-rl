"""One independent episode per rollout. Only messages and TOOLS go to the model."""
from dataclasses import dataclass
from pathlib import Path
import re

from PIL import Image

from .scenes import CELL, SIDE, digest

RULES = ("你可以直接回答，或仅调用一次 zoom 查看一格高清原图。"
         "行列从左上角 (1,1) 开始，向下为行，向右为列。"
         "最终只回答三位阿拉伯数字，保留前导零。")
TOOLS = [{"type": "function", "function": {
    "name": "zoom", "description": "查看指定格子的高清图。",
    "parameters": {"type": "object", "required": ["row", "col"],
                   "properties": {key: {"type": "integer", "enum": [1, 2, 3]}
                                  for key in ("row", "col")},
                   "additionalProperties": False}}}]


def crop(full, row, col):
    if any(type(x) is not int or x not in (1, 2, 3) for x in (row, col)):
        raise ValueError("Invalid cell")
    if full.size != (SIDE, SIDE):
        raise ValueError("Expected original resolution")
    x, y = (col - 1) * CELL, (row - 1) * CELL
    return full.crop((x, y, x + CELL, y + CELL))


@dataclass(frozen=True)
class Result:
    prediction: str | None
    valid: bool
    correct: bool
    calls: int
    reason: str

    def reward(self, group="B"):
        if group not in ("A", "B", "C"):
            raise ValueError(group)
        if not self.valid:
            return -0.25
        c = int(self.correct)
        return {"A": float(c), "B": c - 0.10 * self.calls,
                "C": c + 0.10 * c * self.calls}[group]


class Episode:
    def __init__(self, folder, record):
        self._folder = Path(folder)
        self._record = record
        self.calls = 0
        self.result = None
        self.messages = [{"role": "user", "content": [
            {"type": "image", "image": self._read("preview")},
            {"type": "text", "text": RULES + "\n" + record["question"]}]}]

    def _read(self, key):
        with Image.open(self._folder/self._record[key+"_ref"]) as im:
            if digest(im.tobytes()) != self._record[key+"_sha256"]:
                raise OSError("Scene integrity error")
            return im.copy()  # Drop file handles and paths.

    def _finish(self, reason, prediction=None):
        self.result = Result(prediction, prediction is not None,
                             prediction == self._record["answer"], self.calls, reason)
        return self.result

    def step(self, action, *, truncated=False):
        """Accept a plain final string or a single normalized {name, arguments} call.

        Return a tool observation on a valid call, otherwise a terminal Result for
        the evaluator. Never append grading information to the model's history.
        """
        if self.result is not None:
            raise RuntimeError("Episode already finished")
        if truncated:
            return self._finish("truncated")
        if isinstance(action, str):
            text = action.strip()
            if not re.fullmatch(r"[0-9]{3}", text):
                return self._finish("bad_answer")
            self.messages.append({"role": "assistant", "content": text})
            return self._finish("answer", text)
        if self.calls:
            return self._finish("repeated_call")
        if (not isinstance(action, dict) or set(action) != {"name", "arguments"}
                or action["name"] != "zoom"):
            return self._finish("bad_action")
        args = action["arguments"]
        if (not isinstance(args, dict) or set(args) != {"row", "col"}
                or any(type(x) is not int or x not in (1, 2, 3) for x in args.values())):
            return self._finish("bad_arguments")
        # I/O failures must propagate to the runner, never become negative rewards.
        tile = crop(self._read("image"), **args)
        self.calls = 1
        self.messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "zoom", "arguments": args.copy()}}]})
        obs = {"role": "tool", "content": [{"type": "image", "image": tile}]}
        self.messages.append(obs)
        return obs
