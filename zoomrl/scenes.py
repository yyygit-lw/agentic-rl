"""Build a reproducible 3 × 3 scene. Nothing here is a model prediction."""
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random

from PIL import Image, ImageDraw, ImageFont

CELL = 384
SIDE = 3 * CELL
FONT = Path(__file__).resolve().parents[1] / "data/fonts/DejaVuSans-Bold.ttf"
COLORS = {"蓝色": "#2166ce", "红色": "#d84140", "绿色": "#13865d"}
ITEMS = ["".join(x) for x in product(COLORS, ("圆形", "三角形", "正方形"))]
SIZES = {"easy": (72, 92), "hard": (19, 25)}
SPLITS = {"pilot": 80, "train": 1600, "dev": 150, "sft": 150, "test": 300, "ood": 120}


def digest(data):
    return sha256(data).hexdigest()


def seed_for(*parts):
    return int(digest("|".join(map(str, parts)).encode())[:15], 16)


def plan(split="pilot", seed=20261215):
    """Stratify each half. Balance cell and target separately, never fix their pairing."""
    n = SPLITS[split]
    rng = Random(seed_for(seed, split, "plan"))

    def balanced():
        order = list(range(9))
        rng.shuffle(order)
        values = (order * (n // 9 + 1))[:n]
        # Each half and the combined set have counts differing by at most one.
        halves = (values[:n // 2], values[n // 2:])
        for half in halves:
            rng.shuffle(half)
        return halves[0] + halves[1]

    positions, targets = balanced(), balanced()
    jobs = [("easy" if i < n // 2 else "hard", i) for i in range(n)]
    rng.shuffle(jobs)
    for i, (level, j) in enumerate(jobs):
        yield seed_for(seed, split, i), level, positions[j], targets[j]


def make_scene(job, split="pilot", preview_size=384):
    scene_seed, level, target, target_item = job
    rng = Random(scene_seed)
    labels = ITEMS.copy()
    label = labels.pop(target_item)
    rng.shuffle(labels)
    labels.insert(target, label)
    numbers = [f"{v:03d}" for v in rng.sample(range(1000), 9)]
    # Keep other small labels as distractors even when the target is easy.
    small_count = rng.choice((4, 5))
    small = set(rng.sample([i for i in range(9) if i != target],
                           small_count - int(level == "hard")))
    if level == "hard":
        small.add(target)
    sizes = []
    for i in range(9):
        lo, hi = SIZES["hard" if i in small else "easy"]
        sizes.append(rng.randint(lo, hi) + (4 if split == "ood" else 0))
    scene_id = digest(f"scene-{scene_seed}".encode())[:20]
    return dict(scene_id=scene_id, split=split, seed=scene_seed,
                question=f"{label}所在标牌的三位编号是多少？",
                answer=numbers[target], target_cell=[target // 3 + 1, target % 3 + 1],
                difficulty=level, image_ref=f"original/{scene_id}.png",
                preview_ref=f"preview/{scene_id}.png",
                render_params=dict(labels=labels, numbers=numbers, font_sizes=sizes,
                                   preview_size=preview_size))


@lru_cache(maxsize=80)
def font(size):
    return ImageFont.truetype(str(FONT), size, layout_engine=ImageFont.Layout.BASIC)


def render(record):
    p = record["render_params"]
    board = Image.new("RGB", (SIDE, SIDE), "#dce3eb")
    draw = ImageDraw.Draw(board)
    for i, (label, number, size) in enumerate(zip(p["labels"], p["numbers"], p["font_sizes"], strict=True)):
        x, y = i % 3 * CELL + 192, i // 3 * CELL
        draw.rounded_rectangle((x-181, y+11, x+180, y+372), 26, fill="white")
        color = COLORS[label[:2]]
        if label.endswith("圆形"):
            draw.ellipse((x-81, y+45, x+81, y+207), fill=color)
        elif label.endswith("三角形"):
            draw.polygon([(x, y+33), (x-101, y+204), (x+101, y+204)], fill=color)
        else:
            draw.rectangle((x-76, y+50, x+76, y+202), fill=color)
        f = font(size)
        left, top, right, bottom = draw.textbbox((0, 0), number, font=f)
        if right - left > 320 or bottom - top > 112:
            raise ValueError("Number exceeds the available label area")
        draw.text((x-(left+right)//2, y+288-(top+bottom)//2), number, font=f, fill="#111827")
    size = p["preview_size"]
    return board, board.resize((size, size), Image.Resampling.LANCZOS)
