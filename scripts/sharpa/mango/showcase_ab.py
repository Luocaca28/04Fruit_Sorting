"""Compose the competition A/B figure from the frozen Day 7 P0 pairs."""

import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont


RUNS = Path("outputs/sharpa/mango_tactile_ablation/day7/runs.csv")
STAGES = Path("outputs/sharpa/mango_compliance/day8/risk/stage_metrics.csv")
FINGERS = Path("outputs/sharpa/mango_compliance/day8/risk/finger_stage_metrics.csv")
STRATEGIES = ("fixed", "tactile")
METRICS = {
    "hold_slip": (STAGES, {"phase": "HOLD"}, "max_carry_slip_mm", "mm"),
    "hold_integral": (STAGES, {"phase": "HOLD"}, "total_integral_ns", "N·s"),
    "full_integral": (STAGES, {"phase": "FULL"}, "total_integral_ns", "N·s"),
    "place_thumb_peak": (FINGERS, {"phase": "PLACE", "digit": "thumb"}, "peak_n", "N"),
    "full_peak": (STAGES, {"phase": "FULL"}, "max_any_finger_n", "N"),
    "place_integral": (STAGES, {"phase": "PLACE"}, "total_integral_ns", "N·s"),
}

BACKGROUND = "#111a20"
PANEL = "#16272f"
TRACK = "#273d47"
INK = "#eef5f2"
MUTED = "#abbdc2"
MANGO = "#ffc565"
TURQUOISE = "#5ee2cb"
FONT_DIR = Path("/usr/share/fonts/opentype/noto")


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def summarize(project):
    inputs = {path: read_rows(project / path) for path in (RUNS, STAGES, FINGERS)}
    runs = {
        (row["condition"], row["strategy"]): row
        for row in inputs[RUNS]
        if Path(row["relative_path"]).parent.name == "p0_runs"
    }
    conditions = sorted({row["condition"] for row in runs.values()})
    if len(conditions) != 5 or set(runs) != {(c, s) for c in conditions for s in STRATEGIES}:
        raise ValueError("Expected one A and one B run for each of the five Day 7 P0 conditions")
    pairs = [
        {s: runs[condition, s]["run_id"] for s in STRATEGIES} | {"condition": condition}
        for condition in conditions
    ]
    success = {
        s: sum(runs[c, s]["passed"] == "True" for c in conditions)
        for s in STRATEGIES
    }
    metrics = {}
    for name, (source, filters, column, units) in METRICS.items():
        rows = [r for r in inputs[source] if all(r[k] == v for k, v in filters.items())]
        matched = {r["run_id"]: r for r in rows}
        if len(matched) != len(rows) or set(matched) != {pair[s] for pair in pairs for s in STRATEGIES}:
            raise ValueError(f"{source} does not match the ten Day 7 P0 run IDs for {name}")
        values = [
            {"condition": pair["condition"]} | {
                s: float(matched[pair[s]][column]) for s in STRATEGIES
            }
            for pair in pairs
        ]
        metrics[name] = {
            **{s: mean(v[s] for v in values) for s in STRATEGIES},
            "b_higher": sum(v["tactile"] > v["fixed"] for v in values),
            "b_lower": sum(v["tactile"] < v["fixed"] for v in values),
            "pairs": values,
            "provenance": {
                "file": str(source), "filters": filters, "column": column,
                "join": "run_id", "aggregate": "arithmetic mean across five conditions", "units": units,
            },
        }
    return {
        "study": "Day 7 P0 matched rigid-body runs, reanalyzed in Day 8",
        "pairs": pairs,
        "success": success,
        "success_provenance": {
            "file": str(RUNS), "selector": "relative_path parent directory is p0_runs",
            "column": "passed", "aggregate": "count True by strategy",
        },
        "metrics": metrics,
        "source_sha256": {
            str(path): hashlib.sha256((project / path).read_bytes()).hexdigest()
            for path in inputs
        },
    }


@lru_cache(maxsize=None)
def font(size, bold=False):
    style = "Bold" if bold else "Regular"
    return ImageFont.truetype(str(FONT_DIR / f"NotoSansCJK-{style}.ttc"), size, index=2)


def draw_metric(draw, bounds, title, detail, metric, axis_max, upper_is_focus=False):
    x, y, right, bottom = bounds
    draw.rounded_rectangle(bounds, radius=16, fill=PANEL)
    draw.text((x + 28, y + 19), title, font=font(31, True), fill=INK)
    focus = MANGO if upper_is_focus else TURQUOISE
    draw.text((right - 28, y + 24), detail, font=font(23), fill=focus, anchor="ra")
    start = x + 77
    end = right - 215
    for offset, series, tag, color in ((94, "fixed", "A", MANGO), (149, "tactile", "B", TURQUOISE)):
        top = y + offset
        value = metric[series]
        draw.text((x + 28, top - 5), tag, font=font(28, True), fill=color)
        draw.rounded_rectangle((start, top, end, top + 26), radius=8, fill=TRACK)
        bar_end = start + (end - start) * value / axis_max
        draw.rounded_rectangle((start, top, bar_end, top + 26), radius=8, fill=color)
        label = f"{value:.3f} {metric['provenance']['units']}"
        draw.text((right - 28, top - 5), label, font=font(28, True), fill=INK, anchor="ra")
    draw.text((start, bottom - 41), "0", font=font(20), fill=MUTED)
    draw.text((end, bottom - 41), f"{axis_max:g}", font=font(20), fill=MUTED, anchor="ra")


def build_ab(project: Path, output: Path) -> Path:
    data = summarize(project)
    metrics = data["metrics"]
    count = len(data["pairs"])
    image = Image.new("RGB", (1920, 1080), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.rectangle((60, 59, 66, 192), fill=TURQUOISE)
    draw.text((88, 56), "对照实验", font=font(25, True), fill=TURQUOISE)
    draw.text((86, 94), "触觉闭环降低稳持滑移，落放拇指峰值升高", font=font(58, True), fill=INK)
    draw.text((88, 181), "Day 7 刚体仿真 P0 五对配对运行  /  Day 8 基于 500 Hz 记录复算",
              font=font(25), fill=MUTED)

    for x, color, key, label in ((70, MANGO, "fixed", "A  固定夹持"),
                                  (972, TURQUOISE, "tactile", "B  五指触觉闭环")):
        draw.rounded_rectangle((x, 241, x + 878, 310), radius=13, fill=PANEL)
        draw.text((x + 28, 250), label, font=font(31, True), fill=color)
        draw.text((x + 849, 250), f"全流程通过  {data['success'][key]} / {count}", font=font(29),
                  fill=INK, anchor="ra")

    cards = [
        (70, 335, "HOLD 最大腕部相对滑移", "hold_slip", 4, False),
        (972, 335, "HOLD 五指法向力积分", "hold_integral", 12, False),
        (70, 597, "全程五指法向力积分", "full_integral", 80, False),
        (972, 597, "PLACE 拇指法向力峰值", "place_thumb_peak", 2, True),
    ]
    for x, y, title, name, cap, rising in cards:
        metric = metrics[name]
        direction = "升高" if rising else "降低"
        matches = metric["b_higher" if rising else "b_lower"]
        draw_metric(draw, (x, y, x + 878, y + 240), title,
                    f"B 在 {matches}/{count} 对中{direction}", metric, cap, rising)

    draw.rounded_rectangle((70, 866, 1850, 973), radius=15, fill=PANEL)
    peak = metrics["full_peak"]
    place = metrics["place_integral"]
    draw.text((98, 881), "全程单指峰值均值", font=font(24), fill=MUTED)
    draw.text((98, 916), f"{peak['fixed']:.3f} → {peak['tactile']:.3f} N   ·   {peak['b_higher']}/{count} 对升高",
              font=font(29, True), fill=INK)
    draw.line((955, 892, 955, 948), fill=TRACK, width=2)
    draw.text((990, 881), "PLACE 五指法向力积分均值", font=font(24), fill=MUTED)
    draw.text((990, 916), f"{place['fixed']:.3f} → {place['tactile']:.3f} N·s   ·   {place['b_higher']}/{count} 对升高",
              font=font(29, True), fill=INK)
    draw.text((70, 1006), "各指标为五对工况均值  /  法向力与滑移来自仿真  /  实体广西芒果损伤待测试",
              font=font(24), fill=MUTED)

    output.mkdir(parents=True, exist_ok=True)
    figure = output / "ab_comparison.png"
    image.save(figure)
    (output / "ab_metrics.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return figure
