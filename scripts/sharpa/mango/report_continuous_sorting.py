"""Build the offline Day 6 report from recorded runs and their telemetry."""

import argparse
import csv
from dataclasses import dataclass
from html import escape
import json
from pathlib import Path
from os.path import relpath
from urllib.parse import quote

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np


ROUTES = {"small": "小果区", "medium": "中果区", "large": "大果区", "reject": "拒收区", "review": "原位复检"}
DIGITS = ("thumb", "index", "middle", "ring", "pinky")
DIGIT_NAMES = ("拇指", "食指", "中指", "无名指", "小指")
DIGIT_COLORS = ("#ad4a3d", "#2b6b9e", "#177369", "#946214", "#785a8d")
RUN_FILES = {
    "summary.json": "验收摘要 JSON", "instances.csv": "实例判定 CSV", "vision_decisions.json": "视觉决策 JSON",
    "independent_verification_physics.json": "独立物理验收 JSON", "independent_verification.json": "独立验收 JSON",
    "events.csv": "状态时序 CSV", "telemetry.csv": "全程遥测 CSV", "collision_events.json": "异常碰撞 JSON",
    "experiment_config.json": "实验配置 JSON", "continuous_sorting_frames.csv": "视频时间对照 CSV",
    "exception.txt": "异常堆栈", "physics.npz": "物理轨迹 NPZ", "scene.xml": "仿真场景 XML",
}
TRACK_FILES = {
    "metrics.json": "验收指标 JSON", "trajectory.csv": "动作轨迹 CSV", "finger_forces.csv": "逐指接触力 CSV",
    "contact_pairs.csv": "接触对 CSV", "events.csv": "动作事件 CSV", "planned_geometry.json": "规划几何 JSON",
}


@dataclass(frozen=True)
class Run:
    folder: Path
    summary: dict
    config: dict
    events: list

    @classmethod
    def read(cls, folder):
        event_file = folder / "events.csv"
        events = []
        if event_file.is_file():
            with event_file.open(newline="", encoding="utf-8") as stream:
                events = list(csv.DictReader(stream))
        return cls(folder, read_json(folder / "summary.json"), read_json(folder / "experiment_config.json"), events)

    @property
    def video(self):
        return self.folder / "continuous_sorting.mp4"

    @property
    def initial_scan(self):
        return self.folder / "scans" / "scan_01"

    @property
    def label(self):
        if self.summary.get("passed") is True:
            return "通过"
        if self.summary.get("observe_only") and not self.summary.get("error"):
            return "仅观测"
        return "未通过" if self.summary else "部分记录"

    @property
    def failure(self):
        message = self.summary.get("error")
        if not message:
            return ""
        message = reason_text(message)
        if len(self.events) >= 2 and self.events[-1].get("state") == "SAFE_STOP":
            phase = self.events[-2]["phase"]
            time = float(self.events[-1]["time_s"])
            return f"{phase} · {time:.3f} s · {message}"
        phase = next((trial.get("failure_phase") for trial in reversed(self.summary.get("trials", []))
                      if trial.get("failure_phase")), None)
        return f"{phase} · {message}" if phase else message


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def href(path, root):
    return quote(relpath(path, root), safe="/")


def link(label, path, root):
    return f'<a href="{href(path, root)}">{escape(label)}</a>' if path.is_file() else ""


def list_links(folder, files, root):
    return " ".join(link(label, folder / name, root) for name, label in files.items()
                    if (folder / name).is_file())


def fmt(value, decimals=2):
    return "—" if value is None else f"{value:.{decimals}f}"


def mm(value):
    return fmt(None if value is None else value * 1000, 1)


def boolean(value):
    return "通过" if value is True else ("未通过" if value is False else "—")


def track_label(track):
    return f"T{track:02d}" if track is not None else "—"


def route(key):
    return ROUTES.get(key, key or "—")


def reason_text(reason):
    exact = {
        "RGB-D long axis and appearance screen": "RGB-D 长轴分级与外观筛查通过",
        "Synthetic violet blemish detected in RGB": "RGB 检出合成紫斑",
        "Measured long axis is within the grading guard band": "长轴处于尺寸分级的保护区间",
        "Outside configured grasp reach": "中心超出配置的抓取工作区",
        "RGB appearance evidence is inconclusive": "外观证据不确定",
        "Measured long axis is outside the grasp planning envelope": "长轴超出抓取规划范围",
        "Measured thickness is outside the grasp planning envelope": "厚度超出抓取规划范围",
        "Measured short axis is outside the grasp planning envelope": "短轴超出抓取规划范围",
        "Tactile placement did not transfer the estimated fruit weight to the table": "落放时触觉反馈未确认果实重量已转移至台面",
        "PLACE timed out before table resumed support": "在确认台面承重前落放超时",
        "Physical resting footprint/support failed bin verification": "静置轮廓或台面承重未通过落区核验",
    }
    if reason in exact:
        return exact[reason]
    if reason.startswith("Measured short axis plus uncertainty"):
        return reason.replace("Measured short axis plus uncertainty", "短轴加测量不确定度").replace(
            "exceeds the", "超过").replace(" grasp limit", " 抓取上限")
    if reason.startswith("Arm contact"):
        _, _, contact = reason.partition(": ")
        return f"机械臂接触 {contact}" if contact else "机械臂接触"
    if reason.startswith("Hand contact with workcell or other fruit"):
        return reason.replace("Hand contact with workcell or other fruit", "手部接触工作台或其他果实", 1)
    return reason or "—"


def instance_rows(run):
    for item in run.summary.get("instances", []):
        observed = item.get("initial_detection") or {}
        decision = observed.get("decision") or {}
        marker = {"synthetic_defect": "合成紫斑", "no_obvious_test_marker": "无明显测试标记"}
        rest = item.get("final_bin") or {}
        center = observed.get("center_world_m")
        yield (
            track_label(observed.get("track_id")),
            item.get("specimen", "—"),
            " × ".join(mm(observed.get(axis)) for axis in ("long_axis_m", "short_axis_m", "thickness_m")),
            mm(observed.get("uncertainty_m")),
            marker.get(observed.get("appearance"), "—"),
            route(decision.get("bin")),
            "允许" if decision.get("motion_authorized") is True else (
                "禁止" if decision.get("motion_authorized") is False else "—"),
            reason_text(decision.get("reason") or observed.get("reason", "")),
            f'{center[0]:.3f}, {center[1]:.3f}' if center else "—",
            fmt(rest.get("min_footprint_margin_mm")),
            fmt(item.get("position_change_mm")),
            boolean(item.get("passed")),
        )


INSTANCE_HEADERS = ("轨迹", "离线样本", "长 × 短 × 厚 (mm)", "不确定度 (mm)", "外观", "视觉分区",
                    "授权", "决策依据", "视觉中心 x, y (m)", "落区余量 (mm)", "首尾位移 (mm)", "验收")
TRIAL_HEADERS = ("轨迹", "分区", "HOLD 时长 (s)", "HOLD 最小离台 (mm)", "HOLD 最大滑移 (mm)",
                 "搬运最大滑移 (mm)", "全程峰值指尖法向力 (N)", "静置窗口最大位移 (mm)", "HOLD", "搬运", "落区")


def trial_rows(run):
    for item in run.summary.get("trials", []):
        hold = item.get("hold") or {}
        placement = item.get("placement") or {}
        rest = item.get("final_rest") or {}
        forces = [value for value in (item.get("peak_normal_n") or {}).values() if value is not None]
        yield (
            track_label(item.get("track_id")), route((item.get("decision") or {}).get("bin")),
            fmt(hold.get("duration_s"), 3), fmt(hold.get("min_clearance_mm")), fmt(hold.get("max_slip_mm")),
            fmt(item.get("transport_max_slip_mm")), fmt(max(forces, default=None)), fmt(rest.get("body_drift_mm"), 3),
            boolean(hold.get("passed")), boolean(item.get("transport_passed")), boolean(placement.get("passed")),
        )


TIMELINE_HEADERS = ("仿真时间 (s)", "轨迹", "阶段")


def event_rows(run):
    stages = {
        "SCENE_SCAN": "扫描", "TARGET_SELECT": "选取目标", "OPEN_APPROACH": "张手接近",
        "PRESHAPE_AND_CLOSE": "预成形与闭合", "PROBE": "轻触探测", "CONTACT_CONFIRMED": "确认触点",
        "WRAP": "五指包络", "GRASP_STABLE": "确认稳定抓取", "LIFT": "抬升", "HOLD": "开始 HOLD",
        "TRANSPORT": "搬运", "PLACE": "落放", "RELEASE": "释放", "RETREAT": "撤离",
        "VERIFY": "落区核验", "RETURN_HOME": "返回待机", "COMPLETE": "流程结束", "SAFE_STOP": "安全停止",
    }
    for row in run.events:
        if row.get("phase") in stages:
            track = row.get("track_id")
            yield fmt(float(row["time_s"]), 3), track_label(int(track) if track else None), stages[row["phase"]]


def simulation_note(run):
    windows = {(trial.get("placement") or {}).get("window_s") for trial in run.summary.get("trials", [])}
    window = next(iter(windows)) if len(windows) == 1 else None
    verification = "核验果实在目标区的静置轮廓和台面承重"
    if window is not None:
        verification = f"核验果实在目标区的静置轮廓、持续承重和 {window:.2f} 秒内最大位移"
    return ("选取、测量和分区使用固定相机 RGB-D。控制器在视觉选取之后才关联仿真刚体，"
            f"用刚体状态和接触记录监控碰撞、净高与滑移，并{verification}。"
            "样本名称和预期分区用于离线验收。")


def verified_review_note(run):
    checked = read_json(run.folder / "independent_verification.json")
    if not checked:
        checked = read_json(run.folder / "independent_verification_physics.json")
    notes = []
    for outcome in checked.get("outcomes", []):
        movement = outcome.get("maximum_displacement_mm")
        if outcome.get("route") == "review" and movement is not None:
            notes.append(f"独立复核记录到原位复检轨迹 {track_label(outcome.get('track_id'))} "
                         f"全程最大位移 {movement:.3f} mm。")
    return "".join(notes)


def html_table(headers, rows):
    rows = list(rows)
    if not rows:
        return '<p class="muted">该运行没有这类记录。</p>'
    header = "".join(f'<th scope="col">{escape(str(value))}</th>' for value in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>" for row in rows)
    return f'<div class="table-wrap" tabindex="0"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def count_line(run):
    result = run.summary
    count = result.get("eligible_physical_count")
    success = result.get("physical_completed")
    count_text = f"{success} / {count}" if count is not None and success is not None else "—"
    rate = result.get("physical_success_rate")
    return [
        ("物理分拣", f"{count_text}（{rate:.0%}）" if rate is not None else count_text),
        ("初次识别", result.get("initial_detected", "—")),
        ("原位复检通过", result.get("manual_review_count", "—")),
        ("异常碰撞", result.get("abnormal_collisions", "—")),
        ("仿真时长", f'{fmt(result.get("duration_s"), 3)} s' if "duration_s" in result else "—"),
    ]


def selection_text(run):
    decisions = {}
    for instance in run.summary.get("instances", []):
        observation = instance.get("initial_detection") or {}
        decisions[str(observation.get("track_id"))] = (observation.get("decision") or {}).get("bin")
    sequence = []
    for row in run.events:
        if row.get("phase") == "TARGET_SELECT" and row.get("track_id"):
            track = row["track_id"]
            sequence.append(f'{track_label(int(track))} {route(decisions.get(track))}')
    return " → ".join(sequence) if sequence else "—"


LAYOUT_HEADERS = ("试验", "小果区中心 y (m)", "拒收区中心 y (m)", "运行终点")


def bin_y(run, name):
    return (run.config.get("bins") or {}).get(name, {}).get("y_m")


def layout_history(attempts, baseline):
    return sorted([baseline, *(run for run in attempts if run.summary and run.folder.name < baseline.folder.name)],
                  key=lambda run: run.folder.name)


def layout_rows(timeline):
    return [(run.folder.name, fmt(bin_y(run, "small"), 3), fmt(bin_y(run, "reject"), 3),
             run.failure or run.label) for run in timeline]


def layout_note(timeline):
    changes = []
    for old, new in zip(timeline, timeline[1:]):
        if not (old.summary.get("error") or "").startswith("Arm contact"):
            continue
        for name in ("small", "reject"):
            prior, current = bin_y(old, name), bin_y(new, name)
            if prior is not None and current is not None and prior != current:
                changes.append(f"{old.folder.name} 记录到机械臂接触后，{new.folder.name} 将{route(name)}中心 y "
                               f"从 {prior:.3f} m 调整为 {current:.3f} m。")
    return "".join(changes)


def legacy_rest_notes(attempts):
    for run in attempts:
        for trial in run.summary.get("trials", []):
            placement = trial.get("placement") or {}
            rest = trial.get("final_rest") or {}
            speed, margin = placement.get("speed_mm_s"), placement.get("min_footprint_margin_mm")
            drift, window = rest.get("body_drift_mm"), rest.get("window_s")
            weight, support = placement.get("settled_support_n"), placement.get("support_n")
            # Early landing verification required an instantaneous speed below 2 mm/s.
            if (placement.get("passed") is False and speed is not None and speed >= 2.
                    and margin is not None and margin >= 0. and drift is not None and window is not None
                    and weight is not None and support is not None and support > .85 * weight):
                yield (f"{run.folder.name} 的静置轮廓余量为 {margin:.2f} mm，{window:.2f} s 内最大位移 "
                       f"{drift:.3f} mm。瞬时速度 {speed:.2f} mm/s 触发当时的 2.00 mm/s 阈值。"
                       "后续轮次使用窗口内持续承重和位移判据。")


def shifted_positions(baseline, regression):
    initial = {item["expected_route"]: item["xy_m"] for item in baseline.config.get("initial_scene", [])}
    notes = []
    for item in regression.config.get("initial_scene", []):
        key, new = item["expected_route"], item["xy_m"]
        old = initial.get(key)
        if old is not None and old != new:
            notes.append(f"{route(key)}样本从 ({old[0]:.3f}, {old[1]:.4f}) m 移至 ({new[0]:.3f}, {new[1]:.4f}) m。")
    return "".join(notes)


def number_series(rows, key):
    return np.asarray([float(row[key]) if row.get(key) else np.nan for row in rows])


def configure_plots():
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    choices = ["Noto Sans CJK SC", "Noto Sans CJK JP", "Droid Sans Fallback", "DejaVu Sans"]
    matplotlib.rcParams.update({
        "font.family": next(name for name in choices if name in fonts),
        "axes.unicode_minus": False, "font.size": 10.5, "axes.spines.top": False,
        "axes.labelcolor": "#2d3b33", "text.color": "#2d3b33",
        "axes.edgecolor": "#abb9ad", "grid.color": "#dbe5db", "grid.linewidth": .7,
        "legend.frameon": False,
    })


def render_plot(run, destination):
    source = run.folder / "telemetry.csv"
    if not source.is_file():
        return False
    phases = {"LIFT", "HOLD", "TRANSPORT", "PLACE", "RELEASE", "RETREAT"}
    grouped = {}
    with source.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row.get("selected_id") and row.get("phase") in phases:
                grouped.setdefault(int(row["selected_id"]), []).append(row)
    if not grouped:
        return False

    configure_plots()
    figure_height = 3.1 * len(grouped) + .9
    figure, panels = plt.subplots(len(grouped), 2, squeeze=False, figsize=(12.4, figure_height))
    figure.subplots_adjust(left=.085, right=.91, top=1. - .83 / figure_height,
                          bottom=.61 / figure_height, wspace=.30, hspace=.62)
    for (track, rows), (force_ax, motion_ax) in zip(grouped.items(), panels, strict=True):
        hold = [row for row in rows if row["phase"] == "HOLD"]
        hold_t = number_series(hold, "time_s")
        if hold:
            for digit, color in zip(DIGITS, DIGIT_COLORS, strict=True):
                force_ax.plot(hold_t, number_series(hold, f"normal_{digit}_n"), color=color, linewidth=1.35)
                force_ax.plot(hold_t, number_series(hold, f"touch_{digit}_n"), color=color, linewidth=.9,
                              linestyle=":", marker="o", markersize=2.7, markerfacecolor="white",
                              markeredgewidth=.65, markevery=max(1, len(hold) // 22), alpha=.85)
            soft = run.summary.get("soft_force_n", run.config.get("soft_force_n"))
            abort = run.summary.get("abort_force_n", run.config.get("abort_force_n"))
            for threshold, color, style in ((soft, "#55745a", "--"), (abort, "#c23b3b", "-.")):
                if threshold is not None:
                    force_ax.axhline(threshold, color=color, linewidth=.8, linestyle=style)
                    force_ax.text(1., threshold, f" {threshold:g} N", color=color, fontsize=8,
                                  va="center", transform=force_ax.get_yaxis_transform())
            force_ax.set_xlim(hold_t[0] - .025, hold_t[-1] + .025)
        else:
            force_ax.text(.5, .5, "未记录 HOLD", ha="center", va="center", transform=force_ax.transAxes)
            force_ax.set_xticks([])
        force_ax.set_title(f"{track_label(track)}　HOLD 指尖力", loc="left")
        force_ax.set_ylabel("力 (N)")
        force_ax.set_ylim(bottom=0.)

        time = number_series(rows, "time_s")
        slip_ax = motion_ax.twinx()
        motion_ax.plot(time, number_series(rows, "clearance_mm"), color="#186e62", linewidth=1.45)
        active = np.array([row["phase"] not in {"RELEASE", "RETREAT"} for row in rows])
        slip = np.where(active, number_series(rows, "slip_mm"), np.nan)
        slip_ax.plot(time, slip, color="#ad4a3d", linewidth=1.35)
        for phase, color in (("HOLD", "#e1ede4"), ("TRANSPORT", "#f7eddc"), ("PLACE", "#e9e7f4")):
            window = [float(row["time_s"]) for row in rows if row["phase"] == phase]
            if window:
                motion_ax.axvspan(window[0], window[-1], color=color, zorder=0)
                motion_ax.text((window[0] + window[-1]) / 2, .94, phase, ha="center", va="top", fontsize=8,
                               transform=motion_ax.get_xaxis_transform())
        motion_ax.set_title(f"{track_label(track)}　离台净高与相对滑移", loc="left")
        motion_ax.set_ylabel("离台净高 (mm)", color="#186e62")
        slip_ax.set_ylabel("释放前相对滑移 (mm)", color="#ad4a3d")
        motion_ax.tick_params(axis="y", labelcolor="#186e62")
        slip_ax.tick_params(axis="y", labelcolor="#ad4a3d")
        for axis in (force_ax, motion_ax):
            axis.set_xlabel("仿真时间 (s)")
            axis.grid(axis="y")

    legend = [Line2D([0], [0], color=color, label=name) for name, color in zip(DIGIT_NAMES, DIGIT_COLORS, strict=True)]
    legend.extend([Line2D([0], [0], color="#394a42", label="果实接触法向力"),
                   Line2D([0], [0], color="#394a42", linestyle=":", marker="o", markersize=3,
                           markerfacecolor="white", label="触觉读数")])
    figure.legend(handles=legend, loc="upper center", ncol=7, borderaxespad=1., columnspacing=1.8)
    figure.savefig(destination, dpi=155, facecolor="white")
    plt.close(figure)
    return True


def video_html(run, root, preload="metadata"):
    sources = ((run.video.with_suffix(".webm"), "video/webm"), (run.video, "video/mp4"))
    videos = [(path, kind) for path, kind in sources if path.is_file()]
    if not videos:
        return '<p class="muted">当前没有成片。</p>'
    media = "".join(f'<source src="{href(path, root)}" type="{kind}">' for path, kind in videos)
    links = " ".join(link(f"直接打开 {path.suffix[1:].upper()}", path, root) for path, _ in reversed(videos))
    return (f'<video controls playsinline preload="{preload}" aria-label="连续分拣或失败回放">'
            f'{media}</video><p class="links">{links}</p>')


def image_html(label, image, root):
    if not image.is_file():
        return '<p class="muted">当前没有图像记录。</p>'
    url = href(image, root)
    return f'<a class="image-link" href="{url}"><img src="{url}" alt="{escape(label)}" loading="lazy"></a>'


def details_html(run, root):
    records = []
    for folder in sorted(run.folder.glob("track_*")):
        links = list_links(folder, TRACK_FILES, root)
        if links:
            records.append(f'<li><strong>{escape(folder.name)}</strong> {links}</li>')
    scan_links = []
    for folder in sorted((run.folder / "scans").glob("scan_*")):
        files = {"annotated.png": "标注 RGB", "rgb.png": "原始 RGB", "depth_mm.png": "深度图",
                 "depth_m.npy": "原始深度 NPY", "calibration.json": "标定 JSON", "decisions.json": "该帧视觉决策"}
        links = list_links(folder, files, root)
        if links:
            scan_links.append(f'<li><strong>{escape(folder.name)}</strong> {links}</li>')
    return (f'<div class="links raw">{list_links(run.folder, RUN_FILES, root)}</div>'
            f'<ul class="links records">{"".join(records + scan_links)}</ul>')


def run_header(run):
    status = " pass" if run.summary.get("passed") is True else ""
    return f'<span class="status{status}">{escape(run.label)}</span>'


def failure_html(run):
    return f'<p class="failure">{escape(run.failure)}</p>' if run.failure else ""


def comparison_html(baseline, regression, root, plot):
    if regression is None:
        return ""
    stats = " · ".join(f"{label} {value}" for label, value in count_line(regression))
    positions = shifted_positions(baseline, regression)
    review = verified_review_note(regression)
    return f'''
<section id="regression">
  <h2>移位回归 {run_header(regression)}</h2>
  <p>{escape(stats)}</p>
  {f'<p>{escape(positions)}</p>' if positions else ""}
  <p class="compact">实际选取顺序 {escape(selection_text(regression))}</p>
  {f'<p>{escape(review)}</p>' if review else ""}
  {failure_html(regression)}
  <div class="media-grid">
    <div>{video_html(regression, root)}</div>
    <div>{image_html("回归首帧 RGB-D 标注", regression.initial_scan / "annotated.png", root)}</div>
  </div>
  {html_table(INSTANCE_HEADERS, instance_rows(regression))}
  {html_table(TRIAL_HEADERS, trial_rows(regression))}
  {image_html("回归 HOLD 力与动作滑移曲线", plot, root) if plot else ""}
  {details_html(regression, root)}
</section>'''


def archive_html(attempts, baseline, root):
    if not attempts:
        return ""
    entries = []
    for run in attempts:
        entries.append(f'''
    <details>
      <summary>{escape(run.folder.name)}　{run_header(run)}</summary>
      {failure_html(run)}
      {video_html(run, root, preload="none") if run.video.is_file() else ""}
      {html_table(TRIAL_HEADERS, trial_rows(run)) if run.summary.get("trials") else ""}
      {details_html(run, root)}
    </details>''')
    timeline = layout_history(attempts, baseline)
    layout = layout_note(timeline)
    rest_notes = "".join(f"<p>{escape(note)}</p>" for note in legacy_rest_notes(attempts))
    return (f'<section id="archive"><h2>历史试验</h2><p>{escape(layout)}</p>'
            f'{rest_notes}{html_table(LAYOUT_HEADERS, layout_rows(timeline))}{"".join(entries)}</section>')


STYLE = """
:root{color-scheme:light;--ink:#162d25;--muted:#54665b;--line:#d7e3d8;--accent:#236747;
  font-family:system-ui,"Noto Sans CJK SC","Microsoft YaHei",sans-serif;background:#f4f6ee;color:var(--ink)}
*{box-sizing:border-box}
body{margin:0}main{width:min(1240px,100% - 2.3rem);margin:auto;padding:2.2rem 0 4rem}
header{border-bottom:1px solid var(--line);padding:0 0 1.35rem}
h1,h2,h3,p,figure{margin:0}h1{font-size:clamp(1.85rem,4.1vw,3.15rem);line-height:1.23;letter-spacing:-.045em}
h2{font-size:1.43rem;margin-bottom:1rem}h3{font-size:1rem;margin-bottom:.65rem}
a{color:var(--accent);text-underline-offset:.22em}a:hover{text-decoration-thickness:2px}
a:focus-visible,summary:focus-visible,[tabindex]:focus-visible{outline:2px solid #936214;outline-offset:4px}
section{padding:1.55rem 0;border-bottom:1px solid var(--line)}p{line-height:1.6}
nav,.links,.facts{display:flex;flex-wrap:wrap;gap:.6rem 1.1rem}
nav{margin-top:1rem;font-size:.92rem}.facts{margin:1.35rem 0 0;gap:.6rem}
.facts div{min-width:120px;padding:.65rem .95rem;background:#e4eee2;border-radius:.6rem}
.facts dt{font-size:.81rem;color:var(--muted)}.facts dd{margin:.23rem 0 0;font-weight:680;font-size:1.18rem}
.status{display:inline-block;background:#f4e6c7;color:#6d4311;font-size:.84rem;font-weight:700;
  border-radius:999px;padding:.25rem .62rem;vertical-align:middle;letter-spacing:0}
.status.pass{background:#dcecdc;color:#1c5840}
.media-grid{display:grid;grid-template-columns:1.35fr 1fr;gap:1.15rem;margin-bottom:.6rem}
video,img{display:block;width:100%;border-radius:.55rem}video{background:#182720}
.image-link{display:block;overflow:hidden;border-radius:.55rem}.links,.muted,figcaption{color:var(--muted);font-size:.92rem}
.links{margin:.5rem 0}.records{list-style:none;padding:0;display:block}.records li{padding:.4rem 0}
.records li a{display:inline-block;margin-left:.6rem}.raw{margin:.9rem 0}
.table-wrap{overflow-x:auto;margin:.9rem 0}.table-wrap th,.table-wrap td{padding:.63rem .7rem;text-align:left;vertical-align:top}
table{border-collapse:collapse;width:100%;font-size:.88rem;background:#fff}th{background:#e2ede4}
td{border-bottom:1px solid #e4eae2;white-space:nowrap}td:nth-child(8){white-space:normal;min-width:95px}
details{border-block-end:1px solid var(--line);padding:.75rem 0}summary{cursor:pointer;font-weight:650}
details video{max-width:760px;margin-top:.8rem}.failure{margin:.6rem 0;color:#813e2f;overflow-wrap:anywhere}
figcaption{margin:.65rem 0;line-height:1.55}.compact{margin-bottom:.65rem}
@media(max-width:780px){main{width:calc(100% - 1.45rem);padding-top:1.35rem}.media-grid{grid-template-columns:1fr}}
"""


def html_document(root, baseline, regression, attempts, plot, regression_plot):
    anchors = [("media", "视频与首帧"), ("results", "验收结果"), ("telemetry", "曲线"), ("files", "文件索引")]
    if regression:
        anchors.append(("regression", "移位回归"))
    if attempts:
        anchors.append(("archive", "历史试验"))
    nav = " ".join(f'<a href="#{target}">{label}</a>' for target, label in anchors)
    facts = "".join(f'<div><dt>{escape(label)}</dt><dd>{escape(str(value))}</dd></div>'
                    for label, value in count_line(baseline))
    config = baseline.config
    width_limit = mm(config.get("max_grasp_short_axis_m"))
    guard_band = mm(config.get("grading_guard_band_m"))
    force_note = ""
    review = verified_review_note(baseline)
    soft = baseline.summary.get("soft_force_n", config.get("soft_force_n"))
    abort = baseline.summary.get("abort_force_n", config.get("abort_force_n"))
    if soft is not None and abort is not None:
        force_note = f"图中两条水平线标示 {soft:g} N 软阈值和 {abort:g} N 停机阈值。"
    evidence = {"report.md": "Markdown 报告", "reproduction.md": "复现说明"}
    for label, image in (("主试验曲线 PNG", plot), ("回归曲线 PNG", regression_plot)):
        if image:
            evidence[image.name] = label
    return f'''<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Day 6 芒果连续分拣</title>
  <style>{STYLE}</style>
</head>
<body>
<main>
<header>
  <h1>Day 6 芒果连续分拣 {run_header(baseline)}</h1>
  <nav aria-label="报告章节">{nav}</nav>
  <dl class="facts">{facts}</dl>
</header>
<section id="media">
  <div class="media-grid">
    <div><h2>主试验视频</h2>{video_html(baseline, root)}</div>
    <figure><h2>首帧固定相机 RGB-D</h2>{image_html("初次扫描的目标、视觉轨迹及分区", baseline.initial_scan / "annotated.png", root)}
      <figcaption>图中矩形标注 RGB-D 检出的轨迹、分区及长短轴。</figcaption></figure>
  </div>
</section>
<section id="results">
  <h2>验收结果</h2>
  {failure_html(baseline)}
  <p class="compact">仿真时钟连续性 {boolean(baseline.summary.get("complete_physics_clock"))} ·
    初次视觉分区 {boolean(baseline.summary.get("initial_vision_decisions_passed"))} ·
    无重复选取 {boolean(baseline.summary.get("no_repeated_target"))}</p>
  <p class="compact">实际选取顺序 {escape(selection_text(baseline))}</p>
  <p>抓取宽度以短轴加测量不确定度判定，上限 {width_limit} mm。尺寸分级保护带参数 {guard_band} mm。</p>
  <p>{simulation_note(baseline)}</p>
  {f'<p>{escape(review)}</p>' if review else ""}
  {html_table(INSTANCE_HEADERS, instance_rows(baseline))}
  {html_table(TRIAL_HEADERS, trial_rows(baseline))}
</section>
<section id="telemetry">
  <h2>HOLD 力与动作滑移</h2>
  {f'<figure>{image_html("各轨迹 HOLD 的逐指力，以及抓取、搬运与落放的净高和滑移", plot, root)}'
   f'<figcaption>{force_note}滑移曲线显示至释放前。</figcaption></figure>' if plot else
   '<p class="muted">当前没有可绘制的抓取遥测。</p>'}
  <details><summary>关键阶段时间</summary>{html_table(TIMELINE_HEADERS, event_rows(baseline))}</details>
</section>
{comparison_html(baseline, regression, root, regression_plot)}
{archive_html(attempts, baseline, root)}
<section id="files">
  <h2>文件索引</h2>
  <div class="links"><a href="experiment_results.html">本页 HTML</a> {list_links(root, evidence, root)}</div>
  {details_html(baseline, root)}
</section>
</main>
</body>
</html>
'''


def md_table(headers, rows):
    def line(values):
        return "| " + " | ".join(str(value).replace("|", r"\|") for value in values) + " |"

    rows = list(rows)
    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)]) if rows else "无记录。"


def markdown_document(root, baseline, regression, attempts, plot, regression_plot):
    sections = ["# Day 6 芒果连续分拣", "[打开实验索引](experiment_results.html)"]
    if (root / "reproduction.md").is_file():
        sections[1] += " · [复现说明](reproduction.md)"
    sections.append(simulation_note(baseline))
    for title, run, image in (("主试验", baseline, plot), ("移位回归", regression, regression_plot)):
        if run is None:
            continue
        sections += [
            f"## {title} · {run.label}",
            "。".join(f"{label} {value}" for label, value in count_line(run)) + "。",
            f"实际选取顺序 {selection_text(run)}。",
        ]
        if run is regression and (positions := shifted_positions(baseline, regression)):
            sections.append(positions)
        if review_note := verified_review_note(run):
            sections.append(review_note)
        if run.failure:
            sections.append(f"**失败记录** · {run.failure}")
        sections += [
            md_table(INSTANCE_HEADERS, instance_rows(run)),
            md_table(TRIAL_HEADERS, trial_rows(run)),
        ]
        files = {
            "连续分拣视频": run.video, "首帧 RGB-D": run.initial_scan / "annotated.png",
            "HOLD 遥测曲线": image, "验收摘要": run.folder / "summary.json", "全程遥测": run.folder / "telemetry.csv",
            "状态时序": run.folder / "events.csv", "视觉决策": run.folder / "vision_decisions.json",
            "独立物理验收": run.folder / "independent_verification_physics.json",
            "独立验收": run.folder / "independent_verification.json",
        }
        sections.append(" · ".join(f"[{label}]({href(path, root)})" for label, path in files.items()
                                   if path is not None and path.is_file()))
    if attempts:
        sections.append("## 历史试验")
        layout = layout_note(layout_history(attempts, baseline))
        if layout:
            sections.append(layout)
        sections.extend(legacy_rest_notes(attempts))
        entries = []
        for run in attempts:
            nearby = {"验收摘要": run.folder / "summary.json", "试验回放": run.video, "状态时序": run.folder / "events.csv"}
            files = " · ".join(f"[{label}]({href(path, root)})" for label, path in nearby.items() if path.is_file())
            entries.append(f"- {run.folder.name} · {run.label}{f' · {run.failure}' if run.failure else ''}"
                           f"{f'。{files}' if files else ''}")
        sections.append("\n".join(entries))
    return "\n\n".join(sections) + "\n"


def choose_run(root, given):
    if given.is_absolute():
        return Run.read(given)
    under_root = root / given
    return Run.read(under_root if under_root.is_dir() else given.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Day 6 output directory")
    parser.add_argument("--baseline", type=Path, help="authoritative run, relative to root or an absolute path")
    parser.add_argument("--regression", type=Path, help="optional relocation regression run")
    args = parser.parse_args()
    root = args.root.resolve()
    archived = [Run.read(folder) for folder in sorted(root.glob("attempt_*")) if folder.is_dir()]
    regression = choose_run(root, args.regression) if args.regression else None
    if args.baseline:
        baseline = choose_run(root, args.baseline)
    else:
        eligible = [run for run in archived if run.summary and not run.summary.get("observe_only")
                    and (regression is None or run.folder != regression.folder)]
        baseline = next((run for run in reversed(eligible) if run.summary.get("passed")),
                        eligible[-1] if eligible else None)
    if baseline is None or not baseline.summary:
        parser.error("No baseline summary.json found. Pass --baseline after the run writes its summary.")
    if regression is not None and (not regression.summary or regression.folder == baseline.folder):
        parser.error("--regression requires a separate completed recording with summary.json.")
    alternatives = {run.folder for run in (baseline, regression) if run}
    attempts = [run for run in archived if run.folder not in alternatives]
    plot = root / "hold_telemetry.png"
    plot = plot if render_plot(baseline, plot) else None
    regression_plot = root / "regression_hold_telemetry.png"
    regression_plot = regression_plot if regression and render_plot(regression, regression_plot) else None
    (root / "report.md").write_text(
        markdown_document(root, baseline, regression, attempts, plot, regression_plot), encoding="utf-8")
    (root / "experiment_results.html").write_text(
        html_document(root, baseline, regression, attempts, plot, regression_plot), encoding="utf-8")


if __name__ == "__main__":
    main()
