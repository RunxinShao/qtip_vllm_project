"""生成中期汇报 slides（python-pptx，原生图表，可在 PowerPoint 里继续编辑）。

    pip install python-pptx pandas
    python slides/build_deck.py          # 读取 stage1/results/summary_*.csv，输出 slides/QTIP_vLLM_midterm.pptx

风格刻意保持朴素：白底、标题 + 要点 + 图/表，像普通课程汇报，不用装饰性卡片和徽章。
"""
import re
from pathlib import Path

import pandas as pd
from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "stage1" / "results"
OUT = ROOT / "slides" / "QTIP_vLLM_midterm.pptx"

BLACK = RGBColor(0x22, 0x22, 0x22)
NAVY = RGBColor(0x1F, 0x3A, 0x5F)
GRAY = RGBColor(0x66, 0x66, 0x66)
LIGHT = RGBColor(0xF2, 0xF2, 0xF2)
RULE = RGBColor(0xBF, 0xBF, 0xBF)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
# 图表用 matplotlib 默认色（tab:blue / tab:orange / tab:green），和 stage1/figures 里的图一致
C_BLUE = RGBColor(0x1F, 0x77, 0xB4)
C_ORANGE = RGBColor(0xFF, 0x7F, 0x0E)
C_GREEN = RGBColor(0x2C, 0xA0, 0x2C)
FONT = "Calibri"
MONO = "Consolas"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def _runs(p, content, size, color, bold=False, font=FONT):
    if isinstance(content, str):
        content = [(content, {})]
    for item in content:
        t, o = (item, {}) if isinstance(item, str) else item
        r = p.add_run()
        r.text = t
        r.font.size = Pt(o.get("size", size))
        r.font.bold = o.get("bold", bold)
        r.font.italic = o.get("italic", False)
        r.font.name = o.get("font", font)
        r.font.color.rgb = o.get("color", color)


def textbox(slide, x, y, w, h, content, size=18, color=BLACK, bold=False, font=FONT, align=PP_ALIGN.LEFT,
            anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = content if isinstance(content, list) and content and isinstance(content[0], list) else [content]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        _runs(p, para, size, color, bold, font)
    return tb


def bullets(slide, x, y, w, h, items, size=18, gap=8):
    """items: str / [(text, opts)...] / (level, str-or-runs)。level 1 用小一号字和短横线。"""
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, it in enumerate(items):
        level, content = it if isinstance(it, tuple) and isinstance(it[0], int) else (0, it)
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(int(Inches(0.3 + 0.35 * level))))
        pPr.set("indent", str(-int(Inches(0.25))))
        bu = etree.SubElement(pPr, qn("a:buChar"))
        bu.set("char", "•" if level == 0 else "–")
        _runs(p, content, size - 2 * level, BLACK)
    return tb


def title(slide, t):
    textbox(slide, Inches(0.6), Inches(0.4), Inches(12.1), Inches(0.8), t, size=30, bold=True, color=NAVY,
            anchor=MSO_ANCHOR.BOTTOM)
    ln = slide.shapes.add_connector(1, Inches(0.6), Inches(1.3), Inches(12.73), Inches(1.3))
    ln.line.color.rgb = RULE
    ln.line.width = Pt(1)


def footer(slide, n):
    textbox(slide, Inches(0.6), Inches(7.0), Inches(8), Inches(0.3), "QTIP × vLLM · midterm", size=10, color=GRAY)
    textbox(slide, Inches(11.9), Inches(7.0), Inches(0.83), Inches(0.3), str(n), size=10, color=GRAY,
            align=PP_ALIGN.RIGHT)


def table(slide, x, y, w, rows, widths, size=13, h_row=0.4, bold_cols=()):
    tbl = slide.shapes.add_table(len(rows), len(rows[0]), x, y, w, Inches(h_row * len(rows))).table
    tbl.first_row = True
    tbl.horz_banding = False
    for j, wd in enumerate(widths):
        tbl.columns[j].width = Inches(wd)
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.04)
            c.text = v
            for p in c.text_frame.paragraphs:
                for run in p.runs:
                    run.font.size, run.font.name = Pt(size), FONT
                    run.font.bold = i == 0 or j in bold_cols
                    run.font.color.rgb = BLACK
            c.fill.solid()
            c.fill.fore_color.rgb = LIGHT if i == 0 else WHITE
    return tbl


def style_chart(chart, legend=True):
    chart.font.size = Pt(12)
    chart.font.name = FONT
    chart.font.color.rgb = BLACK
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.BOTTOM
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(12)


def axis_title(ax, t):
    ax.has_title = True
    ax.axis_title.text_frame.text = t
    r = ax.axis_title.text_frame.paragraphs[0].runs[0]
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(12), False, BLACK, FONT


def gridlines(ax):
    ax.has_major_gridlines = True
    ax.major_gridlines.format.line.color.rgb = RGBColor(0xE0, 0xE0, 0xE0)


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


# ================= 数据 =================
ppl = pd.read_csv(RES / "summary_ppl.csv", header=[0, 1], index_col=0)


def P(cfg, ds="wikitext2", be="qtip_official_eval_ppl"):
    try:
        return float(ppl.loc[cfg, (ds, be)])
    except KeyError:
        return float("nan")


sweep_path = RES / "summary_sweep.csv"
sweep = pd.read_csv(sweep_path) if sweep_path.exists() else None
kv_md = (RES / "summary_sweep.md").read_text() if (RES / "summary_sweep.md").exists() else ""
kv = {}
for line in kv_md.splitlines():
    m = re.match(r"\| (.+?) \| ([0-9.]+) \| (\d+) \| (\S+) \|", line)
    if m:
        kv[("awq4" if m.group(1).startswith("AWQ") else m.group(1).lower(), m.group(2))] = int(m.group(3))


# 结构：Part 1 问题（讲者 1，第 1–4 页）→ Part 2 进展（讲者 2，第 5–7 页）→ Part 3 计划（讲者 3，第 8–9 页）
# 项目重点：把 QTIP 实现进 vLLM；质量/速度对比是实现之后要回答的问题。

# ================= 1 标题 =================
s = prs.slides.add_slide(BLANK)
textbox(s, Inches(1), Inches(1.6), Inches(11.33), Inches(1.4),
        "Bringing QTIP Quantization into vLLM", size=40, bold=True, color=NAVY,
        align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.BOTTOM)
textbox(s, Inches(1.5), Inches(3.25), Inches(10.33), Inches(1.0),
        "Making the most accurate 2–4-bit quantization method run in a real LLM serving engine, "
        "and measuring what it costs", size=22, align=PP_ALIGN.CENTER)
textbox(s, Inches(1), Inches(4.9), Inches(11.33), Inches(1.0),
        [["[Speaker 1] · [Speaker 2] · [Speaker 3]"], [("Foundations of Generative AI · Nov 18, 2026", {"color": GRAY})]],
        size=18, align=PP_ALIGN.CENTER)
notes(s, "[Speaker 1, ~15 s] Hi, we're [names]. Our project is to make a new compression method for language "
         "models, QTIP, run inside vLLM, a widely used serving engine. I'll explain why, [Speaker 2] our progress, "
         "and [Speaker 3] our plan.")

# 讲稿基本都写在页面上，讲者照着页面读即可；备注里只留时长和交接句。

# ================= 2 背景：推理时发生了什么（依据课程：inference stack、自回归、GPU 存储层级） =================
s = prs.slides.add_slide(BLANK)
title(s, "Background: what happens when an LLM generates text")
bullets(s, Inches(0.6), Inches(1.55), Inches(6.5), Inches(5.3), [
    "A deployment has three layers: the model, an inference server such as vLLM, and the GPU.",
    "The model generates one token at a time. Each token is a full pass through the model.",
    "Almost all weights are in the linear layers of attention and feed-forward.",
    "Weights and the KV cache sit in GPU memory (HBM). The math happens in a tiny, fast on-chip SRAM.",
    [("So every token streams ~15 GB of weights from HBM into SRAM. With one user, this data movement, not the "
      "math, sets the speed.", {"bold": True})],
], size=18, gap=12)
tiers = [(2.3, "On-chip SRAM", "~20 MB · ~19 TB/s · tensor cores compute here"),
         (3.9, "HBM (GPU memory)", "80 GB · ~2 TB/s · weights + KV cache"),
         (5.3, "Host CPU memory", "large, but only ~12 GB/s to the GPU")]
for i, (w, h, d) in enumerate(tiers):
    x = Inches(7.4 + (5.4 - w) / 2)
    y = Inches(1.9 + i * 1.1)
    bx = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, Inches(w), Inches(0.92))
    bx.fill.solid()
    bx.fill.fore_color.rgb = LIGHT if i else RGBColor(0xDC, 0xE6, 0xF2)
    bx.line.color.rgb = RULE
    bx.shadow.inherit = False
    textbox(s, x + Inches(0.1), y + Inches(0.08), Inches(w - 0.2), Inches(0.8),
            [[(h, {"bold": True, "size": 14})], [(d, {"size": 12})]], align=PP_ALIGN.CENTER, size=12)
textbox(s, Inches(7.4), Inches(5.3), Inches(5.4), Inches(0.6),
        "GPU memory tiers (A100). Smaller boxes sit closer to the compute units and are faster.", size=12, color=GRAY,
        align=PP_ALIGN.CENTER)
notes(s, "[Speaker 1, ~70 s] Read the five bullets. Point at the HBM box when you reach bullet 4.")

# ================= 3 背景：仅权重量化，以及 QTIP 的不同 =================
s = prs.slides.add_slide(BLANK)
title(s, "Weight-only quantization, and where QTIP differs")
flow = [("In HBM", "weights stored in 2–4 bits instead of 16"),
        ("Move to SRAM", "4–8x fewer bytes per token"),
        ("Dequantize", "turn them back into 16-bit numbers"),
        ("Multiply", "on tensor cores, in 16-bit")]
for i, (h, d) in enumerate(flow):
    x = Inches(0.6 + i * 3.1)
    bx = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, Inches(1.55), Inches(2.75), Inches(1.0))
    bx.fill.solid()
    bx.fill.fore_color.rgb = RGBColor(0xDC, 0xE6, 0xF2) if h == "Dequantize" else LIGHT
    bx.line.color.rgb = NAVY if h == "Dequantize" else RULE
    bx.shadow.inherit = False
    textbox(s, x + Inches(0.15), Inches(1.63), Inches(2.45), Inches(0.9),
            [[(h, {"bold": True, "size": 15})], [(d, {})]], size=13)
    if i < 3:
        ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, x + Inches(2.8), Inches(1.9), Inches(0.25), Inches(0.3))
        ar.fill.solid()
        ar.fill.fore_color.rgb = GRAY
        ar.line.fill.background()
        ar.shadow.inherit = False
bullets(s, Inches(0.6), Inches(2.85), Inches(12.1), Inches(3.9), [
    "Weight-only quantization: store weights in 2–4 bits, move them to SRAM compressed, and turn them back into "
    "16-bit just before the multiply.",
    [("Gains: ", {"bold": True}), ("4–8x fewer bytes, and freed memory for KV cache, so more users at once. ", {}),
     ("Costs: ", {"bold": True}), ("the dequantize step and some accuracy.", {})],
    [("AWQ, GPTQ: ", {"bold": True}), ("cheap dequantize (integer × scale). Nearly lossless at 4 bits, much worse "
                                       "at 2–3 bits.", {})],
    [("QTIP (NeurIPS 2024): ", {"bold": True}), ("much more accurate at 2–3 bits, but a heavier dequantize "
                                                 "(bitstream window + table lookup).", {})],
    [("The gap: QTIP runs in no serving engine, including vLLM, so its real cost is unknown.", {"bold": True})],
], size=18, gap=12)
notes(s, "[Speaker 1, ~70 s] Walk through the four boxes in one sentence, then read the bullets.")

# ================= 4 目标与问题 =================
s = prs.slides.add_slide(BLANK)
title(s, "Project goal and questions")
textbox(s, Inches(0.6), Inches(1.6), Inches(12.1), Inches(0.9), [
    [("Goal: ", {"bold": True, "color": NAVY}),
     ("implement QTIP in vLLM so that it loads the official QTIP models, matches the official accuracy, and runs "
      "fast enough to be compared with AWQ and GPTQ.", {})]], size=20)
textbox(s, Inches(0.6), Inches(2.75), Inches(12.1), Inches(0.4), "Once it works, it lets us answer three questions:",
        size=17, bold=True)
bullets(s, Inches(0.6), Inches(3.25), Inches(12.1), Inches(3.5), [
    [("Q1 (correctness): ", {"bold": True}), ("does our vLLM version match the official QTIP accuracy?", {})],
    [("Q2 (speed): ", {"bold": True}),
     ("with one user, moving fewer bytes should make QTIP the fastest. With many users, each weight that is moved "
      "is reused many times, so computation dominates, and QTIP's heavier dequantize step may make it lose to "
      "AWQ. The QTIP paper only measured one request at a time, so nobody knows yet.", {})],
    [("Q3 (quality): ", {"bold": True}),
     ("at the same number of bits, how much more accurate is QTIP than AWQ and GPTQ?", {})],
], size=18, gap=10)
notes(s, "[Speaker 1, ~55 s] Read the goal and the three questions. Hand-off: \"[Speaker 2] will show where we are.\"")

# ================= 5 进展：质量 =================
s = prs.slides.add_slide(BLANK)
title(s, "Progress 1: we know what \"correct\" looks like")
bullets(s, Inches(0.6), Inches(1.55), Inches(6.2), Inches(5.3), [
    "To build QTIP into vLLM, we first need a target that tells us when our version is correct.",
    "Perplexity measures how well the model predicts real text (Wikitext2). Lower is better.",
    [("We ran QTIP's official code unchanged and matched the paper within 0.004 for all four models. ", {}),
     ("These are the numbers our vLLM version must reproduce.", {"bold": True})],
    "Our perplexity tool inside vLLM agrees with the official code to 0.001 on the original model, so it is ready "
    "to test our QTIP.",
    "Side note: a public 4-bit AWQ model scores 6.81, about the same as QTIP 3-bit.",
], size=16, gap=9)
xy = XyChartData()
sq = xy.add_series("QTIP (official)")
for c, b in (("qtip2", 2.01), ("qtip3", 3.01), ("qtip4", 4.01)):
    sq.add_data_point(b, P(c))
sa = xy.add_series("AWQ 4-bit")
sa.add_data_point(4.16, P("awq4", be="vllm"))
sb = xy.add_series("original 16-bit")
sb.add_data_point(1.8, P("bf16"))
sb.add_data_point(4.4, P("bf16"))
ch = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES, Inches(7.0), Inches(1.45), Inches(5.8), Inches(3.2), xy).chart
style_chart(ch)
ch.legend.font.size = Pt(11)
for ser, col, mk in zip(ch.series, (C_BLUE, C_ORANGE, GRAY),
                        (XL_MARKER_STYLE.CIRCLE, XL_MARKER_STYLE.SQUARE, XL_MARKER_STYLE.NONE)):
    ser.format.line.color.rgb = col
    ser.format.line.width = Pt(2 if col != GRAY else 1.25)
    ser.marker.style = mk
    ser.smooth = False
    if mk != XL_MARKER_STYLE.NONE:
        ser.marker.size = 8
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = col
        ser.marker.format.line.color.rgb = col
ch.series[1].format.line.fill.background()
ch.series[2].format.line.dash_style = 4
ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = 6.3, 8.0
ch.category_axis.minimum_scale, ch.category_axis.maximum_scale = 1.8, 4.4
gridlines(ch.value_axis)
axis_title(ch.value_axis, "perplexity")
axis_title(ch.category_axis, "bits per weight")
table(s, Inches(7.3), Inches(4.8), Inches(5.3), [
    ("Wikitext2 perplexity", "Ours", "Paper"),
    ("16-bit original", f"{P('bf16'):.3f}", "6.50"),
    ("QTIP 4-bit", f"{P('qtip4'):.3f}", "6.61"),
    ("QTIP 3-bit", f"{P('qtip3'):.3f}", "6.80"),
    ("QTIP 2-bit", f"{P('qtip2'):.3f}", "7.82"),
], widths=[2.5, 1.4, 1.4], size=12, h_row=0.3)
notes(s, "[Speaker 2, ~60 s] Thanks. Read the bullets; point at the table for 'within 0.004'.")

# ================= 6 进展：速度 =================
s = prs.slides.add_slide(BLANK)
title(s, "Progress 2: the speed baseline QTIP will be compared with")
bullets(s, Inches(0.6), Inches(1.55), Inches(6.2), Inches(5.3), [
    "Next, the speed test QTIP will go through: the original model and a 4-bit AWQ model, in the same vLLM, on the "
    "same GPU, with the same workload.",
    "We measure the time to generate each token while serving 1 to 128 requests at once.",
    "With 1 request, AWQ is 2.2x faster. That is less than its 3.2x fewer bytes, because about 2.4 ms per step "
    "does not depend on the weights.",
    "With 128 requests, AWQ is only 9% faster: computation, not memory, becomes the limit.",
    [("That is exactly where QTIP's extra decoding could hurt, and why we need QTIP inside vLLM to find out.",
      {"bold": True})],
], size=16, gap=9)
if sweep is not None and not sweep.empty:
    concs = sorted(sweep.concurrency.unique())
    b = sweep[sweep.config == "bf16"].set_index("concurrency").reindex(concs)
    a = sweep[sweep.config == "awq4"].set_index("concurrency").reindex(concs)
    cd = CategoryChartData()
    cd.categories = [str(c) for c in concs]
    cd.add_series("16-bit original", [round(v, 2) for v in b.tpot_ms])
    cd.add_series("AWQ 4-bit", [round(v, 2) for v in a.tpot_ms])
    ch = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(7.0), Inches(1.45), Inches(5.8), Inches(3.2), cd).chart
    style_chart(ch)
    ch.legend.font.size = Pt(11)
    for ser, col in zip(ch.series, (C_BLUE, C_ORANGE)):
        ser.format.line.color.rgb = col
        ser.format.line.width = Pt(2)
        ser.smooth = False
        ser.marker.style = XL_MARKER_STYLE.CIRCLE
        ser.marker.size = 6
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = col
        ser.marker.format.line.color.rgb = col
    gridlines(ch.value_axis)
    axis_title(ch.value_axis, "ms per token")
    axis_title(ch.category_axis, "requests served at once")
    rows = [("Requests", "16-bit (ms)", "AWQ (ms)", "Speedup")]
    for c in concs:
        rows.append((str(c), f"{b.tpot_ms[c]:.2f}", f"{a.tpot_ms[c]:.2f}", f"{b.tpot_ms[c] / a.tpot_ms[c]:.2f}x"))
    table(s, Inches(7.3), Inches(4.8), Inches(5.3), rows, widths=[1.3, 1.4, 1.3, 1.3], size=12, h_row=0.27)
textbox(s, Inches(0.6), Inches(6.7), Inches(6.2), Inches(0.3),
        "vLLM 0.32, A100-80GB, 128 input / 512 output tokens, mean of 3 runs", size=11, color=GRAY)
notes(s, "[Speaker 2, ~55 s] Read the bullets; point at where the two lines meet on the right.")

# ================= 7 进展：QTIP 进 vLLM 正在进行 =================
s = prs.slides.add_slide(BLANK)
title(s, "Progress 3: QTIP in vLLM, in progress")
bullets(s, Inches(0.6), Inches(1.55), Inches(7.5), Inches(5.3), [
    "QTIP inside vLLM, the main part of the project, is in progress.",
    "From the official code and model files, our implementation must handle:",
    (1, "loading 4 tensors per weight matrix (bitstream, two sign vectors, lookup table)"),
    (1, "a Hadamard rotation before and after each layer"),
    (1, "scaling the input by 1/32 and the output by 32"),
    (1, "decoding 2 weights per bitstream step"),
    (1, "splitting vLLM's merged q/k/v and gate/up layers"),
    "Shape-only tests would miss all of these, so we test against the official code.",
], size=18, gap=8)
textbox(s, Inches(8.5), Inches(1.55), Inches(4.3), Inches(0.4), "Status", size=17, bold=True)
bullets(s, Inches(8.5), Inches(2.05), Inches(4.3), Inches(4.7), [
    [("Done: ", {"bold": True}), ("software setups, accuracy target, speed baseline.", {})],
    [("In progress: ", {"bold": True}), ("loading the official models, simple reference decoder.", {})],
    [("Blocked: ", {"bold": True}), ("public GPTQ models don't load in vLLM 0.32; we quantize our own.", {})],
    [("Changed: ", {"bold": True}), ("A100 instead of H200 (queue too long).", {})],
    [("Not started: ", {"bold": True}), ("GSM8K, ARC-c.", {})],
], size=16, gap=10)
notes(s, "[Speaker 2, ~65 s] Read the left side, then the status list. Hand-off: \"[Speaker 3] will explain how we'll "
         "build and check the rest.\"")

# ================= 8 计划：设计 =================
s = prs.slides.add_slide(BLANK)
title(s, "Plan: how QTIP goes into vLLM")
textbox(s, Inches(0.6), Inches(1.5), Inches(12.1), Inches(0.4), "For every layer, our implementation does four things:",
        size=17)
steps = [("1. Load", "read QTIP's files for each weight matrix; split vLLM's merged layers"),
         ("2. Rotate input", "random signs, then a fast Hadamard transform"),
         ("3. Decode + multiply", "1 request: official fused CUDA kernel. More requests: decode the matrix, "
                                  "then a standard multiply"),
         ("4. Undo rotation", "Hadamard transform and signs on the output")]
for i, (h, d) in enumerate(steps):
    x = Inches(0.6 + i * 3.1)
    bx = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, Inches(2.0), Inches(2.75), Inches(1.45))
    bx.fill.solid()
    bx.fill.fore_color.rgb = LIGHT
    bx.line.color.rgb = RULE
    bx.shadow.inherit = False
    textbox(s, x + Inches(0.15), Inches(2.1), Inches(2.45), Inches(1.3),
            [[(h, {"bold": True, "size": 16})], [(d, {})]], size=14)
    if i < 3:
        ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, x + Inches(2.8), Inches(2.58), Inches(0.25), Inches(0.3))
        ar.fill.solid()
        ar.fill.fore_color.rgb = GRAY
        ar.line.fill.background()
        ar.shadow.inherit = False
textbox(s, Inches(0.6), Inches(3.6), Inches(12.1), Inches(0.7),
        "It plugs in through vLLM's quantization plugin interface. The rest of vLLM (scheduling, attention, memory) "
        "stays the same, so speed comparisons with AWQ and GPTQ are fair.", size=16)
textbox(s, Inches(0.6), Inches(4.35), Inches(12.1), Inches(0.4),
        "We check correctness against the official code at four levels, from single weights up to perplexity:",
        size=16, bold=True)
table(s, Inches(0.6), Inches(4.8), Inches(12.1), [
    ("Level", "What we compare", "Pass if"),
    ("1", "decoded weights of one tile", "identical"),
    ("2", "output of one layer", "equal up to rounding"),
    ("3", "whole model: next-token predictions", "same predictions"),
    ("4", "perplexity on Wikitext2", "within 0.02 of official"),
], widths=[1.0, 6.6, 4.5], size=14, h_row=0.36)
notes(s, "[Speaker 3, ~70 s] Thanks. Read the lead sentence and the four boxes, then the two sentences below.")

# ================= 9 计划：时间线 =================
s = prs.slides.add_slide(BLANK)
title(s, "Plan: milestones to the Dec 16 poster")
table(s, Inches(0.6), Inches(1.55), Inches(12.1), [
    ("Dates", "Milestone", "Work"),
    ("11/19 – 11/26", "M1: loads", "official QTIP models load in vLLM; simple PyTorch decoding; checks 1–2 pass"),
    ("11/26 – 12/4", "M2: correct", "whole model runs; checks 3–4 pass (perplexity within 0.02)"),
    ("12/1 – 12/9", "M3: fast", "CUDA kernels connected; one layer timed at batch 1–256; speed sweep vs. AWQ/GPTQ"),
    ("in parallel", "Baselines", "quantize our own AWQ and GPTQ; perplexity, GSM8K, ARC-c"),
    ("12/10 – 12/16", "Poster", "write-up due 12/18"),
], widths=[2.0, 2.0, 8.1], size=14, h_row=0.42)
textbox(s, Inches(0.6), Inches(4.35), Inches(5.8), Inches(0.4), "On the poster in any case", size=16, bold=True)
bullets(s, Inches(0.6), Inches(4.85), Inches(5.8), Inches(1.9), [
    "QTIP in vLLM, and which correctness checks it passes",
    "Accuracy of QTIP vs. our AWQ/GPTQ at 2, 3, 4 bits",
    "Speed vs. requests for the baselines",
], size=15, gap=6)
textbox(s, Inches(6.9), Inches(4.35), Inches(5.8), Inches(0.4), "Depends on the kernel work", size=16, bold=True)
bullets(s, Inches(6.9), Inches(4.85), Inches(5.8), Inches(1.9), [
    "QTIP in the speed vs. requests plot (Q2)",
    "No fast kernel by 12/6: time a single layer instead, and say so",
    "Perplexity still off by 12/4: report which check fails and why",
], size=15, gap=6)
notes(s, '[Speaker 3, ~65 s] Read the milestones (dates + milestone + one phrase each), then the two columns. End: "Thanks, we\'re happy to take questions."')

PART = {2: "Part 1 · Question", 3: "Part 1 · Question", 4: "Part 1 · Question", 5: "Part 2 · Progress",
        6: "Part 2 · Progress", 7: "Part 2 · Progress", 8: "Part 3 · Plan", 9: "Part 3 · Plan"}
for i, sl in enumerate(prs.slides, start=1):
    if i >= 2:
        footer(sl, i)
        textbox(sl, Inches(9.73), Inches(0.15), Inches(3.0), Inches(0.3), PART[i], size=11, color=GRAY,
                align=PP_ALIGN.RIGHT)
prs.save(OUT)
print("saved", OUT)
