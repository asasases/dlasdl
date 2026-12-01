"""Generate a simplified white-minimalist 1-page editable PPTX and high-res PNG flowchart."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

SLIDE_W = 13.333
SLIDE_H = 7.500

# White minimalist palette
C_BG = "#FFFFFF"
C_DARK = "#0F172A"
C_TEXT = "#334155"
C_MUTED = "#64748B"
C_LINE = "#E2E8F0"
C_BORDER = "#CBD5E1"
C_INPUT_BG = "#F8FAFC"

C_BLUE = "#2563EB"
C_BLUE_BG = "#F0F7FF"
C_BLUE_BD = "#BFDBFE"

C_TEAL = "#0D9488"
C_TEAL_DARK = "#0F766E"
C_TEAL_BG = "#F2FBF9"
C_TEAL_BD = "#99F6E4"

C_GREEN = "#059669"
C_GREEN_BG = "#ECFDF5"
C_GREEN_BD = "#A7F3D0"

C_INDIGO = "#1D4ED8"
C_INDIGO_BG = "#EFF6FF"
C_INDIGO_BD = "#BFDBFE"

C_AMBER = "#D97706"
C_AMBER_BG = "#FFFBEB"
C_AMBER_BD = "#FDE68A"


def _hex_to_rgb(hex_str: str) -> RGBColor:
    s = hex_str.lstrip("#")
    return RGBColor(int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


# ---------------------------------------------------------------------------
# Matplotlib PNG Renderer (top-down y_top in [0, 7.5])
# ---------------------------------------------------------------------------

def _my(y_top: float, h: float = 0.0) -> float:
    return SLIDE_H - (y_top + h)


def _draw_box_png(
    ax: plt.Axes,
    x: float,
    y_top: float,
    w: float,
    h: float,
    fill: str,
    edge: str,
    lw: float = 1.1,
    radius: float = 0.09,
    linestyle: str = "-",
    zorder: int = 2,
) -> None:
    patch = FancyBboxPatch(
        (x, _my(y_top, h)),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=fill,
        edgecolor=edge,
        linewidth=lw,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)


def _draw_text_png(
    ax: plt.Axes,
    x: float,
    y_top: float,
    text: str,
    size: float = 10.0,
    color: str = C_DARK,
    bold: bool = False,
    ha: str = "left",
    va: str = "top",
    linespacing: float = 1.38,
    zorder: int = 8,
) -> None:
    ax.text(
        x,
        SLIDE_H - y_top,
        text,
        fontsize=size,
        color=color,
        fontweight="bold" if bold else "normal",
        ha=ha,
        va=va,
        linespacing=linespacing,
        zorder=zorder,
    )


def _draw_arrow_png(
    ax: plt.Axes,
    pts: list[Tuple[float, float]],
    color: str = C_MUTED,
    lw: float = 1.5,
    dashed: bool = False,
    zorder: int = 4,
) -> None:
    if len(pts) < 2:
        return
    if len(pts) > 2:
        xs = [p[0] for p in pts[:-1]]
        ys = [SLIDE_H - p[1] for p in pts[:-1]]
        ax.plot(
            xs,
            ys,
            color=color,
            linewidth=lw,
            linestyle="--" if dashed else "-",
            solid_capstyle="round",
            zorder=zorder,
        )
    p0 = (pts[-2][0], SLIDE_H - pts[-2][1])
    p1 = (pts[-1][0], SLIDE_H - pts[-1][1])
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=5.5,head_width=3.5",
        color=color,
        linewidth=lw,
        linestyle="--" if dashed else "-",
        shrinkA=0,
        shrinkB=0,
        zorder=zorder,
    )
    ax.add_patch(arr)


def render_png(out_path: Path) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(SLIDE_W, SLIDE_H), dpi=200, facecolor=C_BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=C_BG)
    ax.set_xlim(0, SLIDE_W)
    ax.set_ylim(0, SLIDE_H)
    ax.axis("off")

    # 1. Header
    _draw_box_png(ax, 0.45, 0.28, 0.08, 0.62, C_DARK, C_DARK, lw=0, radius=0.02)
    _draw_text_png(ax, 0.65, 0.24, "开放世界图像分类 · 整体方案流程图", size=21, color=C_DARK, bold=True)
    _draw_text_png(
        ax,
        0.65,
        0.66,
        "已知类别本地秒出 · 未知类别单次联网与 CLIP 视觉验真 · 免标注自进化",
        size=10.8,
        color=C_MUTED,
    )

    pills = [
        (8.35, 1.35, "本地 CLIP", C_BLUE_BG, C_BLUE_BD, C_BLUE),
        (9.84, 1.45, "GLM 多模态", C_TEAL_BG, C_TEAL_BD, C_TEAL_DARK),
        (11.43, 1.45, "严格 1 次搜网", C_INPUT_BG, C_BORDER, C_DARK),
    ]
    for px, pw, ptxt, pbg, pbd, pfg in pills:
        _draw_box_png(ax, px, 0.34, pw, 0.38, pbg, pbd, lw=1.0, radius=0.17)
        _draw_text_png(ax, px + pw / 2, 0.53, ptxt, size=9.5, color=pfg, bold=True, ha="center", va="center")

    ax.plot([0.45, 12.88], [SLIDE_H - 1.08, SLIDE_H - 1.08], color=C_LINE, linewidth=1.1, zorder=1)

    # 2. Col 1: Input
    _draw_box_png(ax, 0.45, 2.36, 1.55, 2.15, C_INPUT_BG, C_BORDER, lw=1.2, radius=0.10)
    _draw_text_png(ax, 1.225, 2.72, "任意图像输入", size=12.0, color=C_DARK, bold=True, ha="center")
    _draw_text_png(
        ax,
        1.225,
        3.22,
        "· 未知场景\n· 未知类别\n· 无标注数据",
        size=9.8,
        color=C_TEXT,
        ha="center",
        linespacing=1.55,
    )
    _draw_arrow_png(ax, [(2.00, 3.44), (2.30, 3.44)], color=C_DARK, lw=1.5)

    # 3. Col 2: Fast Path
    _draw_box_png(ax, 2.30, 1.28, 2.65, 4.22, C_BLUE_BG, C_BLUE_BD, lw=1.3, radius=0.12)
    _draw_text_png(ax, 2.48, 1.40, "快通道 · 本地毫秒级", size=11.0, color=C_BLUE, bold=True)

    _draw_box_png(ax, 2.48, 1.82, 2.29, 1.44, C_BG, C_BLUE_BD, lw=1.0, radius=0.09)
    _draw_text_png(ax, 3.625, 2.02, "CLIP 匹配与记忆检索", size=10.3, color=C_DARK, bold=True, ha="center")
    _draw_text_png(
        ax,
        3.625,
        2.44,
        "提取图像特征，优先比对\n本地记忆库与常见类别",
        size=9.0,
        color=C_TEXT,
        ha="center",
        linespacing=1.45,
    )

    _draw_arrow_png(ax, [(3.625, 3.26), (3.625, 3.54)], color=C_BLUE, lw=1.3)

    _draw_box_png(ax, 2.48, 3.54, 2.29, 1.68, C_BG, C_BLUE_BD, lw=1.0, radius=0.09)
    _draw_text_png(ax, 3.625, 3.74, "未知样本拦截门控", size=10.3, color=C_DARK, bold=True, ha="center")
    _draw_text_png(
        ax,
        3.625,
        4.14,
        "引入 NegLabel 负词对比\n结合置信度自动区分\n“已知”与“未见过”",
        size=9.0,
        color=C_TEXT,
        ha="center",
        linespacing=1.45,
    )

    # Bypass arrow -> Col 4 Card 1
    _draw_arrow_png(ax, [(4.77, 2.54), (5.06, 2.54), (5.06, 1.62), (10.12, 1.62)], color=C_GREEN, lw=1.6, zorder=4)
    _draw_box_png(ax, 6.00, 1.43, 3.42, 0.38, C_GREEN_BG, C_GREEN_BD, lw=1.0, radius=0.16, zorder=6)
    _draw_text_png(
        ax,
        7.71,
        1.62,
        "已知 / 记忆命中 · 零联网 · 约 40 毫秒",
        size=9.0,
        color=C_GREEN,
        bold=True,
        ha="center",
        va="center",
        zorder=8,
    )

    # Intercept arrow -> Col 3
    _draw_arrow_png(ax, [(4.77, 4.30), (5.32, 4.30)], color=C_TEAL, lw=1.6, zorder=4)
    _draw_text_png(ax, 5.04, 4.14, "拦截\n未知", size=8.4, color=C_TEAL_DARK, bold=True, ha="center", va="bottom", linespacing=1.15)

    # 4. Col 3: Slow Path
    _draw_box_png(ax, 5.32, 2.06, 4.48, 3.44, C_TEAL_BG, C_TEAL_BD, lw=1.3, radius=0.12)
    _draw_text_png(
        ax,
        5.50,
        2.18,
        "慢通道 · 仅未知样本触发（全程仅 1 次联网）",
        size=10.6,
        color=C_TEAL_DARK,
        bold=True,
    )

    step_cards = [
        (5.48, 1.28, "1. GLM 提取线索", "识别文字(OCR)与外观\n生成搜词与兜底大类"),
        (6.92, 1.28, "2. 单次 Bing 搜图", "1 次请求同时拉取\n参考图与网页标题"),
        (8.36, 1.28, "3. CLIP 图-图精排", "比对原图与参考图\n选出外观最像结果"),
    ]
    for sx, sw, stitle, sbody in step_cards:
        _draw_box_png(ax, sx, 2.54, sw, 1.32, C_BG, C_TEAL_BD, lw=1.0, radius=0.09)
        _draw_text_png(ax, sx + sw / 2, 2.74, stitle, size=9.6, color=C_TEAL_DARK, bold=True, ha="center")
        _draw_text_png(ax, sx + sw / 2, 3.16, sbody, size=8.6, color=C_TEXT, ha="center", linespacing=1.42)

    _draw_arrow_png(ax, [(6.76, 3.20), (6.92, 3.20)], color=C_TEAL, lw=1.3)
    _draw_arrow_png(ax, [(8.20, 3.20), (8.36, 3.20)], color=C_TEAL, lw=1.3)
    _draw_arrow_png(ax, [(9.00, 3.86), (9.00, 4.02), (6.22, 4.02), (6.22, 4.18)], color=C_TEAL, lw=1.2)

    # Decision Box
    _draw_box_png(ax, 5.48, 4.18, 1.48, 1.00, C_BG, C_TEAL, lw=1.2, radius=0.10)
    _draw_text_png(ax, 6.22, 4.68, "视觉相似度\n达标？", size=9.8, color=C_DARK, bold=True, ha="center", va="center", linespacing=1.35)

    # Branch Yes
    _draw_box_png(ax, 7.24, 4.08, 2.40, 0.56, C_INDIGO_BG, C_INDIGO_BD, lw=1.0, radius=0.08)
    _draw_text_png(
        ax,
        8.44,
        4.36,
        "按最像参考图标题提炼标准名",
        size=8.8,
        color=C_INDIGO,
        bold=True,
        ha="center",
        va="center",
    )
    _draw_arrow_png(ax, [(6.96, 4.48), (7.24, 4.36)], color=C_INDIGO, lw=1.3)
    _draw_text_png(ax, 7.08, 4.24, "是", size=8.4, color=C_INDIGO, bold=True, ha="center")

    # Branch No
    _draw_box_png(ax, 7.24, 4.78, 2.40, 0.56, C_AMBER_BG, C_AMBER_BD, lw=1.0, radius=0.08)
    _draw_text_png(
        ax,
        8.44,
        5.06,
        "不盲猜型号 · 启用兜底大类",
        size=8.8,
        color=C_AMBER,
        bold=True,
        ha="center",
        va="center",
    )
    _draw_arrow_png(ax, [(6.96, 4.86), (7.24, 5.06)], color=C_AMBER, lw=1.3)
    _draw_text_png(ax, 7.08, 5.04, "否", size=8.4, color=C_AMBER, bold=True, ha="center")

    _draw_arrow_png(ax, [(9.64, 4.36), (9.92, 4.36), (9.92, 3.40), (10.12, 3.40)], color=C_INDIGO, lw=1.5)
    _draw_arrow_png(ax, [(9.64, 5.06), (10.12, 5.06)], color=C_AMBER, lw=1.5)

    # 5. Col 4: Outputs
    _draw_box_png(ax, 10.12, 1.28, 2.76, 1.22, C_GREEN_BG, C_GREEN_BD, lw=1.2, radius=0.10)
    _draw_text_png(ax, 10.30, 1.42, "已知 / 记忆秒出", size=10.5, color=C_GREEN, bold=True)
    _draw_text_png(
        ax,
        10.30,
        1.78,
        "本地直接输出，零接口消耗\n例：猫（约 42 毫秒）",
        size=8.9,
        color=C_TEXT,
        linespacing=1.42,
    )

    _draw_box_png(ax, 10.12, 2.72, 2.76, 1.36, C_INDIGO_BG, C_INDIGO_BD, lw=1.2, radius=0.10)
    _draw_text_png(ax, 10.30, 2.86, "未知精准定名", size=10.5, color=C_INDIGO, bold=True)
    _draw_text_png(
        ax,
        10.30,
        3.22,
        "视觉验真通过，输出具体型号\n例：宇树 Go2 四足机器人",
        size=8.9,
        color=C_TEXT,
        linespacing=1.42,
    )

    _draw_box_png(ax, 10.12, 4.28, 2.76, 1.22, C_AMBER_BG, C_AMBER_BD, lw=1.2, radius=0.10)
    _draw_text_png(ax, 10.30, 4.42, "安全兜底输出", size=10.5, color=C_AMBER, bold=True)
    _draw_text_png(
        ax,
        10.30,
        4.78,
        "参考图不符时拒绝编造，输出大类\n例：工程装载机",
        size=8.9,
        color=C_TEXT,
        linespacing=1.42,
    )

    # Dashed Memory Feedback Loop
    _draw_arrow_png(
        ax,
        [(12.88, 3.40), (13.10, 3.40), (13.10, 5.84), (3.625, 5.84), (3.625, 5.50)],
        color=C_BLUE,
        lw=1.3,
        dashed=True,
        zorder=4,
    )
    _draw_box_png(ax, 6.22, 5.66, 2.98, 0.36, C_BG, C_BLUE_BD, lw=1.0, radius=0.15, zorder=6)
    _draw_text_png(
        ax,
        7.71,
        5.84,
        "新类写入本地记忆 · 下次直接秒出",
        size=8.6,
        color=C_BLUE,
        bold=True,
        ha="center",
        va="center",
        zorder=8,
    )

    # 6. Bottom 3 Minimalist Highlights
    bottom_cards = [
        (0.45, "精准拦截", "NegLabel 有效拦住 CLIP 过自信错分"),
        (4.69, "单次极速", "1 次 Bing 图文联搜替代多轮检索，速度翻倍"),
        (8.93, "拒绝幻觉", "CLIP 图-图验真打破自证，不匹配自动兜底"),
    ]
    for bx, btitle, bbody in bottom_cards:
        _draw_box_png(ax, bx, 6.26, 3.95, 0.90, C_INPUT_BG, C_BORDER, lw=1.0, radius=0.09)
        _draw_text_png(ax, bx + 0.18, 6.40, btitle, size=10.2, color=C_DARK, bold=True)
        _draw_text_png(ax, bx + 0.18, 6.76, bbody, size=9.0, color=C_TEXT)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=C_BG)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Editable PowerPoint PPTX Renderer (python-pptx)
# ---------------------------------------------------------------------------

def _ppt_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_hex: str,
    line_hex: Optional[str] = None,
    line_pt: float = 1.0,
    rounded: bool = True,
    dashed: bool = False,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded and len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.08
    shp.fill.solid()
    shp.fill.fore_color.rgb = _hex_to_rgb(fill_hex)
    if line_hex is not None and line_pt > 0:
        shp.line.color.rgb = _hex_to_rgb(line_hex)
        shp.line.width = Pt(line_pt)
        if dashed:
            from pptx.enum.dml import MSO_LINE_DASH_STYLE

            shp.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def _ppt_text(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    size_pt: float = 10.0,
    color_hex: str = C_DARK,
    bold: bool = False,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    font_name: str = "Microsoft YaHei",
    line_spacing: float = 1.25,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)

    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        run = p.add_run()
        run.text = line
        run.font.name = font_name
        run.font.size = Pt(size_pt)
        run.font.bold = bold
        run.font.color.rgb = _hex_to_rgb(color_hex)
    return tb


def _ppt_arrow_line(
    slide,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color_hex: str = C_MUTED,
    pt_w: float = 1.5,
    dashed: bool = False,
    arrow_end: bool = True,
):
    from lxml import etree
    from pptx.enum.shapes import MSO_CONNECTOR
    from pptx.oxml.ns import qn

    conn = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    conn.line.color.rgb = _hex_to_rgb(color_hex)
    conn.line.width = Pt(pt_w)
    if dashed:
        from pptx.enum.dml import MSO_LINE_DASH_STYLE

        conn.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    if arrow_end:
        ln = conn.line._get_or_add_ln()
        tail_end = etree.SubElement(ln, qn("a:tailEnd"))
        tail_end.set("type", "triangle")
        tail_end.set("w", "med")
        tail_end.set("len", "med")
    return conn


def _ppt_poly_arrow(
    slide,
    pts: list[Tuple[float, float]],
    color_hex: str = C_MUTED,
    pt_w: float = 1.5,
    dashed: bool = False,
) -> None:
    for i in range(len(pts) - 1):
        is_last = i == len(pts) - 2
        _ppt_arrow_line(
            slide,
            pts[i][0],
            pts[i][1],
            pts[i + 1][0],
            pts[i + 1][1],
            color_hex=color_hex,
            pt_w=pt_w,
            dashed=dashed,
            arrow_end=is_last,
        )


def render_pptx(out_path: Path) -> None:
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = _hex_to_rgb(C_BG)

    # 1. Header
    _ppt_rect(slide, 0.45, 0.28, 0.08, 0.62, C_DARK, rounded=False)
    _ppt_text(slide, 0.63, 0.20, 7.20, 0.42, "开放世界图像分类 · 整体方案流程图", size_pt=21, color_hex=C_DARK, bold=True)
    _ppt_text(
        slide,
        0.63,
        0.63,
        7.50,
        0.30,
        "已知类别本地秒出 · 未知类别单次联网与 CLIP 视觉验真 · 免标注自进化",
        size_pt=10.5,
        color_hex=C_MUTED,
    )

    pills = [
        (8.35, 1.35, "本地 CLIP", C_BLUE_BG, C_BLUE_BD, C_BLUE),
        (9.84, 1.45, "GLM 多模态", C_TEAL_BG, C_TEAL_BD, C_TEAL_DARK),
        (11.43, 1.45, "严格 1 次搜网", C_INPUT_BG, C_BORDER, C_DARK),
    ]
    for px, pw, ptxt, pbg, pbd, pfg in pills:
        _ppt_rect(slide, px, 0.34, pw, 0.38, pbg, pbd, line_pt=1.0)
        _ppt_text(
            slide,
            px,
            0.34,
            pw,
            0.38,
            ptxt,
            size_pt=9.5,
            color_hex=pfg,
            bold=True,
            align=PP_ALIGN.CENTER,
            valign=MSO_ANCHOR.MIDDLE,
        )

    _ppt_rect(slide, 0.45, 1.07, 12.43, 0.015, C_LINE, rounded=False)

    # 2. Col 1: Input
    _ppt_rect(slide, 0.45, 2.36, 1.55, 2.15, C_INPUT_BG, C_BORDER, line_pt=1.2)
    _ppt_text(slide, 0.49, 2.68, 1.47, 0.36, "任意图像输入", size_pt=12, color_hex=C_DARK, bold=True, align=PP_ALIGN.CENTER)
    _ppt_text(
        slide,
        0.49,
        3.18,
        1.47,
        1.05,
        "· 未知场景\n· 未知类别\n· 无标注数据",
        size_pt=9.5,
        color_hex=C_TEXT,
        align=PP_ALIGN.CENTER,
        line_spacing=1.40,
    )
    _ppt_arrow_line(slide, 2.00, 3.44, 2.30, 3.44, color_hex=C_DARK, pt_w=1.5)

    # 3. Col 2: Fast Path
    _ppt_rect(slide, 2.30, 1.28, 2.65, 4.22, C_BLUE_BG, C_BLUE_BD, line_pt=1.3)
    _ppt_text(slide, 2.44, 1.36, 2.40, 0.30, "快通道 · 本地毫秒级", size_pt=11, color_hex=C_BLUE, bold=True)

    _ppt_rect(slide, 2.48, 1.82, 2.29, 1.44, C_BG, C_BLUE_BD, line_pt=1.0)
    _ppt_text(slide, 2.52, 1.98, 2.21, 0.30, "CLIP 匹配与记忆检索", size_pt=10.3, color_hex=C_DARK, bold=True, align=PP_ALIGN.CENTER)
    _ppt_text(
        slide,
        2.52,
        2.38,
        2.21,
        0.72,
        "提取图像特征，优先比对\n本地记忆库与常见类别",
        size_pt=9.0,
        color_hex=C_TEXT,
        align=PP_ALIGN.CENTER,
        line_spacing=1.32,
    )

    _ppt_arrow_line(slide, 3.625, 3.26, 3.625, 3.54, color_hex=C_BLUE, pt_w=1.3)

    _ppt_rect(slide, 2.48, 3.54, 2.29, 1.68, C_BG, C_BLUE_BD, line_pt=1.0)
    _ppt_text(slide, 2.52, 3.70, 2.21, 0.30, "未知样本拦截门控", size_pt=10.3, color_hex=C_DARK, bold=True, align=PP_ALIGN.CENTER)
    _ppt_text(
        slide,
        2.52,
        4.10,
        2.21,
        0.95,
        "引入 NegLabel 负词对比\n结合置信度自动区分\n“已知”与“未见过”",
        size_pt=9.0,
        color_hex=C_TEXT,
        align=PP_ALIGN.CENTER,
        line_spacing=1.32,
    )

    # Bypass arrow -> Col 4 Card 1 (line first, pill on top)
    _ppt_poly_arrow(slide, [(4.77, 2.54), (5.06, 2.54), (5.06, 1.62), (10.12, 1.62)], color_hex=C_GREEN, pt_w=1.6)
    _ppt_rect(slide, 6.00, 1.43, 3.42, 0.38, C_GREEN_BG, C_GREEN_BD, line_pt=1.0)
    _ppt_text(
        slide,
        6.00,
        1.43,
        3.42,
        0.38,
        "已知 / 记忆命中 · 零联网 · 约 40 毫秒",
        size_pt=8.9,
        color_hex=C_GREEN,
        bold=True,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    _ppt_arrow_line(slide, 4.77, 4.30, 5.32, 4.30, color_hex=C_TEAL, pt_w=1.6)
    _ppt_text(slide, 4.80, 3.84, 0.50, 0.42, "拦截\n未知", size_pt=8.2, color_hex=C_TEAL_DARK, bold=True, align=PP_ALIGN.CENTER)

    # 4. Col 3: Slow Path
    _ppt_rect(slide, 5.32, 2.06, 4.48, 3.44, C_TEAL_BG, C_TEAL_BD, line_pt=1.3)
    _ppt_text(
        slide,
        5.46,
        2.14,
        4.22,
        0.30,
        "慢通道 · 仅未知样本触发（全程仅 1 次联网）",
        size_pt=10.5,
        color_hex=C_TEAL_DARK,
        bold=True,
    )

    step_cards = [
        (5.48, 1.28, "1. GLM 提取线索", "识别文字(OCR)与外观\n生成搜词与兜底大类"),
        (6.92, 1.28, "2. 单次 Bing 搜图", "1 次请求同时拉取\n参考图与网页标题"),
        (8.36, 1.28, "3. CLIP 图-图精排", "比对原图与参考图\n选出外观最像结果"),
    ]
    for sx, sw, stitle, sbody in step_cards:
        _ppt_rect(slide, sx, 2.54, sw, 1.32, C_BG, C_TEAL_BD, line_pt=1.0)
        _ppt_text(slide, sx + 0.03, 2.70, sw - 0.06, 0.28, stitle, size_pt=9.5, color_hex=C_TEAL_DARK, bold=True, align=PP_ALIGN.CENTER)
        _ppt_text(slide, sx + 0.03, 3.12, sw - 0.06, 0.65, sbody, size_pt=8.4, color_hex=C_TEXT, align=PP_ALIGN.CENTER, line_spacing=1.30)

    _ppt_arrow_line(slide, 6.76, 3.20, 6.92, 3.20, color_hex=C_TEAL, pt_w=1.3)
    _ppt_arrow_line(slide, 8.20, 3.20, 8.36, 3.20, color_hex=C_TEAL, pt_w=1.3)
    _ppt_poly_arrow(slide, [(9.00, 3.86), (9.00, 4.02), (6.22, 4.02), (6.22, 4.18)], color_hex=C_TEAL, pt_w=1.2)

    _ppt_rect(slide, 5.48, 4.18, 1.48, 1.00, C_BG, C_TEAL, line_pt=1.2)
    _ppt_text(
        slide,
        5.50,
        4.20,
        1.44,
        0.96,
        "视觉相似度\n达标？",
        size_pt=9.8,
        color_hex=C_DARK,
        bold=True,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    _ppt_rect(slide, 7.24, 4.08, 2.40, 0.56, C_INDIGO_BG, C_INDIGO_BD, line_pt=1.0)
    _ppt_text(
        slide,
        7.26,
        4.08,
        2.36,
        0.56,
        "按最像参考图标题提炼标准名",
        size_pt=8.7,
        color_hex=C_INDIGO,
        bold=True,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )
    _ppt_arrow_line(slide, 6.96, 4.48, 7.24, 4.36, color_hex=C_INDIGO, pt_w=1.3)
    _ppt_text(slide, 6.96, 4.16, 0.25, 0.24, "是", size_pt=8.3, color_hex=C_INDIGO, bold=True, align=PP_ALIGN.CENTER)

    _ppt_rect(slide, 7.24, 4.78, 2.40, 0.56, C_AMBER_BG, C_AMBER_BD, line_pt=1.0)
    _ppt_text(
        slide,
        7.26,
        4.78,
        2.36,
        0.56,
        "不盲猜型号 · 启用兜底大类",
        size_pt=8.7,
        color_hex=C_AMBER,
        bold=True,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )
    _ppt_arrow_line(slide, 6.96, 4.86, 7.24, 5.06, color_hex=C_AMBER, pt_w=1.3)
    _ppt_text(slide, 6.96, 4.96, 0.25, 0.24, "否", size_pt=8.3, color_hex=C_AMBER, bold=True, align=PP_ALIGN.CENTER)

    _ppt_poly_arrow(slide, [(9.64, 4.36), (9.92, 4.36), (9.92, 3.40), (10.12, 3.40)], color_hex=C_INDIGO, pt_w=1.5)
    _ppt_arrow_line(slide, 9.64, 5.06, 10.12, 5.06, color_hex=C_AMBER, pt_w=1.5)

    # 5. Col 4: Outputs
    _ppt_rect(slide, 10.12, 1.28, 2.76, 1.22, C_GREEN_BG, C_GREEN_BD, line_pt=1.2)
    _ppt_text(slide, 10.26, 1.38, 2.48, 0.28, "已知 / 记忆秒出", size_pt=10.5, color_hex=C_GREEN, bold=True)
    _ppt_text(
        slide,
        10.26,
        1.74,
        2.48,
        0.68,
        "本地直接输出，零接口消耗\n例：猫（约 42 毫秒）",
        size_pt=8.9,
        color_hex=C_TEXT,
        line_spacing=1.32,
    )

    _ppt_rect(slide, 10.12, 2.72, 2.76, 1.36, C_INDIGO_BG, C_INDIGO_BD, line_pt=1.2)
    _ppt_text(slide, 10.26, 2.82, 2.48, 0.28, "未知精准定名", size_pt=10.5, color_hex=C_INDIGO, bold=True)
    _ppt_text(
        slide,
        10.26,
        3.18,
        2.48,
        0.78,
        "视觉验真通过，输出具体型号\n例：宇树 Go2 四足机器人",
        size_pt=8.9,
        color_hex=C_TEXT,
        line_spacing=1.32,
    )

    _ppt_rect(slide, 10.12, 4.28, 2.76, 1.22, C_AMBER_BG, C_AMBER_BD, line_pt=1.2)
    _ppt_text(slide, 10.26, 4.38, 2.48, 0.28, "安全兜底输出", size_pt=10.5, color_hex=C_AMBER, bold=True)
    _ppt_text(
        slide,
        10.26,
        4.74,
        2.48,
        0.68,
        "参考图不符时拒绝编造，输出大类\n例：工程装载机",
        size_pt=8.9,
        color_hex=C_TEXT,
        line_spacing=1.32,
    )

    # Dashed Memory Feedback Loop
    _ppt_poly_arrow(
        slide,
        [(12.88, 3.40), (13.10, 3.40), (13.10, 5.84), (3.625, 5.84), (3.625, 5.50)],
        color_hex=C_BLUE,
        pt_w=1.3,
        dashed=True,
    )
    _ppt_rect(slide, 6.22, 5.66, 2.98, 0.36, C_BG, C_BLUE_BD, line_pt=1.0)
    _ppt_text(
        slide,
        6.22,
        5.66,
        2.98,
        0.36,
        "新类写入本地记忆 · 下次直接秒出",
        size_pt=8.5,
        color_hex=C_BLUE,
        bold=True,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # 6. Bottom 3 Minimalist Highlights
    bottom_cards = [
        (0.45, "精准拦截", "NegLabel 有效拦住 CLIP 过自信错分"),
        (4.69, "单次极速", "1 次 Bing 图文联搜替代多轮检索，速度翻倍"),
        (8.93, "拒绝幻觉", "CLIP 图-图验真打破自证，不匹配自动兜底"),
    ]
    for bx, btitle, bbody in bottom_cards:
        _ppt_rect(slide, bx, 6.26, 3.95, 0.90, C_INPUT_BG, C_BORDER, line_pt=1.0)
        _ppt_text(slide, bx + 0.14, 6.36, 3.66, 0.28, btitle, size_pt=10.2, color_hex=C_DARK, bold=True)
        _ppt_text(slide, bx + 0.14, 6.72, 3.66, 0.32, bbody, size_pt=9.0, color_hex=C_TEXT)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate simplified white-minimalist PPTX & PNG flowchart")
    parser.add_argument("--out-dir", required=True, help="Directory to save PPTX and PNG outputs")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    png_path = out_dir / "项目整体架构图.png"
    pptx_path = out_dir / "项目整体架构_白色简约风.pptx"

    render_png(png_path)
    render_pptx(pptx_path)
    print(f"Generated PNG:  {png_path}")
    print(f"Generated PPTX: {pptx_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
