"""Build the HUST-themed 30-slide visual-first defense PowerPoint deck for Deep Frame Generation (dfg).

Design principles:
- Official HUST slide backgrounds & visual identity (matching ~/repos/lingine).
- Ultra-sparse text, visual-first storytelling: every method & architecture is
  demonstrated step-by-step on REAL self-filmed Rubik's 120 FPS & Adobe240 frames
  with REAL intermediate Optical Flow, Occlusion Mask, ΔRGB, and VGG Gram visuals.
- Beamer-style instant Appear click-to-show reveals (presetID=1, ZERO fade,
  ZERO slide transitions) — click to build each architecture/algorithm part.
- 5 embedded H.264 MP4 demo videos (including Original 30 FPS vs 4x Slow-Motion).

Prerequisite (regenerates the 9 saved report figures + real visual tiles):
    uv run python scripts/generate_method_figures.py

Run:
    uv run --with python-pptx python scripts/build_defense_slides.py
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/slides/assets"
REPORT_IMG = ROOT / "docs/report/images"
TILES_DIR = ROOT / "results/capstone_report/method_tiles"
DEMO_DIR = ROOT / "results/capstone_demo"
OUT_PPTX = ROOT / "docs/slides/dfg_defense_slides.pptx"

FONT = "Liberation Sans"

# Official HUST color palette (matching lingine/docs/slides/beamercolorthemehust.sty)
HUST_RED = RGBColor(0xCE, 0x16, 0x28)
HUST_RED_SOFT = RGBColor(0xFA, 0xE7, 0xE9)
HUST_GOLD = RGBColor(0xC9, 0x85, 0x06)
HUST_GOLD_SOFT = RGBColor(0xFD, 0xF8, 0xE6)
INK = RGBColor(0x23, 0x1F, 0x20)
INK_MUTED = RGBColor(0x58, 0x55, 0x56)
GRAY_FADED = RGBColor(0xB0, 0xAE, 0xAF)
GRAY_LINE = RGBColor(0xD2, 0xD2, 0xD2)
GRAY_SOFT = RGBColor(0xF6, 0xF6, 0xF7)
BLUE = RGBColor(0x1D, 0x5D, 0x9B)
BLUE_SOFT = RGBColor(0xEF, 0xF6, 0xFF)
GREEN = RGBColor(0x1B, 0x7F, 0x3A)
GREEN_SOFT = RGBColor(0xEC, 0xFD, 0xF5)
PURPLE = RGBColor(0x6D, 0x28, 0xD9)
PURPLE_SOFT = RGBColor(0xF5, 0xF3, 0xFF)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

SECTIONS = [
    "1. Bài toán & Thách thức",
    "2. Cơ sở lý thuyết",
    "3. Các kiến trúc học sâu",
    "4. Huấn luyện, Hàm Loss & Pipeline thực tế",
    "5. Thực nghiệm & Ablation Study",
    "6. Kết luận & Hướng phát triển",
]


# ---------------------------------------------------------------------------
# OOXML Helper: Beamer-Style Instant Click-to-Show (Appear, ZERO Fade!)
# ---------------------------------------------------------------------------
def add_click_appear_steps(slide, shape_groups: list[list[object]]) -> None:
    """Reveal groups of shapes instantaneously on click (ECMA-376 Appear, presetID=1).

    Exact PowerPoint equivalent of Beamer \\pause / \\onslide<k-> in ~/repos/lingine:
    zero fade, zero slide transition — pure instant click-to-show.
    Never call on slides with embedded videos (preserves native media timing).
    """
    if not shape_groups:
        return
    sld = slide._element
    if sld.find(qn("p:timing")) is not None:
        return

    p = "http://schemas.openxmlformats.org/presentationml/2006/main"
    nid = [2]

    def next_id() -> str:
        val = str(nid[0])
        nid[0] += 1
        return val

    timing = etree.Element(f"{{{p}}}timing")
    tn_lst = etree.SubElement(timing, f"{{{p}}}tnLst")
    root_par = etree.SubElement(tn_lst, f"{{{p}}}par")
    root_ctn = etree.SubElement(
        root_par, f"{{{p}}}cTn", id="1", dur="indefinite", restart="never", nodeType="tmRoot"
    )
    root_child = etree.SubElement(root_ctn, f"{{{p}}}childTnLst")

    seq = etree.SubElement(root_child, f"{{{p}}}seq", concurrent="1", nextAc="seek")
    seq_ctn = etree.SubElement(
        seq, f"{{{p}}}cTn", id=next_id(), dur="indefinite", nodeType="mainSeq"
    )
    seq_child = etree.SubElement(seq_ctn, f"{{{p}}}childTnLst")

    for group in shape_groups:
        spids = [str(sh.shape_id) for sh in group if sh is not None]
        if not spids:
            continue
        step_par = etree.SubElement(seq_child, f"{{{p}}}par")
        step_ctn = etree.SubElement(step_par, f"{{{p}}}cTn", id=next_id(), fill="hold")
        st_lst = etree.SubElement(step_ctn, f"{{{p}}}stCondLst")
        etree.SubElement(st_lst, f"{{{p}}}cond", delay="indefinite")
        step_child = etree.SubElement(step_ctn, f"{{{p}}}childTnLst")

        inner_par = etree.SubElement(step_child, f"{{{p}}}par")
        inner_ctn = etree.SubElement(inner_par, f"{{{p}}}cTn", id=next_id(), fill="hold")
        ist_lst = etree.SubElement(inner_ctn, f"{{{p}}}stCondLst")
        etree.SubElement(ist_lst, f"{{{p}}}cond", delay="0")
        inner_child = etree.SubElement(inner_ctn, f"{{{p}}}childTnLst")

        for idx, spid in enumerate(spids):
            epar = etree.SubElement(inner_child, f"{{{p}}}par")
            ectn = etree.SubElement(
                epar,
                f"{{{p}}}cTn",
                id=next_id(),
                presetID="1",
                presetClass="entr",
                presetSubtype="0",
                fill="hold",
                nodeType="clickEffect" if idx == 0 else "withEffect",
            )
            est = etree.SubElement(ectn, f"{{{p}}}stCondLst")
            etree.SubElement(est, f"{{{p}}}cond", delay="0")
            echild = etree.SubElement(ectn, f"{{{p}}}childTnLst")

            set_el = etree.SubElement(echild, f"{{{p}}}set")
            cbhvr = etree.SubElement(set_el, f"{{{p}}}cBhvr")
            c_tn = etree.SubElement(cbhvr, f"{{{p}}}cTn", id=next_id(), dur="1", fill="hold")
            c_st = etree.SubElement(c_tn, f"{{{p}}}stCondLst")
            etree.SubElement(c_st, f"{{{p}}}cond", delay="0")
            tgt = etree.SubElement(cbhvr, f"{{{p}}}tgtEl")
            etree.SubElement(tgt, f"{{{p}}}spTgt", spid=spid)
            attr_lst = etree.SubElement(cbhvr, f"{{{p}}}attrNameLst")
            etree.SubElement(attr_lst, f"{{{p}}}attrName").text = "style.visibility"
            to_el = etree.SubElement(set_el, f"{{{p}}}to")
            etree.SubElement(to_el, f"{{{p}}}strVal", val="visible")

    prev_lst = etree.SubElement(seq, f"{{{p}}}prevCondLst")
    c_prev = etree.SubElement(prev_lst, f"{{{p}}}cond", evt="onPrev", delay="0")
    etree.SubElement(etree.SubElement(c_prev, f"{{{p}}}tgtEl"), f"{{{p}}}sldTgt")

    next_lst = etree.SubElement(seq, f"{{{p}}}nextCondLst")
    c_next = etree.SubElement(next_lst, f"{{{p}}}cond", evt="onNext", delay="0")
    etree.SubElement(etree.SubElement(c_next, f"{{{p}}}tgtEl"), f"{{{p}}}sldTgt")

    sld.append(timing)


# ---------------------------------------------------------------------------
# Crisp Trajectory Curve Helper (Slide 9: K=2 vs K=4)
# ---------------------------------------------------------------------------
def make_k2_vs_k4_curve(out_dir: Path) -> Path:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Liberation Sans"]
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    out = out_dir / "diag_k2_vs_k4_wide.png"
    fig, ax = plt.subplots(figsize=(11.6, 3.3), dpi=260)
    ax.set_xlim(0.2, 11.8)
    ax.set_ylim(-0.35, 3.05)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    xs = np.linspace(1.1, 10.9, 160)

    def y_of(v):
        return 0.45 + 2.05 * np.sin((v - 1.1) / 9.8 * np.pi)

    ax.plot(
        xs,
        y_of(xs),
        color="#1B7F3A",
        lw=3.8,
        label="Quỹ đạo thật (cong, có gia tốc) — K = 4 suy ra từ 4 mốc",
    )
    x0, x1 = 4.1, 7.9
    ax.plot(
        [x0, x1],
        [y_of(x0), y_of(x1)],
        color="#CE1628",
        lw=3.0,
        ls="--",
        label="K = 2 buộc giả định chuyển động thẳng đều",
    )

    xm = 6.0
    ym_true = float(y_of(xm))
    ym_lin = float(0.5 * (y_of(x0) + y_of(x1)))
    ax.plot([xm, xm], [ym_lin, ym_true], color="#C98506", lw=3.2)
    ax.scatter([xm], [ym_true], s=140, color="#1B7F3A", zorder=6)
    ax.scatter([xm], [ym_lin], s=140, marker="X", color="#CE1628", zorder=6)
    ax.text(
        xm,
        ym_lin - 0.52,
        "Sai lệch vị trí do gia tốc  →  Mở rộng lên K = 4 tăng +1.41 dB!",
        ha="center",
        va="center",
        fontsize=11.0,
        fontweight="bold",
        color="#CE1628",
        bbox=dict(boxstyle="round,pad=0.30", fc="#FAE7E9", ec="#CE1628", lw=1.4),
    )

    for xp, lbl, col, above in [
        (1.6, r"$I_{-1}$ (Quá khứ)", "#585556", False),
        (x0, r"$I_0$", "#1D5D9B", True),
        (x1, r"$I_1$", "#1D5D9B", True),
        (10.4, r"$I_2$ (Tương lai)", "#585556", False),
    ]:
        yp = float(y_of(xp))
        ax.scatter([xp], [yp], s=140, color=col, zorder=7)
        if above:
            ax.text(
                xp,
                yp + 0.22,
                lbl,
                ha="center",
                va="bottom",
                fontsize=12.5,
                fontweight="bold",
                color=col,
            )
        else:
            ax.text(
                xp,
                yp - 0.34,
                lbl,
                ha="center",
                va="top",
                fontsize=12.0,
                fontweight="bold",
                color=col,
            )

    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False, fontsize=10.8)
    plt.tight_layout(pad=0.08)
    fig.savefig(out, dpi=260, facecolor="#FFFFFF")
    plt.close(fig)
    return out


_MATH_CARD_ID = [0]


def _add_math_card(
    slide,
    tmp_dir: Path,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    eq_lines: list[str],
    note_lines: list[str],
    *,
    border_hex: str = "#1D5D9B",
    bg_hex: str = "#EFF6FF",
    title_fs: float = 12.2,
    eq_fs: float = 13.0,
    note_fs: float = 10.6,
):
    """Render a 300-DPI LaTeX-math theory card at exact slide aspect ratio (w x h inches)."""
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Liberation Sans"]
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["axes.unicode_minus"] = False

    _MATH_CARD_ID[0] += 1
    out = tmp_dir / f"math_card_{_MATH_CARD_ID[0]:03d}.png"
    fig, ax = plt.subplots(figsize=(w, h), dpi=280)
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    pad = 0.04
    box = patches.FancyBboxPatch(
        (pad, pad),
        w - 2 * pad,
        h - 2 * pad,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor=bg_hex,
        edgecolor=border_hex,
        linewidth=2.0,
    )
    ax.add_patch(box)

    # Top title
    title_y = h - 0.28
    ax.text(
        0.22,
        title_y,
        title,
        ha="left",
        va="center",
        fontsize=title_fs,
        fontweight="bold",
        color=border_hex,
    )

    # Subtle separator under title
    ax.plot([0.20, w - 0.20], [h - 0.48, h - 0.48], color=border_hex, lw=0.8, alpha=0.35)

    # Vertical regions for equations and notes
    has_notes = len(note_lines) > 0
    eq_top = h - 0.56
    eq_bot = (0.14 + 0.30 * len(note_lines) + 0.14) if has_notes else 0.16
    if eq_lines:
        eq_ys = np.linspace(
            eq_top - (eq_top - eq_bot) / (2 * len(eq_lines)),
            eq_bot + (eq_top - eq_bot) / (2 * len(eq_lines)),
            len(eq_lines),
        )
        for ey, eq in zip(eq_ys, eq_lines, strict=True):
            ax.text(
                w / 2.0,
                float(ey),
                eq,
                ha="center",
                va="center",
                fontsize=eq_fs,
                color="#231F20",
            )

    if has_notes:
        note_top = eq_bot - 0.04
        note_bot = 0.14
        nys = np.linspace(
            note_top - (note_top - note_bot) / (2 * len(note_lines)),
            note_bot + (note_top - note_bot) / (2 * len(note_lines)),
            len(note_lines),
        )
        for ny, nline in zip(nys, note_lines, strict=True):
            ax.text(
                0.24,
                float(ny),
                nline,
                ha="left",
                va="center",
                fontsize=note_fs,
                color="#231F20",
            )

    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(out, dpi=280, facecolor="#FFFFFF")
    plt.close(fig)
    return slide.shapes.add_picture(
        str(out), Inches(x), Inches(y), width=Inches(w), height=Inches(h)
    )


def make_pd_tradeoff_plot(out_dir: Path) -> Path:
    """Plot Blau & Michaeli (CVPR 2018) Perception-Distortion curve with real Adobe240 Stride-8 points."""
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Liberation Sans"]
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    out = out_dir / "diag_pd_tradeoff.png"
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=280)
    fig.patch.set_facecolor("#FFFFFF")

    # Empirical points (Adobe240 Stride 8):
    # IFNet Base: PSNR=30.04, LPIPS=0.1163
    # IFNet + Style FT: PSNR=29.52, LPIPS=0.1158
    # Google FILM: PSNR=29.19, LPIPS=0.1142
    r_base = 255.0 * (10.0 ** (-30.04 / 20.0))
    r_style = 255.0 * (10.0 ** (-29.52 / 20.0))
    r_film = 255.0 * (10.0 ** (-29.19 / 20.0))

    # Smooth convex theoretical unattainable boundary below the empirical points
    r_curve = np.linspace(7.6, 9.6, 160)
    p_curve = 0.1112 + 0.0046 * np.exp(-1.55 * (r_curve - 7.6))
    ax.fill_between(
        r_curve,
        0.1095,
        p_curve,
        color="#FAE7E9",
        alpha=0.65,
        label="Vùng bất khả thi (Định lý Blau–Michaeli)",
    )
    ax.plot(
        r_curve,
        p_curve,
        color="#CE1628",
        lw=2.4,
        ls="--",
        label=r"Biên tối ưu $P(D)$ (lồi, không tăng)",
    )

    # Plot empirical trajectory Base -> Style FT -> FILM
    ax.annotate(
        "",
        xy=(r_style - 0.03, 0.11585),
        xytext=(r_base + 0.04, 0.11625),
        arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.3", color="#CE1628", lw=2.2),
    )
    ax.text(
        (r_base + r_style) / 2,
        0.1164,
        "+3 ep Style FT",
        ha="center",
        va="bottom",
        fontsize=9.2,
        fontweight="bold",
        color="#CE1628",
    )

    ax.scatter([r_base], [0.1163], s=130, color="#1D5D9B", zorder=6)
    ax.text(
        r_base + 0.04,
        0.1173,
        "IFNet Base\n30.04 dB · LPIPS 0.1163",
        fontsize=9.2,
        fontweight="bold",
        color="#1D5D9B",
        ha="left",
    )

    ax.scatter([r_style], [0.1158], s=140, color="#CE1628", marker="D", zorder=6)
    ax.text(
        r_style + 0.08,
        0.1161,
        "IFNet + Style FT\n29.52 dB · LPIPS 0.1158",
        fontsize=9.2,
        fontweight="bold",
        color="#CE1628",
        ha="left",
        va="bottom",
    )

    ax.scatter([r_film], [0.1142], s=130, color="#6D28D9", marker="^", zorder=6)
    ax.text(
        r_film,
        0.1137,
        "Google FILM (34.4M)\n29.19 dB · LPIPS 0.1142",
        fontsize=9.0,
        fontweight="bold",
        color="#6D28D9",
        ha="center",
        va="top",
    )

    ax.set_xlim(7.7, 9.5)
    ax.set_ylim(0.1105, 0.1190)
    ax.set_xlabel(
        r"Méo điểm ảnh (Distortion $\mathrm{RMSE} \downarrow$, trái = PSNR cao hơn)",
        fontsize=9.8,
        fontweight="bold",
        color="#231F20",
    )
    ax.set_ylabel(
        r"Sai lệch thị giác (Perception $\mathrm{LPIPS} \downarrow$)",
        fontsize=9.8,
        fontweight="bold",
        color="#231F20",
    )
    ax.set_title(
        "Thực chứng Định lý Perception–Distortion (Adobe240 Stride 8)",
        fontsize=10.8,
        fontweight="bold",
        color="#231F20",
        pad=8,
    )
    ax.grid(True, ls=":", alpha=0.55)
    ax.legend(loc="lower left", fontsize=8.4, framealpha=0.92)
    plt.tight_layout(pad=0.25)
    fig.savefig(out, dpi=280, facecolor="#FFFFFF")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Slide Layout & Native Visual Primitives
# ---------------------------------------------------------------------------
def _apply_bg_image(slide, img_path: Path) -> None:
    slide.shapes.add_picture(
        str(img_path), Inches(0), Inches(0), width=Inches(13.333), height=Inches(7.5)
    )


def _set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text.strip()


def _add_textbox(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    size: float = 16.5,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = INK,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
    line_spacing: float = 1.20,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = line
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
    return tb


def _add_bullet_item(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    prefix: str,
    rest: str,
    *,
    size: float = 15.5,
    bullet_color: RGBColor = HUST_RED,
    prefix_color: RGBColor = INK,
    text_color: RGBColor = INK,
    marker: str = "◇  ",
    line_spacing: float = 1.20,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    p = tf.paragraphs[0]
    p.line_spacing = line_spacing

    r0 = p.add_run()
    r0.text = marker
    r0.font.name = FONT
    r0.font.size = Pt(size)
    r0.font.bold = True
    r0.font.color.rgb = bullet_color

    if prefix:
        r1 = p.add_run()
        r1.text = prefix
        r1.font.name = FONT
        r1.font.size = Pt(size)
        r1.font.bold = True
        r1.font.color.rgb = prefix_color
    if rest:
        r2 = p.add_run()
        r2.text = rest
        r2.font.name = FONT
        r2.font.size = Pt(size)
        r2.font.color.rgb = text_color
    return tb


def _add_callout(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    accent: RGBColor = HUST_RED,
    bg: RGBColor = HUST_RED_SOFT,
    size: float = 14.5,
    bold: bool = True,
    align=PP_ALIGN.CENTER,
):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shp.adjustments[0] = 0.08
    shp.shadow.inherit = False
    shp.fill.solid()
    shp.fill.fore_color.rgb = bg
    shp.line.color.rgb = accent
    shp.line.width = Pt(1.5)
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.14)
    tf.margin_right = Inches(0.14)
    for idx, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = 1.16
        r = p.add_run()
        r.text = line
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = accent
    return shp


def _add_panel_bg(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    border: RGBColor,
    bg: RGBColor,
    line_pt: float = 1.8,
):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shp.adjustments[0] = 0.05
    shp.shadow.inherit = False
    shp.fill.solid()
    shp.fill.fore_color.rgb = bg
    shp.line.color.rgb = border
    shp.line.width = Pt(line_pt)
    return shp


def _add_node_box(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    *,
    border: RGBColor = BLUE,
    bg: RGBColor = BLUE_SOFT,
    title_color: RGBColor | None = None,
    sub_color: RGBColor = INK,
    title_size: float = 13.0,
    sub_size: float = 11.0,
    line_pt: float = 1.8,
):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shp.adjustments[0] = 0.10
    shp.shadow.inherit = False
    shp.fill.solid()
    shp.fill.fore_color.rgb = bg
    shp.line.color.rgb = border
    shp.line.width = Pt(line_pt)
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.08)
    tf.margin_right = Inches(0.08)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)

    t_col = title_color if title_color is not None else border
    for idx, line in enumerate(title.split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.line_spacing = 1.12
        r = p.add_run()
        r.text = line
        r.font.name = FONT
        r.font.size = Pt(title_size)
        r.font.bold = True
        r.font.color.rgb = t_col

    if subtitle:
        for line in subtitle.split("\n"):
            p = tf.add_paragraph()
            p.alignment = PP_ALIGN.CENTER
            p.line_spacing = 1.12
            p.space_before = Pt(2)
            r = p.add_run()
            r.text = line
            r.font.name = FONT
            r.font.size = Pt(sub_size)
            r.font.color.rgb = sub_color
    return shp


def _add_arrow(
    slide,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: RGBColor = INK,
    width_pt: float = 2.0,
):
    conn = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    conn.shadow.inherit = False
    conn.line.color.rgb = color
    conn.line.width = Pt(width_pt)
    a = "http://schemas.openxmlformats.org/drawingml/2006/main"
    ln = conn._element.spPr.find(f"{{{a}}}ln")
    if ln is not None:
        etree.SubElement(ln, f"{{{a}}}tailEnd", type="triangle", w="med", len="med")
    return conn


def _add_picture_fit(
    slide,
    img_path: Path,
    x: float,
    y: float,
    max_w: float,
    max_h: float,
    opt_dir: Path,
    *,
    border_color: RGBColor | None = None,
    border_pt: float = 1.5,
):
    embed_path = img_path
    with Image.open(img_path) as im:
        iw, ih = im.size
        if max(iw, ih) > 2000:
            scale = 2000 / max(iw, ih)
            nw, nh = int(round(iw * scale)), int(round(ih * scale))
            opt_path = opt_dir / f"opt_{img_path.stem}.png"
            if not opt_path.exists():
                im.resize((nw, nh), Image.Resampling.LANCZOS).save(opt_path, optimize=True)
            embed_path = opt_path
            iw, ih = nw, nh
    ratio = iw / ih
    if ratio >= max_w / max_h:
        w = max_w
        h = max_w / ratio
    else:
        h = max_h
        w = max_h * ratio
    px = x + (max_w - w) / 2
    py = y + (max_h - h) / 2
    pic = slide.shapes.add_picture(
        str(embed_path), Inches(px), Inches(py), width=Inches(w), height=Inches(h)
    )
    if border_color is not None:
        pic.line.color.rgb = border_color
        pic.line.width = Pt(border_pt)
    return pic


def _add_movie_fit(
    slide,
    video_path: Path,
    poster_path: Path,
    x: float,
    y: float,
    max_w: float,
    max_h: float,
):
    with Image.open(poster_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    if ratio >= max_w / max_h:
        w = max_w
        h = max_w / ratio
    else:
        h = max_h
        w = max_h * ratio
    px = x + (max_w - w) / 2
    py = y + (max_h - h) / 2
    return slide.shapes.add_movie(
        str(video_path),
        Inches(px),
        Inches(py),
        Inches(w),
        Inches(h),
        poster_frame_image=str(poster_path),
        mime_type="video/mp4",
    )


def _set_cell_borders(cell, top=None, bottom=None) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    a = "http://schemas.openxmlformats.org/drawingml/2006/main"
    for side in ("lnL", "lnR", "lnT", "lnB"):
        el = tcPr.find(f"{{{a}}}{side}")
        if el is not None:
            tcPr.remove(el)
    for side in ("lnL", "lnR"):
        ln = etree.SubElement(tcPr, f"{{{a}}}{side}", w="0")
        etree.SubElement(ln, f"{{{a}}}noFill")
    for side, spec in (("lnT", top), ("lnB", bottom)):
        if spec is None:
            ln = etree.SubElement(tcPr, f"{{{a}}}{side}", w="0")
            etree.SubElement(ln, f"{{{a}}}noFill")
        else:
            width_emu, hex_col = spec
            ln = etree.SubElement(tcPr, f"{{{a}}}{side}", w=str(width_emu))
            sf = etree.SubElement(ln, f"{{{a}}}solidFill")
            etree.SubElement(sf, f"{{{a}}}srgbClr", val=hex_col)


def _add_booktabs_table(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    col_widths: list[float],
    headers: list[str],
    rows: list[list[str]],
    *,
    highlight_row: int | None = None,
    italic_row: int | None = None,
    font_size: float = 13.0,
):
    tbl_shape = slide.shapes.add_table(
        len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h)
    )
    tbl = tbl_shape.table
    for i, cw in enumerate(col_widths):
        tbl.columns[i].width = Inches(cw)

    def fmt(cell, txt, bold=False, italic=False, color=INK, fill=WHITE, align=PP_ALIGN.CENTER):
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.08)
        cell.margin_right = Inches(0.08)
        cell.margin_top = Inches(0.04)
        cell.margin_bottom = Inches(0.04)
        tf = cell.text_frame
        tf.word_wrap = True
        for idx, line in enumerate(txt.split("\n")):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.alignment = align
            r = p.add_run()
            r.text = line
            r.font.name = FONT
            r.font.size = Pt(font_size)
            r.font.bold = bold
            r.font.italic = italic
            r.font.color.rgb = color

    for c, htxt in enumerate(headers):
        cell = tbl.cell(0, c)
        fmt(
            cell,
            htxt,
            bold=True,
            color=INK,
            fill=WHITE,
            align=PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER,
        )
        _set_cell_borders(cell, top=(22000, "231F20"), bottom=(14000, "231F20"))

    for r_idx, row in enumerate(rows):
        is_hi = highlight_row is not None and r_idx == highlight_row
        is_it = italic_row is not None and r_idx == italic_row
        is_last = r_idx == len(rows) - 1
        bg = HUST_RED_SOFT if is_hi else WHITE
        top_b = (10000, "A6A5A5") if is_it else None
        bot_b = (22000, "231F20") if is_last else (5000, "EAEAEA")
        for c, val in enumerate(row):
            cell = tbl.cell(r_idx + 1, c)
            fmt(
                cell,
                val,
                bold=(is_hi or c == 0),
                italic=is_it,
                color=(HUST_RED if is_hi else INK),
                fill=bg,
                align=PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER,
            )
            _set_cell_borders(cell, top=top_b, bottom=bot_b)
    return tbl_shape


def new_hust_slide(
    prs: Presentation,
    title: str,
    slide_num: int,
    *,
    subtitle: str = "",
):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = ASSETS / ("text-slide-sub-169.png" if subtitle else "text-slide-169.png")
    _apply_bg_image(slide, bg)
    _add_textbox(
        slide,
        0.68,
        0.11,
        11.9,
        0.50,
        title,
        size=22.0,
        bold=False,
        color=WHITE,
        valign=MSO_ANCHOR.MIDDLE,
    )
    if subtitle:
        _add_textbox(
            slide,
            0.68,
            0.85,
            11.9,
            0.34,
            subtitle,
            size=13.8,
            bold=True,
            color=WHITE,
            valign=MSO_ANCHOR.MIDDLE,
        )
    auto_num = len(prs.slides) - 1
    _add_textbox(
        slide,
        11.85,
        7.03,
        1.05,
        0.34,
        str(auto_num),
        size=13.5,
        bold=True,
        color=HUST_RED,
        align=PP_ALIGN.RIGHT,
    )
    return slide


def add_section_toc_slide(prs: Presentation, active_idx: int | None, slide_num: int, notes: str):
    slide = new_hust_slide(prs, "Mục lục", slide_num)
    start_y = 1.48
    step_y = 0.82
    for idx, label in enumerate(SECTIONS):
        is_active = active_idx is None or idx == active_idx
        col = HUST_RED if is_active else GRAY_FADED
        if active_idx is not None and idx == active_idx:
            bar = slide.shapes.add_shape(
                MSO_SHAPE.RECTANGLE,
                Inches(0.88),
                Inches(start_y + idx * step_y + 0.08),
                Inches(0.10),
                Inches(0.42),
            )
            bar.shadow.inherit = False
            bar.fill.solid()
            bar.fill.fore_color.rgb = HUST_RED
            bar.line.fill.background()
        _add_textbox(
            slide,
            1.15,
            start_y + idx * step_y,
            10.8,
            0.60,
            label,
            size=22.5 if is_active else 20.5,
            bold=(active_idx is not None and idx == active_idx),
            color=col,
            valign=MSO_ANCHOR.MIDDLE,
        )
    _set_notes(slide, notes)
    return slide


def _tile(name: str) -> Path:
    p = TILES_DIR / f"{name}.png"
    if not p.is_file():
        raise FileNotFoundError(
            f"Missing visual tile {p}. Run `uv run python scripts/generate_method_figures.py` first."
        )
    return p


# ---------------------------------------------------------------------------
# Main 30-Slide Ultra-Visual Deck Builder
# ---------------------------------------------------------------------------
def build_deck() -> None:
    with tempfile.TemporaryDirectory(prefix="dfg_hust_visual_slides_") as tmp:
        tmp_dir = Path(tmp)
        k2k4_curve = make_k2_vs_k4_curve(tmp_dir)
        pd_plot = make_pd_tradeoff_plot(tmp_dir)

        # Extract crisp video poster frames
        posters: dict[str, Path] = {}
        poster_specs = [
            ("v1", DEMO_DIR / "demo1_truck_ifnet_and_flow.mp4", "2.0"),
            ("v2", DEMO_DIR / "demo2_cyclist_style_ablation.mp4", "2.5"),
            ("v3", DEMO_DIR / "demo5_rubiks120_ifnet_vs_gt.mp4", "6.0"),
            ("orig", DEMO_DIR / "inputs/demo1_truck_rigid_30fps.mp4", "0.5"),
            ("slow4x", DEMO_DIR / "per_model/demo1_ifnet.mp4", "2.0"),
        ]
        for key, vpath, ts in poster_specs:
            pout = tmp_dir / f"poster_{key}.png"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-ss",
                    ts,
                    "-i",
                    str(vpath),
                    "-vframes",
                    "1",
                    str(pout),
                ],
                check=True,
            )
            posters[key] = pout

        prs = Presentation()
        prs.slide_width = Inches(13.333)
        prs.slide_height = Inches(7.5)

        # ===================================================================
        # SLIDE 1 — Official HUST Cover
        # ===================================================================
        s1 = prs.slides.add_slide(prs.slide_layouts[6])
        _apply_bg_image(s1, ASSETS / "bg-169-3.png")
        s1.shapes.add_picture(
            str(ASSETS / "logo-169.png"), Inches(0.55), Inches(0.55), width=Inches(3.45)
        )
        _add_textbox(
            s1, 0.55, 2.25, 9.5, 0.72, "Deep Frame Generation", size=38, bold=True, color=HUST_RED
        )
        _add_textbox(
            s1,
            0.55,
            3.02,
            10.2,
            0.85,
            "Nghiên cứu và So sánh các Kiến trúc Học sâu\ncho Bài toán Nội suy Khung hình Video 4×",
            size=21,
            bold=True,
            color=HUST_RED,
            line_spacing=1.22,
        )
        _add_textbox(
            s1,
            0.55,
            4.22,
            9.0,
            1.75,
            "Trần Tuấn Anh – 202416124\nLê Thành Trung – 202400076\nNguyễn Tuấn Long – 202416269\nGVHD: Thân Quang Khoát  ·  IT3190 (175684)\nHà Nội, Tháng 12 năm 2026",
            size=16.5,
            bold=True,
            color=INK,
            line_spacing=1.32,
        )
        _set_notes(
            s1,
            """Chào Thầy Thân Quang Khoát và Hội đồng.
Hôm nay em xin đại diện nhóm trình bày đề tài Deep Frame Generation: nghiên cứu, tự huấn luyện từ đầu và so sánh công bằng 3 trường phái kiến trúc học sâu cho nội suy khung hình video 4× (30 → 120 FPS), đối chiếu với pretrained Google FILM và kiểm chứng trên video 120 FPS tự quay thực tế.""",
        )

        # ===================================================================
        # SLIDE 2 — Full Mục lục
        # ===================================================================
        add_section_toc_slide(
            prs,
            active_idx=None,
            slide_num=1,
            notes="Bài trình bày đi qua 6 phần trực quan trên cùng một chuỗi frame Rubik 120 FPS thực tế: từ bài toán, cơ sở lý thuyết, từng kiến trúc học sâu, hàm loss & pipeline thực tế, cho tới các kết quả thực nghiệm, 5 video đối chiếu và kết luận.",
        )

        # ===================================================================
        # SLIDE 3 — Section 1 Divider
        # ===================================================================
        add_section_toc_slide(
            prs, active_idx=0, slide_num=2, notes="Phần 1: Bài toán & Bốn thách thức kỹ thuật."
        )

        # ===================================================================
        # SLIDE 4 — Why Frame Averaging Fails (REAL Rubik's Progressive!)
        # ===================================================================
        s4 = new_hust_slide(
            prs,
            "Vì sao không thể chỉ lấy trung bình khung hình?",
            3,
            subtitle="Thử trực tiếp trên 2 khung hình liên tiếp (30 FPS) của video giải Rubik tự quay",
        )

        # Step 0 (Open): Input pair I_0 & I_1
        _add_panel_bg(s4, 0.58, 1.48, 5.75, 2.38, border=BLUE, bg=BLUE_SOFT, line_pt=1.6)
        _add_textbox(
            s4,
            0.58,
            1.54,
            5.75,
            0.34,
            "1. Hai khung hình gốc liên tiếp (30 FPS)",
            size=13.8,
            bold=True,
            color=BLUE,
            align=PP_ALIGN.CENTER,
        )
        _add_picture_fit(
            s4, _tile("rubik_i0"), 0.80, 1.94, 2.50, 1.50, tmp_dir, border_color=BLUE, border_pt=1.8
        )
        _add_textbox(
            s4,
            0.80,
            3.48,
            2.50,
            0.30,
            "I₀ (t = 0.00)",
            size=12.0,
            bold=True,
            color=BLUE,
            align=PP_ALIGN.CENTER,
        )
        _add_picture_fit(
            s4, _tile("rubik_i1"), 3.60, 1.94, 2.50, 1.50, tmp_dir, border_color=BLUE, border_pt=1.8
        )
        _add_textbox(
            s4,
            3.60,
            3.48,
            2.50,
            0.30,
            "I₁ (t = 1.00)",
            size=12.0,
            bold=True,
            color=BLUE,
            align=PP_ALIGN.CENTER,
        )

        # Click 1: Real Naive Average Ghosting!
        s4_a1 = _add_arrow(s4, 3.45, 3.88, 3.45, 4.18, color=HUST_RED, width_pt=2.2)
        s4_p2 = _add_panel_bg(
            s4, 0.58, 4.22, 5.75, 2.48, border=HUST_RED, bg=HUST_RED_SOFT, line_pt=2.0
        )
        s4_t2 = _add_textbox(
            s4,
            0.58,
            4.28,
            5.75,
            0.34,
            "2. Lấy trung bình (I₀ + I₁)/2  →  Bóng ma (Ghosting)",
            size=13.8,
            bold=True,
            color=HUST_RED,
            align=PP_ALIGN.CENTER,
        )
        s4_img2 = _add_picture_fit(
            s4,
            _tile("rubik_avg"),
            0.82,
            4.70,
            2.85,
            1.82,
            tmp_dir,
            border_color=HUST_RED,
            border_pt=2.0,
        )
        s4_txt2 = _add_textbox(
            s4,
            3.82,
            4.86,
            2.35,
            1.50,
            "• Không ước lượng chuyển động\n\n• Cạnh Rubik & ngón tay bị nhân đôi mờ nhòe",
            size=13.0,
            bold=True,
            color=INK,
            line_spacing=1.24,
        )

        # Click 2: Real Sharp IFNet VFI Output!
        s4_a2 = _add_arrow(s4, 6.36, 2.68, 6.82, 2.68, color=GREEN, width_pt=2.4)
        s4_p3 = _add_panel_bg(s4, 6.86, 1.48, 5.88, 5.22, border=GREEN, bg=GREEN_SOFT, line_pt=2.2)
        s4_t3 = _add_textbox(
            s4,
            6.86,
            1.58,
            5.88,
            0.38,
            "3. Video Frame Interpolation (IFNet K = 4)",
            size=15.0,
            bold=True,
            color=GREEN,
            align=PP_ALIGN.CENTER,
        )
        s4_img3 = _add_picture_fit(
            s4,
            _tile("rubik_p50"),
            7.30,
            2.08,
            5.00,
            3.15,
            tmp_dir,
            border_color=GREEN,
            border_pt=2.4,
        )
        s4_txt3 = _add_textbox(
            s4,
            7.05,
            5.38,
            5.50,
            1.15,
            "Khung sinh ở giữa Î₀.₅₀:\nHọc chuyển động thực → giữ sắc nét cạnh khối Rubik và ngón tay!",
            size=14.2,
            bold=True,
            color=GREEN,
            align=PP_ALIGN.CENTER,
            line_spacing=1.24,
        )

        add_click_appear_steps(
            s4,
            [
                [s4_a1, s4_p2, s4_t2, s4_img2, s4_txt2],
                [s4_a2, s4_p3, s4_t3, s4_img3, s4_txt3],
            ],
        )
        _set_notes(
            s4,
            """Lấy ví dụ trực tiếp từ 2 khung hình giải Rubik 30 FPS do chính nhóm tự quay.
[Click 1] Nếu chỉ lấy trung bình (I₀ + I₁)/2, ngón tay và cạnh Rubik lập tức bị nhân đôi mờ nhòe (ghosting).
[Click 2] Với mô hình học sâu VFI (IFNet), mạng ước lượng quỹ đạo chuyển động nên sinh ra khung hình giữa sắc nét như quay 120 FPS thật.""",
        )

        # ===================================================================
        # THEORY A — Probabilistic VFI Formulation & Why L2/L1 Blurs
        # ===================================================================
        st_a = new_hust_slide(
            prs,
            "Phát biểu Toán học & Bản chất Thống kê của VFI",
            0,
            subtitle="Vì sao VFI là bài toán ngược đặt không chỉnh (ill-posed) và tối ưu MSE/L1 dẫn tới ảnh mờ",
        )
        _add_math_card(
            st_a,
            tmp_dir,
            0.58,
            1.48,
            12.16,
            1.58,
            "1. Ánh xạ Nội suy 4× (Supervised Regression theo thời điểm t)",
            [
                r"$f_\theta : \left(\mathcal{A} = \{I_{-1}, I_0, I_1, I_2\},\; t \in \{0.25, 0.50, 0.75\}\right) \;\longmapsto\; \hat{I}_t \in [0, 1]^{3 \times H \times W}$"
            ],
            [
                r"• Với chuỗi đầu vào $N$ khung hình ($N - 1$ khoảng), đầu ra có đúng $N_{\mathrm{out}} = 4N - 3$ khung hình.",
                r"• Khi vật thể đi nhanh hoặc bị che khuất, phân phối hậu nghiệm $p(I_t \mid \mathcal{A})$ có nhiều đỉnh (multimodal).",
            ],
            border_hex="#1D5D9B",
            bg_hex="#EFF6FF",
            eq_fs=13.2,
        )
        ta_c2 = _add_math_card(
            st_a,
            tmp_dir,
            0.58,
            3.26,
            6.00,
            3.35,
            "2. Nghiệm Bayes của L2 / L1 (Risk Minimization)",
            [
                r"$\hat{I}_t^{\,L_2} = \arg\min_{\hat{I}}\; \mathbb{E}\!\left[\|I_t - \hat{I}\|_2^2 \mid \mathcal{A}\right] = \mathbb{E}[I_t \mid \mathcal{A}]$",
                r"$\hat{I}_t^{\,L_1} = \arg\min_{\hat{I}}\; \mathbb{E}\!\left[\|I_t - \hat{I}\|_1 \mid \mathcal{A}\right] = \mathrm{median}(I_t \mid \mathcal{A})$",
            ],
            [
                r"• Khi $p(I_t \mid \mathcal{A})$ đa đỉnh, kỳ vọng và trung vị nằm giữa các đỉnh.",
                "• Hệ quả: mạng 'trung bình hóa' các vị trí khả dĩ → ảnh bị mờ!",
                "• Dù ảnh mờ, PSNR vẫn cao vì PSNR = 10 log₁₀(1 / MSE).",
            ],
            border_hex="#CE1628",
            bg_hex="#FAE7E9",
            eq_fs=11.8,
            note_fs=9.8,
        )
        ta_c3 = _add_math_card(
            st_a,
            tmp_dir,
            6.74,
            3.26,
            6.00,
            3.35,
            "3. Hệ quả Thiết kế Kiến trúc & Hàm Loss",
            [
                r"$\min_\theta\; \mathbb{E}\!\left[\mathcal{L}_{\mathrm{pixel}} + \lambda_{\mathrm{perc}}\,\mathcal{L}_{\mathrm{LPIPS}} + \lambda_{\mathrm{style}}\,\mathcal{L}_{\mathrm{Gram}}\right]$"
            ],
            [
                "• Không ép mạng vẽ pixel từ hư không → dùng Optical Flow",
                "  kéo trực tiếp pixel sắc nét từ I₀, I₁ (giảm bất định hậu nghiệm).",
                "• Kết hợp LPIPS & Gram Style Loss để chọn 1 đỉnh sắc nét thực tế.",
            ],
            border_hex="#1B7F3A",
            bg_hex="#ECFDF5",
            eq_fs=12.4,
            note_fs=9.8,
        )
        add_click_appear_steps(st_a, [[ta_c2], [ta_c3]])
        _set_notes(
            st_a,
            """Về mặt toán học, VFI là bài toán ước lượng hậu nghiệm p(I_t | A) đặt không chỉnh (multimodal) khi chuyển động nhanh.
[Click 1] Theo lý thuyết cực tiểu hóa rủi ro Bayes, nghiệm tối ưu của L2 là kỳ vọng có điều kiện và của L1 là trung vị — cả hai đều trung bình hóa các đỉnh khả dĩ, giải thích tại sao PSNR cao nhưng ảnh vẫn mờ.
[Click 2] Do đó ta cần hai vũ khí: Optical Flow để kéo trực tiếp pixel sắc nét từ khung neo, và Perceptual/Gram Style Loss để khôi phục tần số cao.""",
        )

        # ===================================================================
        # SLIDE 5 — 4x Slow-Mo Contract (Real 5-Frame Strip) + 4 Challenges
        # ===================================================================
        s5 = new_hust_slide(prs, "Mục tiêu 4× Slow-Motion (N → 4N − 3) & Bốn thách thức", 4)

        # Top: Real 5-frame Rubik's interval strip!
        strip_specs = [
            ("rubik_i0", "I₀ (Gốc)", BLUE, 1.8),
            ("rubik_p25", "Î₀.₂₅ (Sinh)", GREEN, 2.2),
            ("rubik_p50", "Î₀.₅₀ (Sinh)", GREEN, 2.2),
            ("rubik_p75", "Î₀.₇₅ (Sinh)", GREEN, 2.2),
            ("rubik_i1", "I₁ (Gốc)", BLUE, 1.8),
        ]
        sw, sh, sgap = 2.18, 1.48, 0.27
        sx0 = 0.68
        for idx, (tname, lbl, col, bpt) in enumerate(strip_specs):
            sx = sx0 + idx * (sw + sgap)
            _add_picture_fit(
                s5, _tile(tname), sx, 1.18, sw, sh, tmp_dir, border_color=col, border_pt=bpt
            )
            _add_textbox(
                s5, sx, 2.70, sw, 0.34, lbl, size=12.5, bold=True, color=col, align=PP_ALIGN.CENTER
            )
            if idx < 4:
                _add_arrow(
                    s5,
                    sx + sw + 0.03,
                    1.92,
                    sx + sw + sgap - 0.03,
                    1.92,
                    color=INK_MUTED,
                    width_pt=1.6,
                )

        # 4 concise visual challenge cards (2 clicks!)
        s5_c1 = _add_node_box(
            s5,
            0.68,
            3.35,
            5.80,
            1.42,
            "1. Chuyển động lớn & phi tuyến",
            "Dịch chuyển 40–80 px/frame, tăng tốc và rẽ cong",
            border=BLUE,
            bg=BLUE_SOFT,
            title_size=15.0,
            sub_size=13.0,
        )
        s5_c2 = _add_node_box(
            s5,
            6.85,
            3.35,
            5.80,
            1.42,
            "2. Occlusion & Disocclusion",
            "Vùng nền bị che khuất / mới lộ ra dễ tạo bóng ma",
            border=HUST_GOLD,
            bg=HUST_GOLD_SOFT,
            title_color=INK,
            title_size=15.0,
            sub_size=13.0,
        )
        s5_c3 = _add_node_box(
            s5,
            0.68,
            5.05,
            5.80,
            1.42,
            "3. Nghịch lý PSNR cao nhưng ảnh mờ",
            "Hàm loss L1/Charbonnier ép mạng lấy trung bình vùng mờ",
            border=HUST_RED,
            bg=HUST_RED_SOFT,
            title_size=15.0,
            sub_size=13.0,
        )
        s5_c4 = _add_node_box(
            s5,
            6.85,
            5.05,
            5.80,
            1.42,
            "4. Giới hạn 12 GB VRAM & video thật",
            "Attention toàn ảnh OOM; video thật có cắt cảnh & rung nền tĩnh",
            border=PURPLE,
            bg=PURPLE_SOFT,
            title_size=15.0,
            sub_size=13.0,
        )
        add_click_appear_steps(s5, [[s5_c1, s5_c2], [s5_c3, s5_c4]])
        _set_notes(
            s5,
            """Trên mỗi khoảng [I₀, I₁], mọi mô hình đều sinh 3 khung trung gian tại t = 0.25, 0.50, 0.75 (N → 4N − 3 khung hình).
[Click 1–2] Bốn thách thức kỹ thuật xuyên suốt đề tài: chuyển động nhanh 40–80 px, vùng che khuất, nghịch lý PSNR cao nhưng ảnh mềm, và giới hạn phần cứng 12 GB VRAM trên video thực tế.""",
        )

        # ===================================================================
        # SLIDE 6 — Section 2 Divider
        # ===================================================================
        add_section_toc_slide(
            prs,
            active_idx=1,
            slide_num=5,
            notes="Phần 2: Cơ sở lý thuyết minh họa trực tiếp trên frame Rubik thật.",
        )

        # ===================================================================
        # SLIDE 7 — Optical Flow, Backward Warping & Occlusion Mask (4-Stage REAL Visual!)
        # ===================================================================
        s7 = new_hust_slide(
            prs,
            "Optical Flow, Backward Warping & Occlusion Mask",
            6,
            subtitle="Minh họa trực tiếp từ tensor trung gian thật của IFNet trên frame Rubik",
        )

        # Stage 1 (Open): Inputs I_0, I_1
        _add_panel_bg(s7, 0.55, 1.48, 2.55, 5.15, border=BLUE, bg=BLUE_SOFT, line_pt=1.6)
        _add_textbox(
            s7,
            0.55,
            1.56,
            2.55,
            0.36,
            "1. Đầu vào I₀, I₁",
            size=13.5,
            bold=True,
            color=BLUE,
            align=PP_ALIGN.CENTER,
        )
        _add_picture_fit(s7, _tile("rubik_i0"), 0.72, 2.02, 2.20, 1.55, tmp_dir, border_color=BLUE)
        _add_textbox(
            s7,
            0.72,
            3.60,
            2.20,
            0.28,
            "I₀ (t = 0)",
            size=11.5,
            bold=True,
            color=BLUE,
            align=PP_ALIGN.CENTER,
        )
        _add_picture_fit(s7, _tile("rubik_i1"), 0.72, 4.18, 2.20, 1.55, tmp_dir, border_color=BLUE)
        _add_textbox(
            s7,
            0.72,
            5.76,
            2.20,
            0.28,
            "I₁ (t = 1)",
            size=11.5,
            bold=True,
            color=BLUE,
            align=PP_ALIGN.CENTER,
        )

        # Click 1: Real Optical Flow (Quiver + HSV)
        s7_ar1 = _add_arrow(s7, 3.14, 4.05, 3.48, 4.05, color=GREEN, width_pt=2.2)
        s7_p2 = _add_panel_bg(s7, 3.52, 1.48, 2.80, 5.15, border=GREEN, bg=GREEN_SOFT, line_pt=1.8)
        s7_t2 = _add_textbox(
            s7,
            3.52,
            1.56,
            2.80,
            0.36,
            "2. Optical Flow",
            size=13.5,
            bold=True,
            color=GREEN,
            align=PP_ALIGN.CENTER,
        )
        s7_i2a = _add_picture_fit(
            s7, _tile("rubik_quiver"), 3.72, 2.02, 2.40, 1.55, tmp_dir, border_color=GREEN
        )
        s7_c2a = _add_textbox(
            s7,
            3.65,
            3.60,
            2.55,
            0.32,
            "Vector chuyển động F(t→0)",
            size=11.0,
            bold=True,
            color=INK,
            align=PP_ALIGN.CENTER,
        )
        s7_i2b = _add_picture_fit(
            s7, _tile("rubik_flow_s1"), 3.72, 4.18, 2.40, 1.55, tmp_dir, border_color=GREEN
        )
        s7_c2b = _add_textbox(
            s7,
            3.65,
            5.76,
            2.55,
            0.32,
            "Bản đồ HSV (hướng & độ lớn)",
            size=11.0,
            bold=True,
            color=INK,
            align=PP_ALIGN.CENTER,
        )

        # Click 2: Real Backward Warping W_0, W_1
        s7_ar2 = _add_arrow(s7, 6.36, 4.05, 6.70, 4.05, color=HUST_GOLD, width_pt=2.2)
        s7_p3 = _add_panel_bg(
            s7, 6.74, 1.48, 2.80, 5.15, border=HUST_GOLD, bg=HUST_GOLD_SOFT, line_pt=1.8
        )
        s7_t3 = _add_textbox(
            s7,
            6.74,
            1.56,
            2.80,
            0.36,
            "3. Backward Warping",
            size=13.5,
            bold=True,
            color=HUST_GOLD,
            align=PP_ALIGN.CENTER,
        )
        s7_i3a = _add_picture_fit(
            s7, _tile("rubik_w0"), 6.94, 2.02, 2.40, 1.55, tmp_dir, border_color=HUST_GOLD
        )
        s7_c3a = _add_textbox(
            s7,
            6.86,
            3.60,
            2.56,
            0.32,
            "W₀ = Warp(I₀, F(t→0))",
            size=11.0,
            bold=True,
            color=INK,
            align=PP_ALIGN.CENTER,
        )
        s7_i3b = _add_picture_fit(
            s7, _tile("rubik_w1"), 6.94, 4.18, 2.40, 1.55, tmp_dir, border_color=HUST_GOLD
        )
        s7_c3b = _add_textbox(
            s7,
            6.84,
            5.76,
            2.60,
            0.65,
            "W₁ = Warp(I₁, F(t→1))\nĐiền kín 100% — không lỗ trống",
            size=10.8,
            bold=True,
            color=HUST_GOLD,
            align=PP_ALIGN.CENTER,
        )

        # Click 3: Real Occlusion Mask M_t & Blended Output Î_t
        s7_ar3 = _add_arrow(s7, 9.58, 4.05, 9.92, 4.05, color=HUST_RED, width_pt=2.2)
        s7_p4 = _add_panel_bg(
            s7, 9.96, 1.48, 2.85, 5.15, border=HUST_RED, bg=HUST_RED_SOFT, line_pt=2.0
        )
        s7_t4 = _add_textbox(
            s7,
            9.96,
            1.56,
            2.85,
            0.36,
            "4. Occlusion & Tổng hợp",
            size=13.5,
            bold=True,
            color=HUST_RED,
            align=PP_ALIGN.CENTER,
        )
        s7_i4a = _add_picture_fit(
            s7, _tile("rubik_mask"), 10.18, 2.02, 2.42, 1.55, tmp_dir, border_color=HUST_RED
        )
        s7_c4a = _add_textbox(
            s7,
            10.06,
            3.60,
            2.66,
            0.34,
            "Mặt nạ Mₜ (đỏ: W₀ · xanh: W₁)",
            size=10.8,
            bold=True,
            color=INK,
            align=PP_ALIGN.CENTER,
        )
        s7_i4b = _add_picture_fit(
            s7,
            _tile("rubik_p50"),
            10.18,
            4.18,
            2.42,
            1.55,
            tmp_dir,
            border_color=HUST_RED,
            border_pt=2.2,
        )
        s7_c4b = _add_textbox(
            s7,
            10.04,
            5.76,
            2.70,
            0.65,
            "Îₜ = Mₜ⊙W₀ + (1−Mₜ)⊙W₁\nSắc nét, khả vi 100%",
            size=11.0,
            bold=True,
            color=HUST_RED,
            align=PP_ALIGN.CENTER,
        )

        add_click_appear_steps(
            s7,
            [
                [s7_ar1, s7_p2, s7_t2, s7_i2a, s7_c2a, s7_i2b, s7_c2b],
                [s7_ar2, s7_p3, s7_t3, s7_i3a, s7_c3a, s7_i3b, s7_c3b],
                [s7_ar3, s7_p4, s7_t4, s7_i4a, s7_c4a, s7_i4b, s7_c4b],
            ],
        )
        _set_notes(
            s7,
            """Nhìn thẳng vào các bước xử lý thực tế trên cặp frame Rubik:
[Click 1] Mạng dự đoán trường Optical Flow (mũi tên vàng và bản đồ màu HSV bám sát chuyển động bàn tay & khối Rubik).
[Click 2] Kéo ngược pixel (Backward Warping) thay vì đẩy xuôi để điền kín 100% ảnh đích không tạo lỗ trống và khả vi qua bilinear interpolation.
[Click 3] Bản đồ Occlusion Mask Mₜ màu đỏ/xanh tự học chọn đúng pixel từ W₀ hay W₁ dọc rìa bàn tay che khuất để ra khung Îₜ sắc nét.""",
        )

        # ===================================================================
        # THEORY B — Optical Flow PDE, Aperture Problem & Differentiable Warping
        # ===================================================================
        st_b = new_hust_slide(
            prs,
            "Cơ sở Toán học: Optical Flow & Backward Warping khả vi",
            0,
            subtitle="Phương trình ràng buộc độ sáng, Bài toán Khẩu độ (Aperture Problem) và đạo hàm ngược qua Grid Sampling",
        )
        _add_math_card(
            st_b,
            tmp_dir,
            0.58,
            1.48,
            12.16,
            2.15,
            "1. Giả thuyết Bất biến Độ sáng (Brightness Constancy) & Bài toán Khẩu độ",
            [
                r"$I(x + u,\, y + v,\, t + \Delta t) \approx I(x, y, t) \;\;\Longrightarrow\;\; \frac{\partial I}{\partial x}\,u + \frac{\partial I}{\partial y}\,v + \frac{\partial I}{\partial t} = 0$"
            ],
            [
                "• 1 phương trình nhưng có tới 2 ẩn (u, v) → thiếu nghiệm (Aperture Problem): chỉ thấy thành phần vuông góc cạnh.",
                "• Khai triển Taylor bậc 1 chỉ chính xác khi dịch chuyển (u, v) nhỏ → buộc phải dùng mạng đa tỷ lệ (Coarse-to-Fine)!",
            ],
            border_hex="#1D5D9B",
            bg_hex="#EFF6FF",
            eq_fs=13.5,
            note_fs=10.2,
        )
        tb_c2 = _add_math_card(
            st_b,
            tmp_dir,
            0.58,
            3.82,
            6.00,
            2.88,
            "2. Vì sao Backward Warping thay vì Forward?",
            [
                r"$W_0(\mathbf{x}) = \sum_{\mathbf{p} \in \mathcal{N}(\mathbf{q})} I_0(\mathbf{p})\,(1 - |q_x - p_x|)(1 - |q_y - p_y|)$",
                r"$\mathbf{q} = \mathbf{x} + F_{t \to 0}(\mathbf{x}), \quad \mathbf{p} \in \{\lfloor q_x \rfloor, \lceil q_x \rceil\} \times \{\lfloor q_y \rfloor, \lceil q_y \rceil\}$",
            ],
            [
                "• Forward Splatting: tạo lỗ trống (holes) + xung đột Z-buffer.",
                "• Backward Warping: duyệt mọi pixel đích x → điền kín 100%!",
            ],
            border_hex="#1B7F3A",
            bg_hex="#ECFDF5",
            eq_fs=11.0,
            note_fs=9.8,
        )
        tb_c3 = _add_math_card(
            st_b,
            tmp_dir,
            6.74,
            3.82,
            6.00,
            2.88,
            "3. Khả vi để Backprop & Khởi tạo Mặt nạ Mₜ",
            [
                r"$\frac{\partial W_0(\mathbf{x})}{\partial F_{t \to 0, x}(\mathbf{x})} = \sum_{\mathbf{p} \in \mathcal{N}(\mathbf{q})} I_0(\mathbf{p})\,\mathrm{sgn}(p_x - q_x)\,(1 - |q_y - p_y|)$",
                r"$M_{\mathrm{init}}(t) = \sigma\!\left(\mathrm{logit}(1 - t) + \Delta m\right) \;\Longrightarrow\; M_{\mathrm{init}}|_{\Delta m=0} = 1 - t$",
            ],
            [
                "• Đạo hàm theo tọa độ flow tồn tại hầu khắp nơi → học end-to-end.",
                "• Khởi tạo logit(1 − t) đảm bảo biên t=0 trả đúng I₀, t=1 trả đúng I₁.",
            ],
            border_hex="#CE1628",
            bg_hex="#FAE7E9",
            eq_fs=11.0,
            note_fs=9.8,
        )
        add_click_appear_steps(st_b, [[tb_c2], [tb_c3]])
        _set_notes(
            st_b,
            """Phương trình Optical Flow kinh điển từ khai triển Taylor bậc 1 có 1 phương trình 2 ẩn (Aperture Problem) và chỉ đúng cho dịch chuyển nhỏ — đây là lý do lý thuyết bắt buộc ta phải dùng tháp đa tỷ lệ.
[Click 1] Backward Warping duyệt từng tọa độ ảnh đích và lấy mẫu song tuyến tính 4 lân cận → điền kín 100%, tuyệt đối không có lỗ trống như Forward Splatting.
[Click 2] Vì phép lấy mẫu song tuyến tính khả vi từng phần theo tọa độ flow nên gradient lan truyền thẳng về nhánh flow; cộng thêm cách khởi tạo mặt nạ logit(1−t) bảo toàn biên t=0, t=1.""",
        )

        # ===================================================================
        # SLIDE 8 — Coarse-to-Fine Pyramid (REAL 4-Scale HSV Flows!)
        # ===================================================================
        s8 = new_hust_slide(
            prs,
            "Coarse-to-Fine Optical Flow Pyramid (1/8 → 1/1)",
            7,
            subtitle="Tháp trường chuyển động thực đo từ 4 khối IFBlock trên frame Rubik — phóng đôi ×2 và cộng residual ΔF",
        )

        c2f_specs = [
            ("rubik_flow_s8", "Tầng 1/8", "64 px → 8 px\nBắt hướng tổng thể", BLUE, BLUE_SOFT),
            ("rubik_flow_s4", "Tầng 1/4", "64 px → 16 px\nCộng residual ΔF", BLUE, BLUE_SOFT),
            ("rubik_flow_s2", "Tầng 1/2", "64 px → 32 px\nSắc cạnh ngón tay", GREEN, GREEN_SOFT),
            (
                "rubik_flow_s1",
                "Tầng 1/1 (Gốc)",
                "64 px · float32\nĐầy đủ chi tiết biên",
                HUST_RED,
                HUST_RED_SOFT,
            ),
        ]
        cw, ch, cgap = 2.75, 3.65, 0.36
        cx0 = 0.62
        s8_groups: list[list[object]] = []
        for idx, (tname, ttl, cap, col, bg) in enumerate(c2f_specs):
            cx = cx0 + idx * (cw + cgap)
            grp = []
            if idx > 0:
                grp.append(
                    _add_arrow(s8, cx - cgap + 0.04, 3.45, cx - 0.04, 3.45, color=col, width_pt=2.2)
                )
                grp.append(
                    _add_textbox(
                        s8,
                        cx - cgap,
                        3.05,
                        cgap,
                        0.32,
                        "×2",
                        size=12.0,
                        bold=True,
                        color=col,
                        align=PP_ALIGN.CENTER,
                    )
                )
            grp.append(_add_panel_bg(s8, cx, 1.65, cw, ch, border=col, bg=bg, line_pt=2.0))
            grp.append(
                _add_textbox(
                    s8,
                    cx,
                    1.76,
                    cw,
                    0.38,
                    ttl,
                    size=15.0,
                    bold=True,
                    color=col,
                    align=PP_ALIGN.CENTER,
                )
            )
            grp.append(
                _add_picture_fit(
                    s8, _tile(tname), cx + 0.16, 2.25, cw - 0.32, 1.85, tmp_dir, border_color=col
                )
            )
            grp.append(
                _add_textbox(
                    s8,
                    cx + 0.10,
                    4.28,
                    cw - 0.20,
                    0.85,
                    cap,
                    size=13.0,
                    bold=True,
                    color=INK,
                    align=PP_ALIGN.CENTER,
                )
            )
            if idx > 0:
                s8_groups.append(grp)

        s8_co = _add_callout(
            s8,
            0.62,
            5.65,
            12.08,
            0.95,
            "Bộ lọc 3×3 ở ảnh gốc không thể nhìn xa 64 px — nhưng ở tỷ lệ 1/8 chỉ còn 8 px!\nMỗi tầng chỉ phải sửa sai số nhỏ ΔF và cộng dồn ở độ chính xác float32.",
            accent=BLUE,
            bg=BLUE_SOFT,
            size=14.2,
        )
        add_click_appear_steps(s8, [s8_groups[0], s8_groups[1], s8_groups[2], [s8_co]])
        _set_notes(
            s8,
            """Nhìn trực tiếp 4 bản đồ Optical Flow lấy ra từ 4 tầng IFBlock:
Ở 1/8, trường chuyển động còn dạng khối thô nhưng đã bắt đúng hướng bàn tay đi lên/sang trái vì 64 pixel lúc này chỉ còn 8 pixel.
[Click 1–3] Qua từng tầng 1/4, 1/2 lên 1/1, ranh giới khối Rubik và các ngón tay hiện lên sắc nét dần nhờ cộng dồn phần dư ΔF ở float32.""",
        )

        # ===================================================================
        # SLIDE 9 — Context Window K = 2 vs K = 4 (Dedicated Airy Visual Slide!)
        # ===================================================================
        s9 = new_hust_slide(
            prs,
            "Context Window: Vì sao mở rộng từ K = 2 lên K = 4?",
            8,
            subtitle="Thêm khung quá khứ I₋₁ và tương lai I₂ giúp ước lượng gia tốc & quỹ đạo cong thay vì nối thẳng",
        )
        _add_picture_fit(s9, k2k4_curve, 0.65, 1.42, 12.0, 3.65, tmp_dir)

        s9_c1 = _add_node_box(
            s9,
            0.72,
            5.25,
            5.75,
            1.32,
            "K = 2  ([I₀, I₁])",
            "Chỉ biết 2 điểm → buộc nội suy thẳng đều, sai số lớn khi tăng tốc / rẽ cong",
            border=HUST_RED,
            bg=HUST_RED_SOFT,
            title_size=14.5,
            sub_size=12.8,
        )
        s9_c2 = _add_node_box(
            s9,
            6.85,
            5.25,
            5.75,
            1.32,
            "K = 4  ([I₋₁, I₀, I₁, I₂])",
            "Đủ 4 mốc suy ra gia tốc bậc hai + mượn pixel vùng che khuất (+1.41 dB!)",
            border=GREEN,
            bg=GREEN_SOFT,
            title_size=14.5,
            sub_size=12.8,
        )
        add_click_appear_steps(s9, [[s9_c1], [s9_c2]])
        _set_notes(
            s9,
            """Với 2 khung I₀, I₁, về mặt vật lý mô hình chỉ ước lượng được vận tốc đều nên bị lệch khỏi quỹ đạo cong khi vật thể tăng tốc hay đổi hướng.
[Click 1–2] Bổ sung I₋₁ và I₂ giúp mạng nhìn thấy đủ 4 mốc thời gian để suy ra gia tốc và lấy thêm thông tin các vùng bị che khuất.""",
        )

        # ===================================================================
        # THEORY C — Coarse-to-Fine Scale Recursion & 2nd-Order Kinematics K=4
        # ===================================================================
        st_c = new_hust_slide(
            prs,
            "Lý thuyết Đa tỷ lệ & Động học Bậc hai (K = 4)",
            0,
            subtitle="Công thức cộng dồn Coarse-to-Fine, sai số gia tốc của K = 2 và chứng minh ngoại suy K = 4 an toàn số học",
        )
        _add_math_card(
            st_c,
            tmp_dir,
            0.58,
            1.48,
            12.16,
            1.78,
            "1. Đệ quy ước lượng Coarse-to-Fine (cộng dồn phần dư ở float32)",
            [
                r"$F^{(s)} = 2 \cdot \mathrm{Up}_{\times 2}\!\left(F^{(2s)}\right) + \Delta F^{(s)}, \qquad s \in \left\{\frac{1}{8},\, \frac{1}{4},\, \frac{1}{2},\, 1\right\}$"
            ],
            [
                "• Phóng đôi ×2 cả kích thước không gian lẫn độ lớn vector flow → đưa dịch chuyển 64 px về 8 px nơi Taylor bậc 1 còn hợp lệ.",
                "• Cộng dồn ở float32 tránh mất độ chính xác dưới-pixel (subpixel quantization) khi huấn luyện bằng AMP bfloat16.",
            ],
            border_hex="#1D5D9B",
            bg_hex="#EFF6FF",
            eq_fs=13.2,
            note_fs=10.1,
        )
        tc_c2 = _add_math_card(
            st_c,
            tmp_dir,
            0.58,
            3.48,
            6.00,
            3.20,
            "2. Động học Bậc hai: Sai số của K = 2",
            [
                r"$\mathbf{x}(t) = \mathbf{x}_0 + \mathbf{v}_0 t + \frac{1}{2}\mathbf{a}\,t^2$",
                r"$\|\mathbf{x}(t) - \mathbf{x}_{\mathrm{lin}}(t)\| = \frac{1}{2}\|\mathbf{a}\|\,t(1 - t) \;\leq\; \frac{\|\mathbf{a}\|}{8}\;\;(t = 0.5)$",
            ],
            [
                "• K = 2 chỉ có 2 phương trình (x₀, x₁) → buộc đặt gia tốc a = 0.",
                "• Sai số lớn nhất tại t = 0.5 và tăng bình phương theo stride!",
                "• K = 4 (I₋₁, I₀, I₁, I₂) đủ điểm xác định cả v₀ lẫn gia tốc a.",
            ],
            border_hex="#1B7F3A",
            bg_hex="#ECFDF5",
            eq_fs=11.4,
            note_fs=9.8,
        )
        tc_c3 = _add_math_card(
            st_c,
            tmp_dir,
            6.74,
            3.48,
            6.00,
            3.20,
            "3. Ngoại suy Flow sang I₋₁, I₂ An toàn Số học",
            [
                r"$F_{t \to -1} = 2\,F_{t \to 0} - F_{t \to 1}, \qquad F_{t \to 2} = 2\,F_{t \to 1} - F_{t \to 0}$",
                r"$\mathrm{Tránh\;chia\;} t:\;\; F_{t \to -1} = \frac{1+t}{t}\,F_{t \to 0} \;\longrightarrow\; \infty\;\;(t \to 0)$",
            ],
            [
                "• Với vận tốc v đều: F(t→0) = −tv, F(t→1) = (1−t)v",
                "  ⇒ 2F(t→0) − F(t→1) = −(1+t)v = F(t→−1) (đúng ở mọi t!).",
                "• Không hề chia cho t → gradient luôn bị chặn trên [0, 1].",
            ],
            border_hex="#CE1628",
            bg_hex="#FAE7E9",
            eq_fs=11.6,
            note_fs=9.8,
        )
        add_click_appear_steps(st_c, [[tc_c2], [tc_c3]])
        _set_notes(
            st_c,
            """Slide này chứng minh hai kết quả toán học quan trọng:
(1) Đệ quy phóng đôi Coarse-to-Fine luôn nhân 2 cả không gian và biên độ flow ở float32.
[Click 1] (2) Khai triển Taylor bậc 2 cho thấy K=2 buộc a=0 và chịu sai số vị trí ||a||/8 tại t=0.5 — tăng bình phương khi stride tăng.
[Click 2] (3) Công thức ngoại suy 2F_{t→0} − F_{t→1} triệt tiêu hoàn toàn mẫu số t: với vận tốc đều nó khớp chính xác −(1+t)v ở mọi t ∈ [0, 1] mà không bao giờ gây bùng nổ gradient gần t=0 hay t=1.""",
        )

        # ===================================================================
        # SLIDE 10 — Section 3 Divider
        # ===================================================================
        add_section_toc_slide(
            prs,
            active_idx=2,
            slide_num=9,
            notes="Phần 3: So sánh 3 kiến trúc ngang tầm tham số và mốc đối chiếu Google FILM.",
        )

        # ===================================================================
        # SLIDE 11 — Capacity-Matched Fair Comparison Matrix
        # ===================================================================
        s11 = new_hust_slide(prs, "Cuộc đua công bằng (~10–11.35M) & Mốc Google FILM", 10)
        _add_textbox(
            s11,
            0.72,
            1.15,
            11.85,
            0.48,
            "Cùng padding bội 64, cùng 93 clip Adobe240 và ngân sách GPU 12 GB — đặt cạnh mốc pretrained lớn gấp 3×:",
            size=15.0,
            color=INK_MUTED,
        )
        _add_booktabs_table(
            s11,
            0.72,
            1.85,
            11.85,
            3.15,
            col_widths=[2.00, 4.55, 1.15, 1.35, 2.80],
            headers=["Mô hình", "Trường phái kiến trúc", "Context K", "Params", "Nguồn trọng số"],
            rows=[
                ["FLAVR", "Flow-free (2+1)D 3D U-Net", "4", "9.99M", "Tự huấn luyện (Adobe240)"],
                [
                    "EMA-VFI",
                    "Hybrid CNN + 8×8 Shifted-Window Transformer",
                    "4",
                    "10.96M",
                    "Tự huấn luyện (Adobe240)",
                ],
                [
                    "IFNet",
                    "4-Scale Coarse-to-Fine Flow + Refinement U-Net",
                    "4",
                    "11.35M",
                    "Tự huấn luyện (Adobe240)",
                ],
                [
                    "Google FILM",
                    "7-Level Pyramid + Đệ quy t = 0.5 (Pretrained)",
                    "2",
                    "34.44M",
                    "Pretrained (51K Vimeo-90K)",
                ],
            ],
            highlight_row=2,
            italic_row=3,
            font_size=13.8,
        )
        s11_co = _add_callout(
            s11,
            0.72,
            5.45,
            11.85,
            0.88,
            "Nhỏ hơn 3 lần (~11M vs 34.4M) — kiến trúc nào tối ưu cả chất lượng lẫn tốc độ?",
            accent=HUST_RED,
            bg=HUST_RED_SOFT,
            size=15.5,
        )
        add_click_appear_steps(s11, [[s11_co]])
        _set_notes(
            s11,
            "Ba kiến trúc tự huấn luyện từ đầu được cân chỉnh chặt trong dải 9.99–11.35M tham số, đại diện cho 3 trường phái: 3D CNN không flow (FLAVR), Hybrid Transformer (EMA-VFI), và Multiscale Optical Flow (IFNet), đặt cạnh mốc ngoài Google FILM 34.44M.",
        )

        # ===================================================================
        # SLIDE 12 — Architecture 1: FLAVR (Dedicated Progressive Visual!)
        # ===================================================================
        s12 = new_hust_slide(
            prs,
            "Kiến trúc 1 · FLAVR (9.99M): Flow-Free (2+1)D 3D U-Net",
            11,
            subtitle="Không dùng Optical Flow — xử lý thẳng khối tensor 5D và sinh đồng thời cả 3 khung hình trong 1 lượt",
        )

        # Open: 5D Stacked Rubik's Input Tensor
        _add_panel_bg(s12, 0.58, 1.50, 2.72, 4.95, border=BLUE, bg=BLUE_SOFT, line_pt=1.8)
        _add_textbox(
            s12,
            0.58,
            1.58,
            2.72,
            0.58,
            "Tensor 5D đầu vào\n(B, 3, K = 4, H, W)",
            size=12.8,
            bold=True,
            color=BLUE,
            align=PP_ALIGN.CENTER,
        )
        for k_i, tname in enumerate(("rubik_i0", "rubik_p25", "rubik_p75", "rubik_i1")):
            _add_picture_fit(
                s12,
                _tile(tname),
                0.76 + k_i * 0.20,
                2.32 + k_i * 0.65,
                1.72,
                1.14,
                tmp_dir,
                border_color=BLUE,
                border_pt=1.4,
            )
        _add_textbox(
            s12,
            0.58,
            5.96,
            2.72,
            0.36,
            "I₋₁ ,  I₀ ,  I₁ ,  I₂",
            size=12.5,
            bold=True,
            color=BLUE,
            align=PP_ALIGN.CENTER,
        )

        # Click 1: (2+1)D 3D U-Net Core
        s12_ar1 = _add_arrow(s12, 3.34, 3.98, 3.72, 3.98, color=BLUE, width_pt=2.2)
        s12_mid = _add_panel_bg(s12, 3.76, 1.50, 5.72, 4.95, border=INK, bg=GRAY_SOFT, line_pt=1.6)
        s12_fbox = _add_panel_bg(
            s12, 3.98, 1.72, 5.28, 1.65, border=HUST_GOLD, bg=HUST_GOLD_SOFT, line_pt=1.6
        )
        s12_ft = _add_textbox(
            s12,
            3.98,
            1.80,
            5.28,
            0.34,
            "Tách 3D Conv thành (2+1)D",
            size=13.0,
            bold=True,
            color=HUST_GOLD,
            align=PP_ALIGN.CENTER,
        )
        s12_sp = _add_node_box(
            s12,
            4.18,
            2.24,
            2.15,
            0.92,
            "Spatial (1×3×3)",
            "Học cạnh & hình dạng",
            border=BLUE,
            bg=WHITE,
            title_size=12.0,
            sub_size=10.5,
        )
        s12_arr = _add_arrow(s12, 6.38, 2.70, 6.84, 2.70, color=HUST_GOLD, width_pt=2.0)
        s12_tp = _add_node_box(
            s12,
            6.88,
            2.24,
            2.20,
            0.92,
            "Temporal (3×1×1)",
            "Học dịch chuyển theo t",
            border=HUST_RED,
            bg=WHITE,
            title_size=12.0,
            sub_size=10.5,
        )

        s12_e = _add_node_box(
            s12,
            4.02,
            3.72,
            1.20,
            1.15,
            "3D Enc",
            "H → H/8",
            border=BLUE,
            bg=BLUE_SOFT,
            title_size=11.8,
            sub_size=10.2,
        )
        s12_ae1 = _add_arrow(s12, 5.25, 4.30, 5.52, 4.30, color=INK, width_pt=1.8)
        s12_b = _add_node_box(
            s12,
            5.55,
            3.88,
            1.15,
            0.85,
            "H/16",
            "Bottleneck",
            border=PURPLE,
            bg=PURPLE_SOFT,
            title_size=11.5,
            sub_size=9.8,
        )
        s12_ae2 = _add_arrow(s12, 6.73, 4.30, 7.00, 4.30, color=INK, width_pt=1.8)
        s12_d = _add_node_box(
            s12,
            7.03,
            3.72,
            1.20,
            1.15,
            "3D Dec",
            "Skip + Up",
            border=GREEN,
            bg=GREEN_SOFT,
            title_size=11.8,
            sub_size=10.2,
        )
        s12_ae3 = _add_arrow(s12, 8.26, 4.30, 8.48, 4.30, color=INK, width_pt=1.8)
        s12_h = _add_node_box(
            s12,
            8.51,
            3.72,
            0.78,
            1.15,
            "Head",
            "3×3",
            border=HUST_RED,
            bg=HUST_RED_SOFT,
            title_size=11.5,
            sub_size=10.0,
        )

        s12_warn = _add_callout(
            s12,
            4.00,
            5.22,
            5.25,
            0.96,
            "Điểm yếu: Giữ khối 5D ở H, H/2 → 2,979 GMACs & 5.89 GB VRAM!\nVượt receptive field → dễ sinh bóng ma vì không warp pixel.",
            accent=HUST_RED,
            bg=HUST_RED_SOFT,
            size=11.2,
        )

        # Click 2: Simultaneous 3-Frame Output!
        s12_ar2 = _add_arrow(s12, 9.52, 3.98, 9.90, 3.98, color=GREEN, width_pt=2.2)
        s12_outp = _add_panel_bg(
            s12, 9.94, 1.50, 2.82, 4.95, border=GREEN, bg=GREEN_SOFT, line_pt=1.8
        )
        s12_outt = _add_textbox(
            s12,
            9.94,
            1.58,
            2.82,
            0.36,
            "1 lượt → 3 khung!",
            size=13.5,
            bold=True,
            color=GREEN,
            align=PP_ALIGN.CENTER,
        )
        s12_outs = [s12_ar2, s12_outp, s12_outt]
        for idx, (tname, lbl) in enumerate(
            (("rubik_p25", "t = 0.25"), ("rubik_p50", "t = 0.50"), ("rubik_p75", "t = 0.75"))
        ):
            oy = 2.08 + idx * 1.44
            s12_outs.append(
                _add_picture_fit(
                    s12, _tile(tname), 10.12, oy, 1.72, 1.15, tmp_dir, border_color=GREEN
                )
            )
            s12_outs.append(
                _add_textbox(
                    s12, 11.88, oy + 0.38, 0.85, 0.36, lbl, size=11.2, bold=True, color=GREEN
                )
            )

        add_click_appear_steps(
            s12,
            [
                [
                    s12_ar1,
                    s12_mid,
                    s12_fbox,
                    s12_ft,
                    s12_sp,
                    s12_arr,
                    s12_tp,
                    s12_e,
                    s12_ae1,
                    s12_b,
                    s12_ae2,
                    s12_d,
                    s12_ae3,
                    s12_h,
                ],
                s12_outs + [s12_warn],
            ],
        )
        _set_notes(
            s12,
            """Kiến trúc đầu tiên là FLAVR (9.99M): xếp thẳng 4 khung hình thành khối tensor 5D (B, 3, 4, H, W).
[Click 1] Mạng dùng tích chập tách biệt (2+1)D — không gian 1×3×3 rồi thời gian 3×1×1 — trong khung 3D U-Net hoàn toàn không dùng Optical Flow.
[Click 2] Ưu điểm là 1 lượt forward ra đồng thời cả 3 khung hình, nhưng giữ tensor 5D ở độ phân giải cao khiến VRAM vọt lên 5.89 GB và dễ tạo bóng ma khi chuyển động vượt receptive field.""",
        )

        # ===================================================================
        # SLIDE 13 — Architecture 2: EMA-VFI (Dedicated Progressive Visual!)
        # ===================================================================
        s13 = new_hust_slide(
            prs,
            "Kiến trúc 2 · EMA-VFI (10.96M): Hybrid Shifted-Window Transformer",
            12,
            subtitle="Giới hạn Cross-Frame Attention trong cửa sổ 8×8 dịch 4 px ở H/8, H/4 để không tràn 12 GB VRAM",
        )

        # Open: CNN Stem on real Rubik's frame
        _add_panel_bg(s13, 0.56, 1.52, 2.35, 4.92, border=BLUE, bg=BLUE_SOFT, line_pt=1.8)
        _add_textbox(
            s13,
            0.56,
            1.62,
            2.35,
            0.36,
            "1. CNN Stem",
            size=14.0,
            bold=True,
            color=BLUE,
            align=PP_ALIGN.CENTER,
        )
        _add_picture_fit(s13, _tile("rubik_i0"), 0.74, 2.15, 2.00, 1.45, tmp_dir, border_color=BLUE)
        _add_textbox(
            s13,
            0.68,
            3.85,
            2.10,
            2.15,
            "Trích feature đa mức\nH/4 và H/8\n\nTránh O((HW)²)\ntràn 12 GB VRAM",
            size=12.5,
            bold=True,
            color=INK,
            align=PP_ALIGN.CENTER,
            line_spacing=1.25,
        )

        # Click 1: Regular 8x8 -> Shifted +4 px Cross-Frame Attention on REAL Rubik's frame!
        s13_ar1 = _add_arrow(s13, 2.95, 3.98, 3.30, 3.98, color=HUST_RED, width_pt=2.2)
        s13_p2 = _add_panel_bg(
            s13, 3.34, 1.52, 6.42, 4.92, border=HUST_RED, bg=HUST_RED_SOFT, line_pt=2.0
        )
        s13_t2 = _add_textbox(
            s13,
            3.34,
            1.62,
            6.42,
            0.38,
            "2. Shifted-Window Cross-Frame Attention (8×8, 6 khối)",
            size=14.2,
            bold=True,
            color=HUST_RED,
            align=PP_ALIGN.CENTER,
        )
        s13_w1 = _add_picture_fit(
            s13,
            _tile("rubik_win_reg"),
            3.56,
            2.48,
            2.68,
            1.95,
            tmp_dir,
            border_color=BLUE,
            border_pt=1.8,
        )
        s13_wt1 = _add_textbox(
            s13,
            3.56,
            2.12,
            2.68,
            0.32,
            "Khối chẵn: Lưới 8×8",
            size=12.5,
            bold=True,
            color=BLUE,
            align=PP_ALIGN.CENTER,
        )
        s13_wc1 = _add_textbox(
            s13,
            3.56,
            4.48,
            2.68,
            0.34,
            "Chỉ so khớp 64×K ứng viên",
            size=11.2,
            color=INK,
            align=PP_ALIGN.CENTER,
        )

        s13_wa = _add_arrow(s13, 6.30, 3.45, 6.80, 3.45, color=HUST_RED, width_pt=2.2)
        s13_wal = _add_textbox(
            s13,
            6.26,
            3.04,
            0.58,
            0.34,
            "+4 px",
            size=11.5,
            bold=True,
            color=HUST_RED,
            align=PP_ALIGN.CENTER,
        )

        s13_w2 = _add_picture_fit(
            s13,
            _tile("rubik_win_shift"),
            6.86,
            2.48,
            2.68,
            1.95,
            tmp_dir,
            border_color=HUST_RED,
            border_pt=1.8,
        )
        s13_wt2 = _add_textbox(
            s13,
            6.86,
            2.12,
            2.68,
            0.32,
            "Khối lẻ: Dịch lưới +4 px",
            size=12.5,
            bold=True,
            color=HUST_RED,
            align=PP_ALIGN.CENTER,
        )
        s13_wc2 = _add_textbox(
            s13,
            6.86,
            4.48,
            2.68,
            0.34,
            "Truyền thông tin vượt vách ô!",
            size=11.2,
            bold=True,
            color=HUST_RED,
            align=PP_ALIGN.CENTER,
        )

        s13_note = _add_callout(
            s13,
            3.62,
            5.10,
            5.86,
            1.02,
            "Inter-Frame Attention khớp vùng ngón tay giữa I₀ & I₁\nkèm điều biến thời gian AdaLN theo t",
            accent=INK,
            bg=WHITE,
            size=12.2,
        )

        # Click 2: Flow-Guided Synthesis & Hardware Tradeoff
        s13_ar2 = _add_arrow(s13, 9.80, 3.98, 10.14, 3.98, color=GREEN, width_pt=2.2)
        s13_p3 = _add_panel_bg(
            s13, 10.18, 1.52, 2.62, 4.92, border=GREEN, bg=GREEN_SOFT, line_pt=1.8
        )
        s13_t3 = _add_textbox(
            s13,
            10.18,
            1.62,
            2.62,
            0.36,
            "3. Flow & Đầu ra",
            size=14.0,
            bold=True,
            color=GREEN,
            align=PP_ALIGN.CENTER,
        )
        s13_out = _add_picture_fit(
            s13,
            _tile("rubik_p50"),
            10.38,
            2.18,
            2.22,
            1.55,
            tmp_dir,
            border_color=GREEN,
            border_pt=2.0,
        )
        s13_stat = _add_textbox(
            s13,
            10.28,
            3.98,
            2.42,
            2.15,
            "• Giữ cạnh tốt hơn FLAVR\n\n• 1,812 GMACs\n• 640 ms / khoảng\n  (6.2 FPS ở 720p)",
            size=12.2,
            bold=True,
            color=INK,
            line_spacing=1.24,
        )

        add_click_appear_steps(
            s13,
            [
                [
                    s13_ar1,
                    s13_p2,
                    s13_t2,
                    s13_w1,
                    s13_wt1,
                    s13_wc1,
                    s13_wa,
                    s13_wal,
                    s13_w2,
                    s13_wt2,
                    s13_wc2,
                    s13_note,
                ],
                [s13_ar2, s13_p3, s13_t3, s13_out, s13_stat],
            ],
        )
        _set_notes(
            s13,
            """Kiến trúc thứ hai là EMA-VFI (10.96M) theo hướng lai CNN và Transformer.
[Click 1] Thay vì Attention toàn ảnh làm tràn 12 GB VRAM, mạng chia lưới 8×8 rồi dịch 4 pixel ở các khối xen kẽ để ngón tay di chuyển qua vách ô vẫn trao đổi thông tin được giữa I₀ và I₁.
[Click 2] EMA-VFI giữ cạnh tốt hơn FLAVR nhưng chi phí chia/ghép 6 khối Transformer đẩy độ trễ 720p lên 640 ms (6.2 FPS).""",
        )

        # ===================================================================
        # SLIDE 14 — Architecture 3: IFNet (THE STAR 4-Step Real Visual Build!)
        # ===================================================================
        s14 = new_hust_slide(
            prs,
            "Kiến trúc 3 · IFNet (11.35M): Multiscale Optical Flow + Refinement U-Net",
            13,
            subtitle="Kiến trúc dẫn đầu Pareto: 30.04 dB (Stride 8) · 13.0 FPS ở 720p · 2.69 GB VRAM",
        )

        # Open: Input Anchors K=4 with real Rubik's frame
        _add_panel_bg(s14, 0.52, 2.05, 1.98, 3.25, border=INK, bg=GRAY_SOFT, line_pt=1.8)
        _add_textbox(
            s14,
            0.52,
            2.15,
            1.98,
            0.36,
            "Anchors K = 4",
            size=13.2,
            bold=True,
            color=INK,
            align=PP_ALIGN.CENTER,
        )
        _add_picture_fit(s14, _tile("rubik_i0"), 0.66, 2.62, 1.70, 1.25, tmp_dir, border_color=BLUE)
        _add_textbox(
            s14,
            0.56,
            4.02,
            1.90,
            1.05,
            "[I₋₁, I₀, I₁, I₂]\n+ thời điểm t",
            size=12.0,
            bold=True,
            color=INK_MUTED,
            align=PP_ALIGN.CENTER,
        )

        # Click 1: Top Branch — 4-Scale Pure-RGB Flow Pyramid with REAL HSV maps!
        s14_a_top = _add_arrow(s14, 2.54, 3.25, 2.94, 2.55, color=GREEN, width_pt=2.2)
        s14_p_fl = _add_panel_bg(
            s14, 2.98, 1.48, 6.58, 2.28, border=GREEN, bg=GREEN_SOFT, line_pt=1.8
        )
        s14_t_fl = _add_textbox(
            s14,
            2.98,
            1.54,
            6.58,
            0.34,
            "Nhánh 1: Tháp Optical Flow 4 tỷ lệ (chỉ nhận RGB · cộng dồn ở float32)",
            size=12.6,
            bold=True,
            color=GREEN,
            align=PP_ALIGN.CENTER,
        )
        s14_step1 = [s14_a_top, s14_p_fl, s14_t_fl]
        for idx, (tname, flbl) in enumerate(
            (
                ("rubik_flow_s8", "1/8"),
                ("rubik_flow_s4", "1/4"),
                ("rubik_flow_s2", "1/2"),
                ("rubik_flow_s1", "1/1"),
            )
        ):
            fx = 3.16 + idx * 1.58
            s14_step1.append(
                _add_picture_fit(
                    s14, _tile(tname), fx, 2.02, 1.32, 0.98, tmp_dir, border_color=GREEN
                )
            )
            s14_step1.append(
                _add_textbox(
                    s14,
                    fx,
                    3.04,
                    1.32,
                    0.28,
                    f"Flow {flbl}",
                    size=11.0,
                    bold=True,
                    color=GREEN,
                    align=PP_ALIGN.CENTER,
                )
            )
            if idx < 3:
                s14_step1.append(
                    _add_arrow(s14, fx + 1.34, 2.51, fx + 1.56, 2.51, color=GREEN, width_pt=1.8)
                )
        s14_step1.append(
            _add_textbox(
                s14,
                2.98,
                3.38,
                6.58,
                0.32,
                "Tách biệt khỏi Context Encoder → trường flow sạch nhiễu",
                size=11.2,
                bold=True,
                color=INK,
                align=PP_ALIGN.CENTER,
            )
        )

        # Click 2: Bottom Branch — Separate Context Encoder + Backward Warping K=4
        s14_a_bot = _add_arrow(s14, 2.54, 4.10, 2.94, 4.88, color=BLUE, width_pt=2.2)
        s14_ctx = _add_node_box(
            s14,
            2.98,
            4.12,
            2.92,
            1.88,
            "Nhánh 2: Context Encoder",
            "Trích feature 4 mức [H .. H/8]\ncho đủ K = 4 khung neo\n(1 lần dùng chung cả 3 mốc t)",
            border=BLUE,
            bg=BLUE_SOFT,
            title_size=12.6,
            sub_size=11.0,
        )
        s14_acw = _add_arrow(s14, 5.94, 5.06, 6.32, 5.06, color=BLUE, width_pt=2.0)
        s14_afw = _add_arrow(s14, 8.56, 3.78, 8.56, 4.10, color=GREEN, width_pt=2.0)
        s14_wp = _add_panel_bg(
            s14, 6.36, 4.12, 3.20, 1.88, border=HUST_GOLD, bg=HUST_GOLD_SOFT, line_pt=1.8
        )
        s14_wpt = _add_textbox(
            s14,
            6.36,
            4.18,
            3.20,
            0.32,
            "Backward Warping (K = 4)",
            size=12.6,
            bold=True,
            color=HUST_GOLD,
            align=PP_ALIGN.CENTER,
        )
        s14_wpi = _add_picture_fit(
            s14, _tile("rubik_w0"), 6.52, 4.62, 1.32, 1.05, tmp_dir, border_color=HUST_GOLD
        )
        s14_wpe = _add_textbox(
            s14,
            7.90,
            4.56,
            1.60,
            1.32,
            "Ngoại suy an toàn:\nF(t→−1) =\n2F(t→0) − F(t→1)\n(không chia t!)",
            size=10.5,
            bold=True,
            color=INK,
            align=PP_ALIGN.CENTER,
        )

        # Click 3: Refinement U-Net + REAL |ΔRGB| + Sharp Î_t + Output Formula
        s14_ar_r1 = _add_arrow(s14, 9.60, 2.65, 10.00, 2.95, color=HUST_RED, width_pt=2.2)
        s14_ar_r2 = _add_arrow(s14, 9.60, 5.06, 10.00, 4.82, color=HUST_RED, width_pt=2.2)
        s14_refp = _add_panel_bg(
            s14, 10.04, 1.48, 2.80, 4.52, border=HUST_RED, bg=HUST_RED_SOFT, line_pt=2.2
        )
        s14_reft = _add_textbox(
            s14,
            10.04,
            1.56,
            2.80,
            0.36,
            "Refinement U-Net (4 mức)",
            size=12.8,
            bold=True,
            color=HUST_RED,
            align=PP_ALIGN.CENTER,
        )
        s14_drgb = _add_picture_fit(
            s14, _tile("rubik_delta_rgb"), 10.28, 2.02, 2.32, 1.48, tmp_dir, border_color=HUST_RED
        )
        s14_dc = _add_textbox(
            s14,
            10.12,
            3.53,
            2.64,
            0.30,
            "Phần dư học được |ΔRGB|",
            size=10.8,
            bold=True,
            color=INK,
            align=PP_ALIGN.CENTER,
        )
        s14_out = _add_picture_fit(
            s14,
            _tile("rubik_p50"),
            10.28,
            3.96,
            2.32,
            1.52,
            tmp_dir,
            border_color=HUST_RED,
            border_pt=2.2,
        )
        s14_oc = _add_textbox(
            s14,
            10.12,
            5.52,
            2.64,
            0.32,
            "Khung đầu ra Îₜ sắc nét",
            size=11.5,
            bold=True,
            color=HUST_RED,
            align=PP_ALIGN.CENTER,
        )
        s14_eq = _add_textbox(
            s14,
            0.52,
            6.24,
            12.30,
            0.44,
            "Đầu ra:  Îₜ = M ⊙ W₀ + (1 − M) ⊙ W₁ + σ(gate) ⊙ ΔRGB",
            size=15.0,
            bold=True,
            color=HUST_RED,
            align=PP_ALIGN.CENTER,
        )

        add_click_appear_steps(
            s14,
            [
                s14_step1,
                [s14_a_bot, s14_ctx, s14_acw, s14_afw, s14_wp, s14_wpt, s14_wpi, s14_wpe],
                [
                    s14_ar_r1,
                    s14_ar_r2,
                    s14_refp,
                    s14_reft,
                    s14_drgb,
                    s14_dc,
                    s14_out,
                    s14_oc,
                    s14_eq,
                ],
            ],
        )
        _set_notes(
            s14,
            """IFNet (11.35M) là kiến trúc dẫn đầu toàn diện biên Pareto:
[Click 1] Nhánh trên ước lượng 4 mức Optical Flow thuần RGB ở float32, tách riêng khỏi Context Encoder nên trường flow sạch nhiễu.
[Click 2] Nhánh dưới trích đặc trưng 4 mức 1 lần dùng chung cho cả 3 mốc t và ngoại suy K=4 an toàn không chia cho t.
[Click 3] Refinement U-Net học phần dư |ΔRGB| (ảnh nhiệt tím sáng dọc rìa tay và khối Rubik) để tổng hợp khung Îₜ sắc nét.""",
        )

        # ===================================================================
        # SLIDE 15 — External Reference: Google FILM (34.44M, Recursive t=0.5!)
        # ===================================================================
        s15 = new_hust_slide(
            prs,
            "Mốc đối chiếu ngoài · Google FILM (34.44M, Pretrained)",
            14,
            subtitle="Học sẵn trên 51,312 cảnh Vimeo-90K + VGG Style Loss — nội suy 4× bằng đệ quy chia đôi t = 0.5",
        )

        # Open: Left panel — 7-Level Scale-Agnostic Pyramid
        _add_panel_bg(s15, 0.56, 1.50, 5.75, 5.05, border=PURPLE, bg=PURPLE_SOFT, line_pt=1.8)
        _add_textbox(
            s15,
            0.56,
            1.58,
            5.75,
            0.36,
            "1. Kiến trúc 7-Level Scale-Agnostic (K = 2)",
            size=13.8,
            bold=True,
            color=PURPLE,
            align=PP_ALIGN.CENTER,
        )
        _add_picture_fit(s15, _tile("rubik_i0"), 0.78, 2.25, 1.55, 1.12, tmp_dir, border_color=BLUE)
        _add_textbox(
            s15,
            0.78,
            3.40,
            1.55,
            0.28,
            "I₀",
            size=11.5,
            bold=True,
            color=BLUE,
            align=PP_ALIGN.CENTER,
        )
        _add_picture_fit(s15, _tile("rubik_i1"), 0.78, 4.12, 1.55, 1.12, tmp_dir, border_color=BLUE)
        _add_textbox(
            s15,
            0.78,
            5.27,
            1.55,
            0.28,
            "I₁",
            size=11.5,
            bold=True,
            color=BLUE,
            align=PP_ALIGN.CENTER,
        )

        _add_arrow(s15, 2.36, 2.82, 2.68, 3.20, color=BLUE, width_pt=1.8)
        _add_arrow(s15, 2.36, 4.68, 2.68, 4.30, color=BLUE, width_pt=1.8)
        _add_node_box(
            s15,
            2.72,
            2.28,
            1.52,
            2.95,
            "7-Level\nPyramid",
            "Dùng chung\ntrọng số ở\nmọi tỷ lệ\n+ Bi-Flow",
            border=PURPLE,
            bg=WHITE,
            title_size=12.5,
            sub_size=10.8,
        )
        _add_arrow(s15, 4.28, 3.76, 4.58, 3.76, color=PURPLE, width_pt=2.0)
        _add_node_box(
            s15,
            4.62,
            2.65,
            1.48,
            2.20,
            "Fusion\nDecoder",
            "Chỉ sinh\nđúng mốc\nt = 0.5",
            border=GREEN,
            bg=GREEN_SOFT,
            title_size=12.5,
            sub_size=11.2,
        )
        _add_textbox(
            s15,
            0.68,
            5.95,
            5.50,
            0.45,
            "Thế mạnh: 51K cảnh Vimeo-90K + Style Loss → LPIPS xuất sắc",
            size=11.8,
            bold=True,
            color=PURPLE,
            align=PP_ALIGN.CENTER,
        )

        # Click 1: Right panel — Recursive t=0.5 Bisection Tree (3 model calls!)
        s15_p2 = _add_panel_bg(
            s15, 6.65, 1.50, 6.12, 5.05, border=HUST_GOLD, bg=HUST_GOLD_SOFT, line_pt=1.8
        )
        s15_t2 = _add_textbox(
            s15,
            6.65,
            1.58,
            6.12,
            0.36,
            "2. Đệ quy chia đôi t = 0.5 (3 lượt gọi → 728 ms!)",
            size=13.8,
            bold=True,
            color=HUST_GOLD,
            align=PP_ALIGN.CENTER,
        )
        s15_r0 = _add_picture_fit(
            s15, _tile("rubik_i0"), 6.92, 2.08, 1.50, 1.02, tmp_dir, border_color=BLUE
        )
        s15_r1 = _add_picture_fit(
            s15, _tile("rubik_i1"), 11.02, 2.08, 1.50, 1.02, tmp_dir, border_color=BLUE
        )
        s15_a1 = _add_arrow(s15, 8.46, 2.75, 8.96, 3.22, color=HUST_RED, width_pt=2.0)
        s15_a2 = _add_arrow(s15, 10.98, 2.75, 10.48, 3.22, color=HUST_RED, width_pt=2.0)
        s15_m50 = _add_picture_fit(
            s15,
            _tile("rubik_p50"),
            8.96,
            3.16,
            1.50,
            1.02,
            tmp_dir,
            border_color=HUST_RED,
            border_pt=2.2,
        )
        s15_l50 = _add_textbox(
            s15,
            8.85,
            2.82,
            1.72,
            0.30,
            "Lượt 1: Î₀.₅₀",
            size=11.2,
            bold=True,
            color=HUST_RED,
            align=PP_ALIGN.CENTER,
        )

        s15_a3 = _add_arrow(s15, 7.65, 3.14, 7.95, 4.55, color=GREEN, width_pt=1.8)
        s15_a4 = _add_arrow(s15, 9.35, 4.22, 8.75, 4.55, color=GREEN, width_pt=1.8)
        s15_a5 = _add_arrow(s15, 10.05, 4.22, 10.65, 4.55, color=GREEN, width_pt=1.8)
        s15_a6 = _add_arrow(s15, 11.78, 3.14, 11.48, 4.55, color=GREEN, width_pt=1.8)
        s15_m25 = _add_picture_fit(
            s15,
            _tile("rubik_p25"),
            7.45,
            4.58,
            1.50,
            1.02,
            tmp_dir,
            border_color=GREEN,
            border_pt=2.0,
        )
        s15_l25 = _add_textbox(
            s15,
            7.45,
            5.62,
            1.50,
            0.28,
            "Lượt 2: Î₀.₂₅",
            size=11.0,
            bold=True,
            color=GREEN,
            align=PP_ALIGN.CENTER,
        )
        s15_m75 = _add_picture_fit(
            s15,
            _tile("rubik_p75"),
            10.48,
            4.58,
            1.50,
            1.02,
            tmp_dir,
            border_color=GREEN,
            border_pt=2.0,
        )
        s15_l75 = _add_textbox(
            s15,
            10.48,
            5.62,
            1.50,
            0.28,
            "Lượt 3: Î₀.₇₅",
            size=11.0,
            bold=True,
            color=GREEN,
            align=PP_ALIGN.CENTER,
        )
        s15_bot = _add_textbox(
            s15,
            6.75,
            6.02,
            5.90,
            0.38,
            "720p HD: 5.5 FPS — chậm hơn 2.4× so với IFNet K = 4",
            size=12.0,
            bold=True,
            color=HUST_RED,
            align=PP_ALIGN.CENTER,
        )

        add_click_appear_steps(
            s15,
            [
                [
                    s15_p2,
                    s15_t2,
                    s15_r0,
                    s15_r1,
                    s15_a1,
                    s15_a2,
                    s15_m50,
                    s15_l50,
                    s15_a3,
                    s15_a4,
                    s15_a5,
                    s15_a6,
                    s15_m25,
                    s15_l25,
                    s15_m75,
                    s15_l75,
                    s15_bot,
                ]
            ],
        )
        _set_notes(
            s15,
            """Mốc đối chiếu bên ngoài là Google FILM (34.44M tham số, pretrained trên 51K cảnh Vimeo-90K).
[Click 1] Do FILM chỉ học nội suy đúng giữa t=0.5, để ra 4× nó phải gọi đệ quy 3 lượt (sinh 0.5 trước rồi mới chia đôi ra 0.25 và 0.75) nên độ trễ 720p lên tới 728 ms (5.5 FPS).""",
        )

        # ===================================================================
        # THEORY D — Complexity Analysis: Params vs Activation Memory vs FLOPs
        # ===================================================================
        st_d = new_hust_slide(
            prs,
            "Phân tích Độ phức tạp Toán học của Ba Trường phái",
            0,
            subtitle="Giải thích chặt chẽ vì sao số tham số (Params) KHÔNG quyết định GMACs, VRAM hay tốc độ thực thi",
        )
        _add_math_card(
            st_d,
            tmp_dir,
            0.58,
            1.48,
            12.16,
            1.60,
            "1. FLAVR (9.99M): Nghịch lý 'Ít Param nhất nhưng Nặng VRAM & GMACs nhất'",
            [
                r"$\mathrm{Params}_{(2+1)\mathrm{D}} = k_s^2 C_{\mathrm{in}} M + k_t M C_{\mathrm{out}} \ll k_t k_s^2 C_{\mathrm{in}} C_{\mathrm{out}}, \qquad \mathrm{Activation} = \mathcal{O}(B \cdot C \cdot K \cdot H \cdot W)$"
            ],
            [
                "• Phải giữ toàn bộ khối 5D (K = 4 khung song song) qua các tầng phân giải cao H, H/2 → 2,978.6 GMACs & 5,889 MB VRAM!",
            ],
            border_hex="#1D5D9B",
            bg_hex="#EFF6FF",
            eq_fs=12.0,
            note_fs=10.2,
        )
        td_c2 = _add_math_card(
            st_d,
            tmp_dir,
            0.58,
            3.26,
            12.16,
            1.62,
            "2. EMA-VFI (10.96M): Giảm Attention bậc hai xuống tuyến tính bằng Shifted Window M × M",
            [
                r"$\mathcal{O}_{\mathrm{Global}} = \mathcal{O}\!\left((HW)^2 C\right) \;\Rightarrow\; (32400)^2 \approx 10^9\;\mathrm{(OOM!)} \qquad\mathrm{vs}\qquad \mathcal{O}_{\mathrm{Win}(M=8)} = \mathcal{O}\!\left(HW \cdot K M^2 C\right)$"
            ],
            [
                "• Mỗi pixel chỉ chú ý 64 × 4 = 256 token (tuyến tính theo HW), nhưng 6 khối Transformer + AdaLN vẫn tốn 1,812 GMACs (640 ms).",
            ],
            border_hex="#CE1628",
            bg_hex="#FAE7E9",
            eq_fs=11.8,
            note_fs=10.2,
        )
        td_c3 = _add_math_card(
            st_d,
            tmp_dir,
            0.58,
            5.06,
            12.16,
            1.62,
            "3. IFNet (11.35M): Chi phí thấp nhất nhờ 2D Conv Đa tỷ lệ & Cache Context Encoder",
            [
                r"$\mathrm{FLOPs}_{\mathrm{interval}} = \mathrm{FLOPs}(\mathrm{ContextEnc})_{\times 1} + 3 \cdot \left(\sum_{s \in \{8,4,2,1\}} \mathcal{O}\!\left(\frac{HW}{s^2} C_s^2\right) + \mathrm{RefineUNet}\right)$"
            ],
            [
                "• Chỉ 1,137 GMACs (thấp hơn FLAVR 2.6×), độ trễ 307 ms (13.0 FPS ở 720p) và 2.69 GB VRAM — thống trị tuyệt đối biên Pareto!",
            ],
            border_hex="#1B7F3A",
            bg_hex="#ECFDF5",
            eq_fs=12.0,
            note_fs=10.2,
        )
        add_click_appear_steps(st_d, [[td_c2], [td_c3]])
        _set_notes(
            st_d,
            """Slide phân tích độ phức tạp giải đáp trọn vẹn câu hỏi vì sao ít param không đồng nghĩa chạy nhanh:
(1) FLAVR tách (2+1)D giảm số trọng số xuống 9.99M, nhưng kích thước tensor kích hoạt 5D vẫn tỉ lệ với K·H·W ở độ phân giải gốc nên đẩy lên gần 3,000 GMACs và 5.89 GB VRAM.
[Click 1] (2) Global Attention ở H/8 của 1080p cần ma trận 10⁹ phần tử (tràn ngay 12 GB); cửa sổ 8×8 giảm xuống tuyến tính HW·KM²C nhưng 6 khối Transformer vẫn đẩy độ trễ lên 640 ms.
[Click 2] (3) IFNet chỉ chạy ContextEncoder đúng 1 lần dùng chung cho cả 3 mốc t và toàn bộ là 2D Conv đa tỷ lệ nên tối ưu nhất trên Tensor Cores.""",
        )

        # ===================================================================
        # SLIDE 16 — Section 4 Divider
        # ===================================================================
        add_section_toc_slide(
            prs,
            active_idx=3,
            slide_num=15,
            notes="Phần 4: Huấn luyện Multi-Stride, Hàm Loss (VGG Gram) và Pipeline thực tế.",
        )

        # ===================================================================
        # SLIDE 17 — Adobe240 Data, Multi-Stride Training & Convergence
        # ===================================================================
        s17 = new_hust_slide(prs, "Dữ liệu Adobe240, Multi-Stride Training & Hội tụ", 16)
        _add_node_box(
            s17,
            0.65,
            1.30,
            5.45,
            1.02,
            "Chống data leakage theo clip",
            "133 clip Adobe240 → 93 train / 20 val / 20 test độc lập",
            border=INK_MUTED,
            bg=GRAY_SOFT,
            title_color=INK,
            title_size=14.0,
            sub_size=12.2,
        )
        s17_b2 = _add_node_box(
            s17,
            0.65,
            2.58,
            5.45,
            1.08,
            "Sự cố 30 FPS (+12 dB bài học thật!)",
            "Đợt đầu đọc nhầm 30 FPS (23 dB) → sửa sang 240 FPS bật 36 dB",
            border=HUST_RED,
            bg=HUST_RED_SOFT,
            title_size=14.0,
            sub_size=12.0,
        )
        s17_b3 = _add_node_box(
            s17,
            0.65,
            3.92,
            5.45,
            1.08,
            "Multi-Stride Training (4, 8, 12, 16)",
            "Học cả 60/30/20/15 FPS · crop 384×384 · AMP bfloat16 · batch = 8",
            border=BLUE,
            bg=BLUE_SOFT,
            title_size=14.0,
            sub_size=11.8,
        )
        s17_b4 = _add_node_box(
            s17,
            0.65,
            5.26,
            5.45,
            1.02,
            "Composite Loss (float32)",
            "1.0·Charbonnier + 0.5·Laplacian + 0.12·VGG LPIPS",
            border=GREEN,
            bg=GREEN_SOFT,
            title_size=14.0,
            sub_size=12.0,
        )
        _add_picture_fit(s17, REPORT_IMG / "training_curves.png", 6.32, 1.35, 6.50, 4.70, tmp_dir)
        _add_textbox(
            s17,
            6.38,
            6.10,
            6.40,
            0.48,
            "15 epoch trên RTX 4080: IFNet K = 4 đạt Val tốt nhất 36.42 dB (4.0 giờ)",
            size=12.5,
            bold=True,
            color=GREEN,
            align=PP_ALIGN.CENTER,
        )
        add_click_appear_steps(s17, [[s17_b2], [s17_b3, s17_b4]])
        _set_notes(
            s17,
            """133 clip Adobe240 được tách độc lập theo thư mục clip (93/20/20) để không rò rỉ dữ liệu.
[Click 1] Đợt đầu từng vấp lỗi đọc nhầm nhánh 30 FPS khiến PSNR kẹt ở 23 dB; sửa về 240 FPS gốc bật thẳng lên 36 dB.
[Click 2] Huấn luyện Multi-Stride (4, 8, 12, 16) trong 15 epoch bằng bfloat16, cả 4 mô hình hội tụ êm, dẫn đầu là IFNet K=4 đạt 36.42 dB.""",
        )

        # ===================================================================
        # THEORY E — Composite Loss Mathematical Formulation & λ_style Calibration
        # ===================================================================
        st_e = new_hust_slide(
            prs,
            "Cơ sở Toán học Hàm Loss Tổng hợp (tính ở float32)",
            0,
            subtitle="Thiết kế 4 thành phần bù trừ lẫn nhau từ độ chính xác điểm ảnh đến kết cấu tần số cao",
        )
        _add_math_card(
            st_e,
            tmp_dir,
            0.58,
            1.44,
            12.16,
            1.04,
            "Hàm mục tiêu tổng hợp (Ép tính toàn bộ ở float32 tránh tràn số trên VGG)",
            [
                r"$\mathcal{L}(\hat{I}, I) = 1.0\,\mathcal{L}_{\mathrm{Charb}} + 0.5\,\mathcal{L}_{\mathrm{Lap}} + \lambda_{\mathrm{LPIPS}}\,\mathcal{L}_{\mathrm{LPIPS}} + \lambda_{\mathrm{Style}}\,\mathcal{L}_{\mathrm{Style}}$"
            ],
            [],
            border_hex="#231F20",
            bg_hex="#F6F6F7",
            title_fs=11.2,
            eq_fs=13.2,
        )
        te_c1 = _add_math_card(
            st_e,
            tmp_dir,
            0.58,
            2.64,
            5.96,
            1.92,
            "1. Charbonnier (Smooth L1, ε = 10⁻³)",
            [
                r"$\mathcal{L}_{\mathrm{Charb}} = \mathbb{E}\!\left[\sqrt{(\hat{I} - I)^2 + \varepsilon^2}\right]$"
            ],
            [
                "• Khả vi tại 0 (khắc phục góc nhọn |x| của L1).",
                "• Ít nhạy nhiễu ngoại lai hơn MSE → giữ cạnh sắc hơn L2.",
            ],
            border_hex="#1D5D9B",
            bg_hex="#EFF6FF",
            eq_fs=12.4,
            note_fs=9.6,
        )
        te_c2 = _add_math_card(
            st_e,
            tmp_dir,
            6.78,
            2.64,
            5.96,
            1.92,
            "2. 4-Level Laplacian Pyramid Loss",
            [
                r"$\mathcal{L}_{\mathrm{Lap}} = \sum_{l=1}^{4} 2^{l-1}\,\| L_l(\hat{I}) - L_l(I) \|_1$"
            ],
            [
                "• Tách ảnh thành 4 dải tần số không gian (thô → mịn).",
                "• Trọng số 2^(l−1) phạt mạnh sai lệch cấu trúc ở tầng thô.",
            ],
            border_hex="#1B7F3A",
            bg_hex="#ECFDF5",
            eq_fs=12.4,
            note_fs=9.6,
        )
        te_c3 = _add_math_card(
            st_e,
            tmp_dir,
            0.58,
            4.74,
            5.96,
            1.98,
            "3. Perceptual VGG LPIPS (λ = 0.12 → 0.25)",
            [
                r"$\mathcal{L}_{\mathrm{LPIPS}} = \sum_{\ell} \frac{1}{H_\ell W_\ell}\sum_{h,w} \| w_\ell \odot (\hat{\phi}_\ell^{hw} - \phi_\ell^{hw}) \|_2^2$"
            ],
            [
                "• So sánh đặc trưng VGG chuẩn hóa kênh theo thị giác người.",
                "• Phạt mờ ngay cả khi sai lệch pixel trung bình nhỏ.",
            ],
            border_hex="#6D28D9",
            bg_hex="#F5F3FF",
            eq_fs=11.4,
            note_fs=9.6,
        )
        te_c4 = _add_math_card(
            st_e,
            tmp_dir,
            6.78,
            4.74,
            5.96,
            1.98,
            "4. VGG-16 Gram Style Loss & Chọn λ = 40",
            [
                r"$\mathcal{G}_\ell = \frac{1}{C_\ell H_\ell W_\ell} F_\ell F_\ell^\top, \quad \mathcal{L}_{\mathrm{Style}} = \frac{1}{3}\sum_{\ell \in \mathcal{S}} \|\mathcal{G}_\ell(\hat{I}) - \mathcal{G}_\ell(I)\|_1$"
            ],
            [
                "• Đo tương quan kết cấu bất biến vị trí (relu 1-2, 2-2, 3-3).",
                "• Đo trên Val: Charb ≈ 1.8×10⁻² vs Style ≈ 4.4×10⁻⁴ ⇒ λ = 40!",
            ],
            border_hex="#CE1628",
            bg_hex="#FAE7E9",
            eq_fs=10.8,
            note_fs=9.6,
        )
        add_click_appear_steps(st_e, [[te_c1, te_c2], [te_c3, te_c4]])
        _set_notes(
            st_e,
            """Toàn bộ hàm mất mát được tính ở float32 để tuyệt đối tránh tràn số trên đặc trưng VGG.
[Click 1] Charbonnier bảo toàn cường độ điểm ảnh khả vi tại 0; Laplacian 4 mức tách các dải tần số để giữ cấu trúc đa tỷ lệ.
[Click 2] LPIPS đo khoảng cách thị giác; còn Ma trận Gram đo tương quan kết cấu bất biến vị trí. Con số λ = 40 không hề đoán mò mà cân chỉnh trực tiếp từ tỷ lệ thực đo trên tập Val: 1.8×10⁻² / 4.4×10⁻⁴ ≈ 40.""",
        )

        # ===================================================================
        # SLIDE 18 — VGG-16 Gram Style Loss Visual Intuition (REAL Crops + Gram!)
        # ===================================================================
        s18 = new_hust_slide(
            prs,
            "Trực giác VGG-16 Gram Style Loss & Perception–Distortion",
            17,
            subtitle="Vì sao L1/Charbonnier làm mềm ảnh nhanh và phạt Ma trận Gram kéo độ sắc nét về sát GT",
        )

        # Open: Top row — Real cyclist Base vs GT (problem setup!)
        _add_picture_fit(
            s18,
            _tile("cyc_crop_base"),
            0.72,
            1.48,
            2.80,
            2.20,
            tmp_dir,
            border_color=BLUE,
            border_pt=2.0,
        )
        _add_textbox(
            s18,
            0.72,
            3.72,
            2.80,
            0.52,
            "IFNet Base (30.04 dB)\nTay lái & nếp áo hơi mềm",
            size=11.5,
            bold=True,
            color=BLUE,
            align=PP_ALIGN.CENTER,
        )

        # Click 1: +3 epoch Style FT -> sharp cyclist crop vs GT!
        s18_ar1 = _add_arrow(s18, 3.65, 2.58, 4.78, 2.58, color=HUST_RED, width_pt=2.4)
        s18_l1 = _add_textbox(
            s18,
            3.60,
            1.88,
            1.25,
            0.62,
            "+3 epoch\nStyle FT\n(λ = 40)",
            size=11.2,
            bold=True,
            color=HUST_RED,
            align=PP_ALIGN.CENTER,
        )
        s18_im_st = _add_picture_fit(
            s18,
            _tile("cyc_crop_style"),
            4.90,
            1.48,
            2.80,
            2.20,
            tmp_dir,
            border_color=HUST_RED,
            border_pt=2.4,
        )
        s18_t_st = _add_textbox(
            s18,
            4.90,
            3.72,
            2.80,
            0.52,
            "IFNet + Style FT (44 phút)\nSắc nét tay lái & nếp áo!",
            size=11.5,
            bold=True,
            color=HUST_RED,
            align=PP_ALIGN.CENTER,
        )

        s18_vs = _add_textbox(
            s18,
            7.82,
            2.38,
            1.68,
            0.65,
            "Giữ nguyên\n93 clip gốc!",
            size=12.0,
            bold=True,
            color=GREEN,
            align=PP_ALIGN.CENTER,
        )
        s18_im_gt = _add_picture_fit(
            s18,
            _tile("cyc_crop_gt"),
            9.62,
            1.48,
            2.80,
            2.20,
            tmp_dir,
            border_color=GREEN,
            border_pt=2.0,
        )
        s18_t_gt = _add_textbox(
            s18,
            9.62,
            3.72,
            2.80,
            0.52,
            "Ground Truth (240 FPS)\nKết cấu gốc tham chiếu",
            size=11.5,
            bold=True,
            color=GREEN,
            align=PP_ALIGN.CENTER,
        )

        # Click 2: Bottom row — REAL VGG-16 Gram Matrix Error dropping 3.3x!
        s18_bg = _add_panel_bg(
            s18, 0.68, 4.38, 11.98, 2.35, border=HUST_RED, bg=HUST_RED_SOFT, line_pt=1.6
        )
        s18_gb = _add_picture_fit(
            s18,
            _tile("gram_err_base"),
            0.95,
            4.54,
            2.15,
            1.65,
            tmp_dir,
            border_color=BLUE,
            border_pt=1.8,
        )
        s18_gbt = _add_textbox(
            s18,
            0.80,
            6.24,
            2.45,
            0.36,
            "|G(Base) − G(GT)|: 23.4×10⁻⁴",
            size=11.0,
            bold=True,
            color=BLUE,
            align=PP_ALIGN.CENTER,
        )
        s18_ga = _add_arrow(s18, 3.22, 5.36, 4.38, 5.36, color=HUST_RED, width_pt=2.4)
        s18_gal = _add_textbox(
            s18,
            3.18,
            4.86,
            1.25,
            0.45,
            "Giảm 3.3×!",
            size=11.8,
            bold=True,
            color=HUST_RED,
            align=PP_ALIGN.CENTER,
        )
        s18_gs = _add_picture_fit(
            s18,
            _tile("gram_err_style"),
            4.48,
            4.54,
            2.15,
            1.65,
            tmp_dir,
            border_color=HUST_RED,
            border_pt=2.0,
        )
        s18_gst = _add_textbox(
            s18,
            4.30,
            6.24,
            2.52,
            0.36,
            "|G(Style FT) − G(GT)|: 7.0×10⁻⁴",
            size=11.0,
            bold=True,
            color=HUST_RED,
            align=PP_ALIGN.CENTER,
        )
        s18_ex = _add_node_box(
            s18,
            7.00,
            4.58,
            5.42,
            1.92,
            "Ma trận Gram:  G = F · Fᵀ / (C · H · W)",
            "Đo tương quan kết cấu bất biến vị trí trên VGG-16\n• Charbonnier/L1 trung bình hóa phân phối đa đỉnh → ảnh mờ\n• Phạt L1(G) ép khôi phục tần số cao (LPIPS ↓, PSNR −0.52 dB)",
            border=HUST_RED,
            bg=WHITE,
            title_size=13.0,
            sub_size=11.4,
        )

        add_click_appear_steps(
            s18,
            [
                [s18_ar1, s18_l1, s18_im_st, s18_t_st, s18_vs, s18_im_gt, s18_t_gt],
                [s18_bg, s18_gb, s18_gbt, s18_ga, s18_gal, s18_gs, s18_gst, s18_ex],
            ],
        )
        _set_notes(
            s18,
            """Nhìn trực tiếp vào ảnh phóng đại người đi xe đạp chạy nhanh: IFNet Base đúng vị trí nhưng tay lái và nếp áo hơi mềm.
[Click 1] Giữ nguyên 93 clip Adobe240, chỉ tinh chỉnh thêm 3 epoch với VGG-16 Gram Style Loss (λ=40), tay lái và nếp áo lập tức bật nét sát Ground Truth.
[Click 2] Ở bên dưới là sai lệch Ma trận Gram thực đo trên tầng relu2_2 của VGG-16: giảm hơn 3.3 lần từ 23.4 xuống 7.0 × 10⁻⁴, minh họa trực quan cho Perception–Distortion Tradeoff.""",
        )

        # ===================================================================
        # THEORY F — Blau & Michaeli (CVPR 2018) Perception-Distortion Theorem
        # ===================================================================
        st_f = new_hust_slide(
            prs,
            "Định lý Perception–Distortion Tradeoff (Blau & Michaeli, 2018)",
            0,
            subtitle="Giới hạn lý thuyết bất khả vượt qua giữa sai số điểm ảnh (PSNR) và độ chân thực thị giác (LPIPS)",
        )
        _add_math_card(
            st_f,
            tmp_dir,
            0.58,
            1.48,
            5.85,
            2.42,
            "1. Phát biểu Định lý (CVPR 2018)",
            [
                r"$P(D) = \inf_{p_{\hat{I} \mid \mathcal{A}}} \; d_{\mathrm{perc}}(p_{\hat{I}},\, p_I) \;\;\;\mathrm{s.t.}\;\;\; \mathbb{E}[\Delta(\hat{I}, I)] \leq D$"
            ],
            [
                r"• Nếu phân kỳ $d_{\mathrm{perc}}$ lồi theo đối số đầu (KL, JS, Wasserstein):",
                r"  Hàm biên $P(D)$ luôn LỒI và KHÔNG TĂNG theo $D$.",
                "• Không thể đồng thời cực tiểu Distortion (max PSNR)",
                "  lẫn sai lệch phân phối thị giác (min LPIPS)!",
            ],
            border_hex="#CE1628",
            bg_hex="#FAE7E9",
            eq_fs=11.4,
            note_fs=9.6,
        )
        tf_c2 = _add_math_card(
            st_f,
            tmp_dir,
            0.58,
            4.12,
            5.85,
            2.58,
            "2. Ý nghĩa Thực tiễn khi Chọn Mô hình",
            [],
            [
                "• Điểm tối ưu Distortion (IFNet Base — 30.04 dB):",
                "  Phù hợp đo đạc khoa học / y tế cần bảo toàn pixel.",
                "• Điểm tối ưu Perception (IFNet + Style FT — 29.52 dB):",
                "  Dịch chuyển đúng dọc biên P(D): nét hơn hẳn bằng",
                "  mắt người cho quay chậm giải trí (LPIPS cải thiện).",
            ],
            border_hex="#1B7F3A",
            bg_hex="#ECFDF5",
            note_fs=10.0,
        )
        tf_plot = _add_picture_fit(st_f, pd_plot, 6.62, 1.48, 6.18, 5.22, tmp_dir)
        add_click_appear_steps(st_f, [[tf_plot], [tf_c2]])
        _set_notes(
            st_f,
            """Định lý Perception–Distortion của Blau & Michaeli (CVPR 2018) chứng minh biên tối ưu P(D) giữa sai số điểm ảnh D và phân kỳ phân phối ảnh d_perc(p_Î, p_I) là hàm lồi không tăng.
[Click 1] Đồ thị bên phải vẽ thẳng 3 điểm thực nghiệm của nhóm trên Adobe240 Stride 8: bật Style FT dịch chuyển đúng dọc theo biên P(D) — LPIPS giảm, PSNR đổi nhẹ −0.52 dB.
[Click 2] Điều này giải thích rõ cách chọn bản Base (đo đạc chính xác) hay Style FT (thị giác giải trí).""",
        )

        # ===================================================================
        # SLIDE 19 — Real-World Inference Pipeline (3 Progressive REAL Panels!)
        # ===================================================================
        s19 = new_hust_slide(
            prs,
            "Pipeline Inference cho Video Thực tế (1080p / 4K)",
            18,
            subtitle="Ba cơ chế kỹ thuật bảo đảm chạy mượt trong 12 GB VRAM và sạch lỗi trên video quay thật",
        )

        # Open: Panel 1 — Raised-Cosine Spatial Tiling on real Rubik's frame
        _add_panel_bg(s19, 0.56, 1.52, 3.88, 5.05, border=BLUE, bg=BLUE_SOFT, line_pt=1.8)
        _add_textbox(
            s19,
            0.56,
            1.62,
            3.88,
            0.42,
            "1. Spatial Tiling (768 px)",
            size=14.8,
            bold=True,
            color=BLUE,
            align=PP_ALIGN.CENTER,
        )
        _add_picture_fit(
            s19, _tile("pipe_tile_grid"), 0.74, 2.16, 3.52, 2.55, tmp_dir, border_color=BLUE
        )
        _add_textbox(
            s19,
            0.72,
            4.86,
            3.56,
            1.45,
            "• Streaming FFmpeg RAM hằng số\n• Chia tile 768 px + padding bội 64\n• Trộn Raised-Cosine không lộ vết nối",
            size=12.5,
            bold=True,
            color=INK,
            line_spacing=1.28,
        )

        # Click 1: Panel 2 — Real Scene-Cut MAD + EMD Jump Plot
        s19_p2 = _add_panel_bg(
            s19, 4.72, 1.52, 3.88, 5.05, border=HUST_RED, bg=HUST_RED_SOFT, line_pt=1.8
        )
        s19_t2 = _add_textbox(
            s19,
            4.72,
            1.62,
            3.88,
            0.42,
            "2. Scene-Cut Guard",
            size=14.8,
            bold=True,
            color=HUST_RED,
            align=PP_ALIGN.CENTER,
        )
        s19_i2 = _add_picture_fit(
            s19, _tile("pipe_scenecut_plot"), 4.90, 2.16, 3.52, 2.55, tmp_dir, border_color=HUST_RED
        )
        s19_c2 = _add_textbox(
            s19,
            4.88,
            4.86,
            3.56,
            1.45,
            "• Điểm cắt cảnh: 0.5·MAD + 0.5·EMD\n• Vọt lên 0.274 so với nền 0.02–0.05\n• Bỏ nội suy tại vết cắt → 0 bóng ma",
            size=12.5,
            bold=True,
            color=INK,
            line_spacing=1.28,
        )

        # Click 2: Panel 3 — Real Shadow-Aware Anti-Bleed Gate Mask on Rubik's!
        s19_p3 = _add_panel_bg(
            s19, 8.88, 1.52, 3.88, 5.05, border=GREEN, bg=GREEN_SOFT, line_pt=2.0
        )
        s19_t3 = _add_textbox(
            s19,
            8.88,
            1.62,
            3.88,
            0.42,
            "3. Anti-Bleed Gate (+0.57 dB)",
            size=14.8,
            bold=True,
            color=GREEN,
            align=PP_ALIGN.CENTER,
        )
        s19_i3 = _add_picture_fit(
            s19,
            _tile("rubik_static_gate_overlay"),
            9.06,
            2.16,
            3.52,
            2.55,
            tmp_dir,
            border_color=GREEN,
        )
        s19_c3 = _add_textbox(
            s19,
            9.04,
            4.86,
            3.56,
            1.45,
            "• Khóa sắc nét bàn phím tĩnh (vùng xanh)\n• Chịu được bóng đổ bàn tay\n• Giữ nguyên VFI trên tay & Rubik",
            size=12.5,
            bold=True,
            color=INK,
            line_spacing=1.28,
        )

        add_click_appear_steps(
            s19,
            [
                [s19_p2, s19_t2, s19_i2, s19_c2],
                [s19_p3, s19_t3, s19_i3, s19_c3],
            ],
        )
        _set_notes(
            s19,
            """Để chạy thực tế video 1080p/4K trên 12 GB VRAM:
(1) Streaming FFmpeg + chia tile 768 px bằng trọng số Raised-Cosine không lộ đường nối.
[Click 1] (2) Scene-Cut Guard đo 0.5·MAD + 0.5·EMD vọt lên 0.274 tại vết cắt cảnh thật để chặn bóng ma.
[Click 2] (3) Anti-Bleed Gate tự tách nền tĩnh (bàn phím màu xanh) khỏi vùng bàn tay chuyển động, tăng +0.57 dB trên 120 FPS thật.""",
        )

        # ===================================================================
        # THEORY G — Mathematical Basis of Real-World Pipeline Algorithms
        # ===================================================================
        st_g = new_hust_slide(
            prs,
            "Cơ sở Toán học của Ba Thuật toán Pipeline Thực tế",
            0,
            subtitle="Phân hoạch đơn vị Raised-Cosine, Khoảng cách Wasserstein 1D (EMD) và Lọc nền tĩnh bất biến bóng đổ",
        )
        _add_math_card(
            st_g,
            tmp_dir,
            0.58,
            1.48,
            12.16,
            1.60,
            "1. Spatial Tiling 2D: Phân hoạch Đơn vị (Partition of Unity) trơn C¹",
            [
                r"$w_{\mathrm{1D}}(u) = \frac{1}{2}\left(1 - \cos\!\left(\frac{\pi u}{r}\right)\right)\;\;(0 \leq u \leq r), \qquad \hat{I}(x,y) = \frac{\sum_k W_k(x,y)\,\hat{I}_k(x,y)}{\sum_k W_k(x,y)}$"
            ],
            [
                "• Đạo hàm w'(0) = w'(r) = 0 triệt tiêu hoàn toàn đường ghép (seam) ở biên 768 px ngay cả khi flow hơi lệch giữa 2 tile.",
            ],
            border_hex="#1D5D9B",
            bg_hex="#EFF6FF",
            eq_fs=12.2,
            note_fs=10.2,
        )
        tg_c2 = _add_math_card(
            st_g,
            tmp_dir,
            0.58,
            3.26,
            12.16,
            1.62,
            "2. Scene-Cut Guard: Kết hợp MAD cục bộ + 1D Wasserstein / EMD toàn cục",
            [
                r"$S_{\mathrm{cut}}(I_0, I_1) = \frac{1}{2}\,\mathbb{E}\!\left[|I_1 - I_0|\right] + \frac{1}{2}\,\sum_{b=1}^{16}\left|\mathrm{CDF}_b(I_1) - \mathrm{CDF}_b(I_0)\right|$"
            ],
            [
                "• Lia máy nhanh (pan) làm MAD lớn nhưng bảng màu tổng thể (CDF 16 mức) đổi rất ít → cộng thêm EMD chặn báo động giả!",
            ],
            border_hex="#CE1628",
            bg_hex="#FAE7E9",
            eq_fs=12.4,
            note_fs=10.2,
        )
        tg_c3 = _add_math_card(
            st_g,
            tmp_dir,
            0.58,
            5.06,
            12.16,
            1.64,
            "3. Shadow-Aware Anti-Bleed Gate: Tách Cường độ (Bóng đổ) khỏi Cấu trúc Cạnh",
            [
                r"$d_{\mathrm{blur}} = |B_1 - B_0|, \quad d_{\mathrm{struct}} = \left|\|\nabla B_1\| - \|\nabla B_0\|\right|, \quad \hat{I}_t^{\,\mathrm{gate}} = (1 - \alpha)\,\hat{I}_t + \alpha\left[(1-t)I_0 + t I_1\right]$"
            ],
            [
                r"• Bóng đổ bàn tay làm đổi nhẹ cường độ nhưng giữ nguyên gradient cạnh phím ($d_{\mathrm{struct}} \approx 0$) + đóng hình thái học bảo vệ ngón tay.",
            ],
            border_hex="#1B7F3A",
            bg_hex="#ECFDF5",
            eq_fs=11.4,
            note_fs=10.1,
        )
        add_click_appear_steps(st_g, [[tg_c2], [tg_c3]])
        _set_notes(
            st_g,
            """Cả 3 kỹ thuật hậu xử lý đều có cơ sở toán học rõ ràng chứ không phải heuristic tùy tiện:
(1) Trọng số Raised-Cosine có đạo hàm bằng 0 tại hai đầu biên chồng giúp ghép tile trơn C¹.
[Click 1] (2) Cộng thêm khoảng cách Wasserstein 1D (EMD trên CDF 16 bin) giúp phân biệt cắt cảnh thật với lia máy nhanh.
[Click 2] (3) Kết hợp hiệu cường độ làm mờ với hiệu độ lớn gradient Sobel giúp nhận diện bóng đổ (đổi sáng nhưng không đổi cạnh) và đóng hình thái học bảo vệ vùng bàn tay chuyển động.""",
        )

        # ===================================================================
        # SLIDE 20 — Section 5 Divider
        # ===================================================================
        add_section_toc_slide(
            prs,
            active_idx=4,
            slide_num=19,
            notes="Phần 5: Kết quả thực nghiệm, Ablation Study và 5 video đối chiếu.",
        )

        # ===================================================================
        # THEORY H — Evaluation Metrics, Statistical Rigor & Domain Shift
        # ===================================================================
        st_h = new_hust_slide(
            prs,
            "Độ đo Đánh giá, Kỷ luật Thống kê & Chuyển dịch Miền (Domain Shift)",
            0,
            subtitle="Định nghĩa chuẩn 4 chỉ số định lượng, chống data leakage và công bằng thực nghiệm",
        )
        _add_math_card(
            st_h,
            tmp_dir,
            0.58,
            1.48,
            6.00,
            5.20,
            "1. Bốn Độ đo Định lượng (PSNR · SSIM · LPIPS · Flicker)",
            [
                r"$\mathrm{PSNR} = 10\,\log_{10}\!\left(\frac{1}{\mathrm{MSE}(\hat{I}, I)}\right)\;\;[\mathrm{dB}]$",
                r"$\mathrm{SSIM} = \frac{(2\mu_x\mu_y + c_1)(2\sigma_{xy} + c_2)}{(\mu_x^2 + \mu_y^2 + c_1)(\sigma_x^2 + \sigma_y^2 + c_2)}$",
                r"$\mathrm{LPIPS} = \sum_\ell \frac{1}{H_\ell W_\ell}\sum_{h,w}\|w_\ell \odot (\hat{\phi}_\ell^{hw} - \phi_\ell^{hw})\|_2^2$",
                r"$\mathrm{Flicker} = \mathbb{E}\!\left[\left|\,|\hat{I}_{k+1} - \hat{I}_k| - |I_{k+1}^{\mathrm{GT}} - I_k^{\mathrm{GT}}|\,\right|\right]$",
            ],
            [
                "• Đánh giá đồng thời cả 4 khía cạnh tránh thiên lệch 1 chỉ số.",
            ],
            border_hex="#1D5D9B",
            bg_hex="#EFF6FF",
            eq_fs=11.2,
            note_fs=10.0,
        )
        th_c2 = _add_math_card(
            st_h,
            tmp_dir,
            6.74,
            1.48,
            6.00,
            2.48,
            "2. Kỷ luật Thống kê & Chống Data Leakage",
            [],
            [
                "• Tách theo thư mục clip (93 / 20 / 20): khung kề nhau ở",
                "  240 FPS tương quan >99% → chia theo frame gây rò rỉ nặng!",
                "• Chấm cân bằng 10 cửa sổ × đủ 20 clip (= 600 khung/stride):",
                "  tránh bẫy lấy 200 mẫu đầu rơi gọn vào đúng 1 clip duy nhất.",
                "• Minh bạch ngân sách: FLAVR chấm 180K khung / 60K cửa sổ",
                "  vs IFNet/EMA-VFI 120K khung / 120K cửa sổ (đều đã hội tụ).",
            ],
            border_hex="#1B7F3A",
            bg_hex="#ECFDF5",
            note_fs=9.6,
        )
        th_c3 = _add_math_card(
            st_h,
            tmp_dir,
            6.74,
            4.16,
            6.00,
            2.52,
            "3. Phân tích Chuyển dịch Miền (In-Domain vs OOD)",
            [
                r"$p_{\mathrm{train}}(\mathrm{Adobe240:\;93\;clip}) \;\neq\; p_{\mathrm{test}}(\mathrm{Rubik\;120\;FPS})$"
            ],
            [
                "• In-Domain (Adobe240): IFNet có lợi thế K=4 & khớp miền",
                "  → vượt FILM +0.85 dB PSNR.",
                "• Out-of-Domain (Rubik tự quay): FILM học 51,312 cảnh",
                "  Vimeo-90K → nhỉnh +0.54 dB PSNR, nhưng IFNet thắng SSIM!",
            ],
            border_hex="#CE1628",
            bg_hex="#FAE7E9",
            eq_fs=10.8,
            note_fs=9.6,
        )
        add_click_appear_steps(st_h, [[th_c2], [th_c3]])
        _set_notes(
            st_h,
            """Trước khi vào bảng số liệu, nhóm trình bày ngắn 4 công thức đánh giá (PSNR, SSIM, LPIPS và Temporal Flicker — đo độ khớp sai phân thời gian bậc nhất so với GT).
[Click 1] Kỷ luật thực nghiệm chống data leakage theo clip và chấm trải đều 10 cửa sổ × 20 clip để tránh lệch mẫu.
[Click 2] Khung phân tích chuyển dịch miền giải thích rất rõ vì sao IFNet vượt FILM trên Adobe240 (+0.85 dB) còn FILM nhỉnh +0.54 dB PSNR trên bối cảnh trong nhà mới.""",
        )

        # ===================================================================
        # SLIDE 21 — Main Benchmark (20 Unseen Clips, Strides 4 / 8 / 12)
        # ===================================================================
        s21 = new_hust_slide(prs, "Kết quả chính trên 20 Unseen Clips (Stride 4 / 8 / 12)", 20)
        _add_booktabs_table(
            s21,
            0.68,
            1.05,
            11.95,
            2.24,
            col_widths=[2.55, 1.15, 2.75, 2.75, 2.75],
            headers=[
                "Mô hình",
                "Params",
                "Stride 4 (60→240)\nPSNR ↑ / LPIPS ↓",
                "Stride 8 (30→120)\nPSNR ↑ / LPIPS ↓",
                "Stride 12 (20→80)\nPSNR ↑ / LPIPS ↓",
            ],
            rows=[
                ["IFNet (K = 4)", "11.35M", "34.48 / 0.0810", "30.04 / 0.1163", "26.40 / 0.1590"],
                ["IFNet (K = 2)", "10.96M", "33.99 / 0.0826", "28.63 / 0.1253", "25.36 / 0.1699"],
                ["FLAVR (K = 4)", "9.99M", "33.39 / 0.1009", "27.80 / 0.1748", "24.83 / 0.2340"],
                ["EMA-VFI (K = 4)", "10.96M", "33.07 / 0.0933", "27.72 / 0.1481", "24.54 / 0.2008"],
                [
                    "Google FILM (Pretrained)",
                    "34.44M",
                    "33.96 / 0.0791",
                    "29.19 / 0.1142",
                    "25.82 / 0.1528",
                ],
            ],
            highlight_row=0,
            italic_row=4,
            font_size=11.6,
        )
        _add_picture_fit(
            s21, REPORT_IMG / "motion_stride_degradation.png", 0.72, 3.56, 7.65, 3.20, tmp_dir
        )
        s21_co = _add_callout(
            s21,
            8.55,
            3.95,
            4.10,
            2.45,
            "IFNet (K = 4) dẫn đầu PSNR cả 3 stride:\n\n• 30.04 dB ở Stride 8\n• +2.24 dB trên FLAVR\n• +0.85 dB trên FILM 34.4M\n• FILM vẫn giữ LPIPS tốt nhất",
            accent=HUST_RED,
            bg=HUST_RED_SOFT,
            size=13.5,
            align=PP_ALIGN.LEFT,
        )
        add_click_appear_steps(s21, [[s21_co]])
        _set_notes(
            s21,
            "Lấy đều 10 cửa sổ × 20 clip test chưa từng thấy (600 khung/stride). IFNet K=4 dẫn đầu PSNR cả 3 mức (30.04 dB ở Stride 8, vượt FLAVR +2.24 dB và vượt FILM +0.85 dB); FLAVR tăng LPIPS vọt lên 0.2340 ở Stride 12 vì không warp pixel.",
        )

        # ===================================================================
        # SLIDE 22 — 720p HD Pareto Frontier
        # ===================================================================
        s22 = new_hust_slide(prs, "Biên Pareto 720p HD: Ít tham số không đồng nghĩa chạy nhanh", 21)
        _add_picture_fit(
            s22, REPORT_IMG / "quality_vs_latency_720p.png", 0.75, 1.05, 11.85, 4.45, tmp_dir
        )
        s22_k1 = _add_callout(
            s22,
            0.72,
            5.62,
            3.78,
            1.12,
            "FLAVR (9.99M — nhẹ param nhất)\n2,979 GMACs · 5.89 GB VRAM!",
            accent=HUST_RED,
            bg=HUST_RED_SOFT,
            size=13.2,
        )
        s22_k2 = _add_callout(
            s22,
            4.78,
            5.62,
            3.78,
            1.12,
            "IFNet K = 4 (Đỉnh Pareto)\n13.0 FPS (2.4× FILM) · 2.69 GB",
            accent=GREEN,
            bg=GREEN_SOFT,
            size=13.2,
        )
        s22_k3 = _add_callout(
            s22,
            8.84,
            5.62,
            3.78,
            1.12,
            "IFNet K = 2 (Nhanh nhất)\n16.4 FPS · 2.35 GB VRAM",
            accent=BLUE,
            bg=BLUE_SOFT,
            size=13.2,
        )
        add_click_appear_steps(s22, [[s22_k1], [s22_k2, s22_k3]])
        _set_notes(
            s22,
            "Ở 720p HD trên RTX 4080: FLAVR ít tham số nhất (9.99M) nhưng tensor 5D đẩy lên 2,979 GMACs và 5.89 GB VRAM; IFNet K=4 thống trị biên Pareto ở 13.0 FPS (nhanh 2.4× FILM) chỉ tốn 2.69 GB VRAM.",
        )

        # ===================================================================
        # SLIDE 23 — EMBEDDED VIDEO 1: Truck IFNet + HSV Optical Flow
        # ===================================================================
        s23 = new_hust_slide(
            prs,
            "Trực quan hóa chuyển động: IFNet 4× & HSV Optical Flow",
            22,
            subtitle="Video nhúng: Cảnh xe bán tải 720p (chuyển động cứng) — IFNet 22.88 dB vs FILM 16.35 dB",
        )
        _add_movie_fit(
            s23, DEMO_DIR / "demo1_truck_ifnet_and_flow.mp4", posters["v1"], 0.65, 1.55, 12.0, 4.25
        )
        _add_textbox(
            s23,
            0.75,
            6.02,
            11.8,
            0.65,
            "Trường Optical Flow tường minh bám chặt thân xe bán tải — giữ sắc nét lưới tản nhiệt và đèn pha (bấm video để phát).",
            size=14.5,
            bold=True,
            color=INK,
            align=PP_ALIGN.CENTER,
        )
        _set_notes(
            s23,
            "[Bấm phát video ngay trên slide (~6 giây)] Trường Optical Flow bám sát thân xe bán tải, giúp IFNet đạt 22.88 dB trên vùng phóng đại — bỏ xa FILM 16.35 dB.",
        )

        # ===================================================================
        # SLIDE 24 — Ablation 1 + EMBEDDED VIDEO 2: Cyclist VGG Style FT
        # ===================================================================
        s24 = new_hust_slide(
            prs,
            "Ablation 1: VGG-16 Gram Style Loss & Perception–Distortion",
            23,
            subtitle="Video nhúng: IFNet Base vs IFNet + Style FT (3 epoch / 44 phút) vs Pretrained FILM",
        )
        _add_movie_fit(
            s24,
            DEMO_DIR / "demo2_cyclist_style_ablation.mp4",
            posters["v2"],
            0.58,
            1.48,
            12.15,
            2.75,
        )
        _add_booktabs_table(
            s24,
            0.68,
            4.42,
            7.15,
            2.18,
            col_widths=[2.75, 2.20, 2.20],
            headers=["Phiên bản mô hình", "Stride 8 (PSNR / LPIPS)", "Stride 12 (PSNR / LPIPS)"],
            rows=[
                ["IFNet Base (Charb + Lap + LPIPS)", "30.04 / 0.1163", "26.40 / 0.1590"],
                ["IFNet + Style FT (λ = 40)", "29.52 / 0.1158", "25.81 / 0.1575"],
                ["Google FILM (Pretrained, 34.4M)", "29.19 / 0.1142", "25.82 / 0.1528"],
            ],
            highlight_row=1,
            italic_row=2,
            font_size=12.0,
        )
        _add_callout(
            s24,
            8.08,
            4.55,
            4.58,
            1.95,
            "Giữ nguyên 93 clip Adobe240:\n3 epoch Style FT làm sắc tay lái & nếp áo gần sát FILM.\n\nLPIPS cải thiện · PSNR −0.52 dB (vẫn > FILM 29.19 dB)!",
            accent=HUST_RED,
            bg=HUST_RED_SOFT,
            size=13.0,
            align=PP_ALIGN.LEFT,
        )
        _set_notes(
            s24,
            "[Bấm phát video so sánh 3 khung hình] Chỉ 3 epoch Style FT làm bật độ nét tay lái và nếp áo gần sát FILM, LPIPS cải thiện ở Stride 8 & 12, PSNR giảm nhẹ 0.52 dB — vẫn cao hơn FILM.",
        )

        # ===================================================================
        # SLIDE 25 — Ablation 2: Context Window K=2 vs K=4
        # ===================================================================
        s25 = new_hust_slide(prs, "Ablation 2: Context Window K = 2 vs K = 4 trên IFNet", 24)
        s25_a1 = _add_callout(
            s25,
            0.70,
            1.15,
            3.78,
            1.25,
            "+3.6% Params\n10.96M → 11.35M (+339 MB VRAM)",
            accent=BLUE,
            bg=BLUE_SOFT,
            size=14.0,
        )
        s25_a2 = _add_callout(
            s25,
            4.78,
            1.15,
            3.78,
            1.25,
            "+1.41 dB ở Stride 8\nClip khó nhất tăng +2.6 đến +3.0 dB!",
            accent=GREEN,
            bg=GREEN_SOFT,
            size=14.0,
        )
        s25_a3 = _add_callout(
            s25,
            8.86,
            1.15,
            3.78,
            1.25,
            "Bước ngoặt vượt FILM\n28.63 (K=2) < 29.19 (FILM) < 30.04 (K=4)",
            accent=HUST_RED,
            bg=HUST_RED_SOFT,
            size=12.8,
        )
        _add_picture_fit(
            s25, REPORT_IMG / "per_clip_psnr_20clips.png", 0.70, 2.55, 11.95, 4.18, tmp_dir
        )
        add_click_appear_steps(s25, [[s25_a1], [s25_a2], [s25_a3]])
        _set_notes(
            s25,
            "Chỉ tăng 3.6% tham số từ K=2 lên K=4 mang lại +1.41 dB ở Stride 8 (tăng +2.6 đến +3.0 dB trên clip hành động khó nhất) — bước ngoặt đưa IFNet vượt Google FILM.",
        )

        # ===================================================================
        # SLIDE 26 — Out-of-Domain 120 FPS Proof + EMBEDDED VIDEO 3
        # ===================================================================
        s26 = new_hust_slide(
            prs,
            "Kiểm thử Out-of-Domain: Video tự quay 120 FPS (Giải Rubik)",
            25,
            subtitle="Video nhúng: Tự quay iPhone 120 FPS → bỏ 75% khung xuống 30 FPS → chấm trực tiếp 405 khung Ground Truth",
        )
        _add_movie_fit(
            s26, DEMO_DIR / "demo5_rubiks120_ifnet_vs_gt.mp4", posters["v3"], 0.65, 1.42, 12.0, 3.45
        )
        _add_booktabs_table(
            s26,
            0.68,
            5.02,
            6.55,
            1.78,
            col_widths=[3.15, 1.10, 1.15, 1.15],
            headers=["Mô hình (405 khung GT thật)", "PSNR ↑", "SSIM ↑", "LPIPS ↓"],
            rows=[
                ["IFNet K=4 (Anti-Bleed Gate ON)", "33.09", "0.9083", "0.2074"],
                ["IFNet K=4 (Gate OFF)", "32.52", "0.8976", "0.2158"],
                ["Google FILM (Pretrained, 34.4M)", "33.63", "0.9065", "0.2052"],
            ],
            highlight_row=0,
            italic_row=2,
            font_size=11.5,
        )
        _add_bullet_item(
            s26,
            7.48,
            5.05,
            5.20,
            0.85,
            "Anti-Bleed Gate (+0.57 dB): ",
            "Khóa sắc nét bàn phím; SSIM 0.9083 cao nhất cả 7 mô hình (vượt FILM).",
            size=12.8,
            bullet_color=GREEN,
        )
        _add_bullet_item(
            s26,
            7.48,
            5.95,
            5.20,
            0.85,
            "Minh bạch OOD: ",
            "FILM nhỉnh +0.54 dB PSNR ngoài miền nhờ học trên 51K cảnh Vimeo-90K.",
            size=12.8,
            bullet_color=HUST_RED,
        )
        _set_notes(
            s26,
            "[Bấm phát video 120 FPS GT vs IFNet] Tự quay 120 FPS gốc bằng iPhone, bỏ 75% khung rồi chấm thẳng 405 khung GT thật. Bật Anti-Bleed Gate tăng +0.57 dB và đạt SSIM 0.9083 cao nhất toàn bộ 7 cấu hình.",
        )

        # ===================================================================
        # SLIDE 27 — EMBEDDED VIDEOS 4 & 5: Original 30 FPS vs 4x Slow-Mo
        # ===================================================================
        s27 = new_hust_slide(
            prs,
            "Demo Video: Đầu vào 30 FPS vs Kết quả 4× Slow-Motion",
            26,
            subtitle="So sánh trực tiếp video gốc 30 FPS (1.5 giây) và video nội suy bởi IFNet K = 4 (5.9 giây · 4N − 3 khung)",
        )
        _add_textbox(
            s27,
            0.68,
            1.42,
            5.80,
            0.40,
            "Video gốc 30 FPS · 45 khung (1.5 giây)",
            size=16.0,
            bold=True,
            color=HUST_RED,
            align=PP_ALIGN.CENTER,
        )
        _add_movie_fit(
            s27,
            DEMO_DIR / "inputs/demo1_truck_rigid_30fps.mp4",
            posters["orig"],
            0.68,
            1.88,
            5.80,
            3.35,
        )
        _add_textbox(
            s27,
            0.68,
            5.35,
            5.80,
            0.85,
            "Đầu vào 720p ở tốc độ thật (30 FPS).\nBấm video để xem chuyển động gốc.",
            size=13.5,
            color=INK_MUTED,
            align=PP_ALIGN.CENTER,
        )
        _add_textbox(
            s27,
            6.85,
            1.42,
            5.80,
            0.40,
            "IFNet (K = 4) · 4× Slow-Motion · 177 khung (5.9 giây)",
            size=16.0,
            bold=True,
            color=GREEN,
            align=PP_ALIGN.CENTER,
        )
        _add_movie_fit(
            s27, DEMO_DIR / "per_model/demo1_ifnet.mp4", posters["slow4x"], 6.85, 1.88, 5.80, 3.35
        )
        _add_textbox(
            s27,
            6.85,
            5.35,
            5.80,
            0.85,
            "Sinh thêm 132 khung trung gian (4N − 3 = 177).\nMượt 4× ở 720p — sắc nét lưới tản nhiệt và đèn pha.",
            size=13.5,
            bold=True,
            color=INK,
            align=PP_ALIGN.CENTER,
        )
        _set_notes(
            s27,
            "[Bấm phát video bên trái (1.5s) trước, rồi bấm video bên phải (5.9s)] So sánh trực quan nhất giữa đầu vào 30 FPS và kết quả 4× Slow-Motion do IFNet K=4 sinh ra.",
        )

        # ===================================================================
        # SLIDE 28 — Section 6 Divider
        # ===================================================================
        add_section_toc_slide(
            prs,
            active_idx=5,
            slide_num=27,
            notes="Phần 6: Kết luận, Hạn chế trung thực và Hướng phát triển.",
        )

        # ===================================================================
        # SLIDE 29 — Conclusions, Honest Limitations & Future Work
        # ===================================================================
        s29 = new_hust_slide(prs, "Kết luận, Hạn chế & Hướng phát triển", 28)
        vdiv = s29.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(6.62), Inches(1.25), Inches(0.015), Inches(5.35)
        )
        vdiv.shadow.inherit = False
        vdiv.fill.solid()
        vdiv.fill.fore_color.rgb = GRAY_LINE
        vdiv.line.fill.background()

        _add_textbox(
            s29, 0.68, 1.20, 5.7, 0.45, "Đóng góp chính", size=19.0, bold=True, color=GREEN
        )
        _add_bullet_item(
            s29,
            0.68,
            1.80,
            5.7,
            1.15,
            "IFNet (K = 4) dẫn đầu Pareto: ",
            "30.04 dB (Stride 8), 13.0 FPS ở 720p (2.4× FILM), 2.69 GB VRAM.",
            size=15.0,
            bullet_color=GREEN,
        )
        _add_bullet_item(
            s29,
            0.68,
            3.05,
            5.7,
            1.25,
            "3 Ablation định lượng rõ ràng: ",
            "K=4 (+1.41 dB, vượt FILM), Style FT (3.3× giảm lỗi Gram), và 120 FPS OOD (+0.57 dB).",
            size=15.0,
            bullet_color=GREEN,
        )
        _add_bullet_item(
            s29,
            0.68,
            4.45,
            5.7,
            1.15,
            "Pipeline thực tế hoàn chỉnh: ",
            "Streaming FFmpeg, Raised-Cosine Tiling, Scene-Cut Guard và Anti-Bleed Gate.",
            size=15.0,
            bullet_color=GREEN,
        )

        s29_h1 = _add_textbox(
            s29, 6.95, 1.20, 5.7, 0.45, "Hạn chế trung thực", size=19.0, bold=True, color=HUST_RED
        )
        s29_l1 = _add_bullet_item(
            s29,
            6.95,
            1.78,
            5.7,
            0.95,
            "Quy mô dữ liệu: ",
            "93 clip Adobe240 nhỏ hơn nhiều so với 51K cảnh Vimeo-90K.",
            size=14.5,
            bullet_color=HUST_RED,
        )
        s29_l2 = _add_bullet_item(
            s29,
            6.95,
            2.78,
            5.7,
            1.00,
            "Ca biên khó: ",
            "Vật thể cực mảnh ở Stride 12 và ngưỡng Scene-Cut cố định nhạy ánh sáng.",
            size=14.5,
            bullet_color=HUST_RED,
        )

        s29_h2 = _add_textbox(
            s29, 6.95, 4.02, 5.7, 0.45, "Hướng phát triển", size=19.0, bold=True, color=BLUE
        )
        s29_f1 = _add_bullet_item(
            s29,
            6.95,
            4.58,
            5.7,
            0.72,
            "Pretrain Vimeo-90K + Style Loss ",
            "để xóa khoảng cách OOD & LPIPS.",
            size=14.5,
            bullet_color=BLUE,
        )
        s29_f2 = _add_bullet_item(
            s29,
            6.95,
            5.30,
            5.7,
            0.72,
            "Flow pyramid 5 mức (1/16) & TensorRT fp16 ",
            "đạt real-time >30 FPS.",
            size=14.5,
            bullet_color=BLUE,
        )
        s29_f3 = _add_bullet_item(
            s29,
            6.95,
            6.02,
            5.7,
            0.72,
            "Scene-Cut classifier nhẹ ",
            "xử lý tốt cả fade và dissolve.",
            size=14.5,
            bullet_color=BLUE,
        )
        add_click_appear_steps(s29, [[s29_h1, s29_l1, s29_l2], [s29_h2, s29_f1, s29_f2, s29_f3]])
        _set_notes(
            s29,
            "Tóm gọn 3 đóng góp cốt lõi, thẳng thắn nhìn nhận 2 hạn chế chính và 3 hướng mở rộng khả thi.",
        )

        # ===================================================================
        # SLIDE 30 — Official HUST Thank-You / Q&A Closing
        # ===================================================================
        s30 = prs.slides.add_slide(prs.slide_layouts[6])
        _apply_bg_image(s30, ASSETS / "bg-169-5.png")
        _add_textbox(
            s30,
            5.15,
            2.35,
            7.65,
            1.65,
            "Cảm ơn Thầy và Hội đồng\nđã lắng nghe!",
            size=34,
            bold=True,
            color=HUST_RED,
            align=PP_ALIGN.CENTER,
            line_spacing=1.25,
        )
        _add_textbox(
            s30,
            5.15,
            4.30,
            7.65,
            0.65,
            "Q & A",
            size=24,
            bold=True,
            color=INK,
            align=PP_ALIGN.CENTER,
        )
        _add_textbox(
            s30,
            5.15,
            5.25,
            7.65,
            0.90,
            "Deep Frame Generation (IT3190 — HUST SoICT)\nTrần Tuấn Anh · Lê Thành Trung · Nguyễn Tuấn Long",
            size=14,
            color=INK_MUTED,
            align=PP_ALIGN.CENTER,
            line_spacing=1.35,
        )
        _set_notes(
            s30, "Cảm ơn Thầy Thân Quang Khoát và Hội đồng đã lắng nghe! Mời Thầy đặt câu hỏi ạ."
        )

        OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
        prs.save(str(OUT_PPTX))
        print(
            f"Saved {OUT_PPTX} ({OUT_PPTX.stat().st_size / (1024 * 1024):.2f} MB, {len(prs.slides)} slides)"
        )


if __name__ == "__main__":
    build_deck()
