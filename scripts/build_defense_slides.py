"""Build the HUST-themed 25-slide defense PowerPoint deck for Deep Frame Generation (dfg).

Uses official HUST slide backgrounds (matching ~/repos/lingine visual identity),
clean booktabs-style tables, native PowerPoint progressive architecture &
algorithm diagrams, Beamer-style instant Appear click-to-show reveals (zero
fade, zero slide transitions), and 5 embedded H.264 demo videos (including
side-by-side Original 30 FPS vs 4x Slow-Motion).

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
DEMO_DIR = ROOT / "results/capstone_demo"
OUT_PPTX = ROOT / "docs/slides/dfg_defense_slides.pptx"

FONT = "Liberation Sans"

# Official HUST color palette (from lingine/docs/slides/beamercolorthemehust.sty)
HUST_RED = RGBColor(0xCE, 0x16, 0x28)
HUST_RED_SOFT = RGBColor(0xFA, 0xE7, 0xE9)
HUST_RED_BORDER = RGBColor(0xE6, 0x8A, 0x93)
HUST_GOLD = RGBColor(0xE5, 0x9C, 0x0A)
HUST_GOLD_SOFT = RGBColor(0xFD, 0xF8, 0xE6)
INK = RGBColor(0x23, 0x1F, 0x20)
INK_MUTED = RGBColor(0x58, 0x55, 0x56)
GRAY_FADED = RGBColor(0xB0, 0xAE, 0xAF)
GRAY_LINE = RGBColor(0xD2, 0xD2, 0xD2)
BLUE = RGBColor(0x1D, 0x5D, 0x9B)
BLUE_SOFT = RGBColor(0xEF, 0xF6, 0xFF)
GREEN = RGBColor(0x1B, 0x7F, 0x3A)
GREEN_SOFT = RGBColor(0xEC, 0xFD, 0xF5)
PURPLE = RGBColor(0x6D, 0x28, 0xD9)
PURPLE_SOFT = RGBColor(0xF5, 0xF3, 0xFF)
GRAY_SOFT = RGBColor(0xF7, 0xF7, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

SECTIONS = [
    "1. Bài toán & Thách thức",
    "2. Cơ sở lý thuyết",
    "3. Ba kiến trúc ngang tầm tham số",
    "4. Huấn luyện & Pipeline thực tế",
    "5. Thực nghiệm & Ablation Study",
    "6. Kết luận & Hướng phát triển",
]


# ---------------------------------------------------------------------------
# OOXML Helper: Beamer-Style Instant Click-to-Show (Appear, NO Fade!)
# ---------------------------------------------------------------------------
def add_click_appear_steps(slide, shape_groups: list[list[object]]) -> None:
    """Reveal groups of shapes instantaneously on click (ECMA-376 Appear, presetID=1).

    Exact PowerPoint equivalent of Beamer \\pause / \\onslide<k-> in ~/repos/lingine:
    zero fade, zero motion, zero slide transitions — just instant click-to-show.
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
# Native Vector Diagram Primitives (Exact TikZ-in-PowerPoint Look)
# ---------------------------------------------------------------------------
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
    sub_size: float = 11.2,
    line_pt: float = 1.8,
):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shp.adjustments[0] = 0.12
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
            r.font.bold = False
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
    width_pt: float = 1.9,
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


def _add_circle(
    slide,
    cx: float,
    cy: float,
    r: float,
    *,
    fill: RGBColor,
    border: RGBColor,
    line_pt: float = 1.5,
):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.OVAL, Inches(cx - r), Inches(cy - r), Inches(2 * r), Inches(2 * r)
    )
    shp.shadow.inherit = False
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.color.rgb = border
    shp.line.width = Pt(line_pt)
    return shp


# ---------------------------------------------------------------------------
# Crisp HUST-Palette Matplotlib Diagrams
# ---------------------------------------------------------------------------
def _init_mpl() -> None:
    plt.rcParams["font.family"] = FONT
    plt.rcParams["mathtext.fontset"] = "dejavusans"


def make_diag_timeline_4x(out_dir: Path) -> Path:
    _init_mpl()
    out = out_dir / "diag_timeline_4x.png"
    fig, ax = plt.subplots(figsize=(11.8, 2.15), dpi=240)
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 2.4)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    slots = [
        (0.4, r"$I_{-1}$", "t = -1", "#F3F4F6", "#646262", "-"),
        (2.0, r"$I_0$", "t = 0", "#EFF6FF", "#1D5D9B", "-"),
        (3.6, r"$\hat{I}_{0.25}$", "t = 0.25", "#FAE7E9", "#CE1628", "--"),
        (5.2, r"$\hat{I}_{0.50}$", "t = 0.50", "#FAE7E9", "#CE1628", "--"),
        (6.8, r"$\hat{I}_{0.75}$", "t = 0.75", "#FAE7E9", "#CE1628", "--"),
        (8.4, r"$I_1$", "t = 1", "#EFF6FF", "#1D5D9B", "-"),
        (10.0, r"$I_2$", "t = 2", "#F3F4F6", "#646262", "-"),
    ]
    for sx, lbl, sub, fc, ec, ls in slots:
        r = patches.FancyBboxPatch(
            (sx, 0.78),
            1.32,
            0.96,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor=fc,
            edgecolor=ec,
            linewidth=2.2,
            linestyle=ls,
        )
        ax.add_patch(r)
        ax.text(
            sx + 0.66,
            1.38,
            lbl,
            ha="center",
            va="center",
            fontsize=15.5,
            fontweight="bold",
            color=ec,
        )
        ax.text(sx + 0.66, 0.98, sub, ha="center", va="center", fontsize=9.5, color="#4E4B4C")

    ax.annotate(
        "",
        xy=(11.85, 0.42),
        xytext=(0.35, 0.42),
        arrowprops=dict(arrowstyle="->", color="#7A7879", lw=1.8),
    )
    ax.text(
        11.9, 0.42, "t", ha="left", va="center", fontsize=11.5, fontweight="bold", color="#4E4B4C"
    )

    ax.text(
        5.86,
        2.08,
        r"Context Window $K=4$: $[I_{-1}, I_0, I_1, I_2]$",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#1D5D9B",
    )
    ax.plot([0.4, 11.32], [1.90, 1.90], color="#1D5D9B", lw=1.6)
    ax.text(
        5.86,
        0.14,
        r"Sinh 3 khung hình trung gian mỗi khoảng  $\Rightarrow$  $N_{\mathrm{out}} = 4N - 3$",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#CE1628",
    )

    plt.tight_layout(pad=0.1)
    fig.savefig(out, dpi=240, facecolor="#FFFFFF")
    plt.close(fig)
    return out


def make_diag_k2_vs_k4(out_dir: Path) -> Path:
    _init_mpl()
    out = out_dir / "diag_k2_vs_k4.png"
    fig, ax = plt.subplots(figsize=(11.6, 2.25), dpi=240)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 2.95)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    xs = np.linspace(1.2, 10.8, 150)

    def y_of(v):
        return 0.65 + 1.85 * np.sin((v - 1.2) / 9.6 * np.pi)

    ax.plot(
        xs,
        y_of(xs),
        color="#1B7F3A",
        lw=3.0,
        label="Quỹ đạo thật — K = 4 nắm bắt gia tốc & độ cong",
    )

    kpts = [
        (1.9, r"$I_{-1}$", "#646262"),
        (4.2, r"$I_0$", "#1D5D9B"),
        (7.8, r"$I_1$", "#1D5D9B"),
        (10.1, r"$I_2$", "#646262"),
    ]
    y0, y1 = y_of(4.2), y_of(7.8)
    ax.plot(
        [4.2, 7.8],
        [y0, y1],
        color="#CE1628",
        lw=2.6,
        ls="--",
        label="K = 2 buộc giả định chuyển động thẳng đều",
    )

    ym_true = y_of(6.0)
    ym_lin = (y0 + y1) / 2
    ax.scatter([6.0], [ym_true], s=95, color="#1B7F3A", zorder=6)
    ax.scatter([6.0], [ym_lin], s=85, color="#CE1628", marker="x", lw=2.6, zorder=6)
    ax.annotate(
        "",
        xy=(6.0, ym_true - 0.08),
        xytext=(6.0, ym_lin + 0.08),
        arrowprops=dict(arrowstyle="<->", color="#E59C0A", lw=2.2),
    )
    ax.annotate(
        "Sai lệch do gia tốc",
        xy=(6.08, (ym_true + ym_lin) / 2),
        xytext=(7.25, 2.66),
        fontsize=11.0,
        fontweight="bold",
        color="#B45309",
        va="center",
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.6, connectionstyle="arc3,rad=-0.15"),
    )

    for kx, klbl, col in kpts:
        ky = y_of(kx)
        ax.scatter([kx], [ky], s=85, color=col, zorder=5)
        ax.text(
            kx, ky - 0.25, klbl, ha="center", va="top", fontsize=12.5, fontweight="bold", color=col
        )

    ax.legend(loc="lower center", ncol=2, frameon=False, fontsize=11.0, bbox_to_anchor=(0.5, -0.05))
    plt.tight_layout(pad=0.1)
    fig.savefig(out, dpi=240, facecolor="#FFFFFF")
    plt.close(fig)
    return out


def make_diag_shifted_window(out_dir: Path) -> Path:
    _init_mpl()
    out = out_dir / "diag_shifted_window.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.8, 2.55), dpi=240)
    fig.patch.set_facecolor("#FFFFFF")

    for ax, title, shifted in [
        (ax1, "Layer 1 & 3: Window 8×8", False),
        (ax2, "Layer 2 & 4: Shifted 4 px", True),
    ]:
        ax.set_xlim(0, 16)
        ax.set_ylim(0, 16)
        ax.set_aspect("equal")
        ax.axis("off")
        for g in range(17):
            ax.plot([g, g], [0, 16], color="#E5E7EB", lw=0.7)
            ax.plot([0, 16], [g, g], color="#E5E7EB", lw=0.7)
        ax.add_patch(patches.Rectangle((0, 0), 16, 16, fill=False, edgecolor="#CE1628", lw=2.4))
        lines = [4, 12] if shifted else [8]
        for ln in lines:
            ax.plot([ln, ln], [0, 16], color="#CE1628", lw=2.4)
            ax.plot([0, 16], [ln, ln], color="#CE1628", lw=2.4)
        ax.set_title(title, fontsize=11.0, fontweight="bold", color="#231F20", pad=6)

    plt.tight_layout(pad=0.35)
    fig.savefig(out, dpi=240, facecolor="#FFFFFF")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Slide Layout Primitives (HUST Official Theme)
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
    size: float = 17,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = INK,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
    line_spacing: float = 1.22,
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
    for idx, line in enumerate(lines):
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
    size: float = 16.5,
    bullet_color: RGBColor = HUST_RED,
    prefix_color: RGBColor = INK,
    text_color: RGBColor = INK,
    marker: str = "◇  ",
    line_spacing: float = 1.22,
):
    """Single bullet as its own textbox so each story beat can fade in on click."""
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
    size: float = 15.0,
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
    shp.line.width = Pt(1.4)
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.16)
    tf.margin_right = Inches(0.16)
    lines = text.split("\n")
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = 1.18
        r = p.add_run()
        r.text = line
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = accent
    return shp


def _add_picture_fit(
    slide, img_path: Path, x: float, y: float, max_w: float, max_h: float, opt_dir: Path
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
    return slide.shapes.add_picture(
        str(embed_path), Inches(px), Inches(py), width=Inches(w), height=Inches(h)
    )


def _add_movie_fit(
    slide, video_path: Path, poster_path: Path, x: float, y: float, max_w: float, max_h: float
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
    """Apply clean LaTeX booktabs-style horizontal borders only (no vertical lines)."""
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

    # Header row (booktabs toprule + midrule)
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
        size=22.5,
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
            size=14.0,
            bold=True,
            color=WHITE,
            valign=MSO_ANCHOR.MIDDLE,
        )
    # Clean bottom-right slide number (exact lingine style)
    _add_textbox(
        slide,
        11.85,
        7.03,
        1.05,
        0.34,
        str(slide_num),
        size=13.5,
        bold=True,
        color=HUST_RED,
        align=PP_ALIGN.RIGHT,
    )
    return slide


def add_section_toc_slide(prs: Presentation, active_idx: int | None, slide_num: int, notes: str):
    """Exact lingine section-roadmap slide highlighting the active section."""
    slide = new_hust_slide(
        prs,
        "Mục lục",
        slide_num,
    )
    start_y = 1.48
    step_y = 0.82
    for idx, label in enumerate(SECTIONS):
        is_active = active_idx is None or idx == active_idx
        col = HUST_RED if is_active else GRAY_FADED
        if active_idx is not None and idx == active_idx:
            # Subtle left accent indicator on active section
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


# ---------------------------------------------------------------------------
# Main Deck Builder (25 Slides — Speaker-Independent, Story-Driven)
# ---------------------------------------------------------------------------
def build_deck() -> None:
    with tempfile.TemporaryDirectory(prefix="dfg_hust_slides_") as tmp:
        tmp_dir = Path(tmp)

        # Generate Matplotlib diagrams (timelines / smooth curves / attention grids)
        d_time = make_diag_timeline_4x(tmp_dir)
        d_k2k4 = make_diag_k2_vs_k4(tmp_dir)
        d_win = make_diag_shifted_window(tmp_dir)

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
        # SLIDE 1 — Official HUST Cover (exact lingine layout)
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
            """[0:00 – 0:25]
Chào Thầy Thân Quang Khoát và Hội đồng.
Hôm nay em xin đại diện nhóm trình bày bài tập lớn môn Nhập môn Học máy: Deep Frame Generation — nghiên cứu, tự huấn luyện từ đầu và so sánh công bằng 3 trường phái kiến trúc học sâu cho bài toán nội suy khung hình video 4× (30 → 120 FPS), đối chiếu với Google FILM và kiểm chứng trên video 120 FPS tự quay thực tế.""",
        )

        # ===================================================================
        # SLIDE 2 — Full Mục lục
        # ===================================================================
        add_section_toc_slide(
            prs,
            active_idx=None,
            slide_num=1,
            notes="""[0:25 – 0:45]
Bài trình bày đi qua 6 phần: bắt đầu từ bài toán và cơ sở lý thuyết, sau đó phân tích 3 kiến trúc ngang tầm tham số, quy trình huấn luyện và pipeline thực tế, trọng tâm là các kết quả thực nghiệm cùng 3 ablation study, video so sánh gốc vs 4× slow-motion và kết luận.""",
        )

        # ===================================================================
        # SLIDE 3 — Section 1 Divider
        # ===================================================================
        add_section_toc_slide(
            prs,
            active_idx=0,
            slide_num=2,
            notes="[0:45 – 0:50] Bước vào Phần 1: Bài toán & Thách thức.",
        )

        # ===================================================================
        # SLIDE 4 — Why Frame Averaging Fails (Native Progressive Diagram)
        # ===================================================================
        s4 = new_hust_slide(prs, "Vì sao không thể chỉ lấy trung bình khung hình?", 3)
        _add_bullet_item(
            s4,
            0.68,
            1.45,
            5.2,
            1.10,
            "Thực tế quay phim: ",
            "Điện thoại phổ thông quay 30 FPS; quay 240 FPS gốc rất kén sáng và nặng bộ nhớ.",
        )
        s4_b2 = _add_bullet_item(
            s4,
            0.68,
            2.80,
            5.2,
            1.20,
            "Lấy trung bình (I₀ + I₁)/2: ",
            "Không mô hình hóa chuyển động — chỉ tạo 2 bóng ma (ghosting) chồng lên nhau.",
        )
        s4_b3 = _add_bullet_item(
            s4,
            0.68,
            4.25,
            5.2,
            1.25,
            "Video Frame Interpolation (VFI): ",
            "Dùng mạng học sâu ước lượng quỹ đạo để sinh khung hình trung gian sắc nét.",
        )

        # Native right-side 2x2 visual diagram (reveals progressively with clicks!)
        # Top row (visible immediately): I_0 and I_1
        _add_node_box(s4, 6.25, 1.35, 3.05, 1.85, "", border=INK_MUTED, bg=GRAY_SOFT, line_pt=1.5)
        _add_circle(s4, 7.05, 2.28, 0.42, fill=BLUE, border=INK)
        _add_textbox(
            s4,
            6.25,
            3.25,
            3.05,
            0.38,
            "I₀: vật thể bên trái",
            size=13.0,
            bold=True,
            color=INK,
            align=PP_ALIGN.CENTER,
        )

        _add_node_box(s4, 9.65, 1.35, 3.05, 1.85, "", border=INK_MUTED, bg=GRAY_SOFT, line_pt=1.5)
        _add_circle(s4, 11.90, 2.28, 0.42, fill=BLUE, border=INK)
        _add_textbox(
            s4,
            9.65,
            3.25,
            3.05,
            0.38,
            "I₁: vật thể bên phải",
            size=13.0,
            bold=True,
            color=INK,
            align=PP_ALIGN.CENTER,
        )

        # Click 1: Naive averaging ghosting box + bullet 2
        s4_g_box = _add_node_box(
            s4, 6.25, 3.92, 3.05, 1.85, "", border=HUST_RED, bg=HUST_RED_SOFT, line_pt=2.0
        )
        s4_g_c1 = _add_circle(s4, 7.05, 4.85, 0.42, fill=RGBColor(0xB8, 0xCE, 0xE6), border=BLUE)
        s4_g_c2 = _add_circle(s4, 8.50, 4.85, 0.42, fill=RGBColor(0xB8, 0xCE, 0xE6), border=BLUE)
        s4_g_lbl = _add_textbox(
            s4,
            6.25,
            5.82,
            3.05,
            0.68,
            "(I₀ + I₁)/2: 2 bóng ma mờ\n(Ghosting)",
            size=12.8,
            bold=True,
            color=HUST_RED,
            align=PP_ALIGN.CENTER,
        )

        # Click 2: True VFI sharp box + bullet 3
        s4_v_box = _add_node_box(
            s4, 9.65, 3.92, 3.05, 1.85, "", border=GREEN, bg=GREEN_SOFT, line_pt=2.0
        )
        s4_v_arr1 = _add_arrow(s4, 10.05, 4.85, 10.65, 4.85, color=GREEN, width_pt=2.0)
        s4_v_c = _add_circle(s4, 11.18, 4.85, 0.42, fill=BLUE, border=INK)
        s4_v_arr2 = _add_arrow(s4, 11.72, 4.85, 12.32, 4.85, color=GREEN, width_pt=2.0)
        s4_v_lbl = _add_textbox(
            s4,
            9.65,
            5.82,
            3.05,
            0.68,
            "VFI (t = 0.5): 1 vật thể\nsắc nét đúng quỹ đạo",
            size=12.8,
            bold=True,
            color=GREEN,
            align=PP_ALIGN.CENTER,
        )

        add_click_appear_steps(
            s4,
            [
                [s4_b2, s4_g_box, s4_g_c1, s4_g_c2, s4_g_lbl],
                [s4_b3, s4_v_box, s4_v_arr1, s4_v_c, s4_v_arr2, s4_v_lbl],
            ],
        )
        _set_notes(
            s4,
            """[0:50 – 1:30]
Muốn quay chậm 4× mượt mà từ video điện thoại 30 FPS, nhiều người từng nghĩ chỉ cần lấy trung bình hai khung hình kề nhau.
[Click 1] Phép cộng trung bình không tạo ra chuyển động mà chỉ sinh 2 bóng ma mờ (ghosting).
[Click 2] VFI dùng mạng học sâu ước lượng quỹ đạo để sinh lại đúng 1 vật thể sắc nét ở giữa.""",
        )

        # ===================================================================
        # SLIDE 5 — 4x Target & 4 Core Challenges
        # ===================================================================
        s5 = new_hust_slide(prs, "Mục tiêu 4× Slow-Motion & Bốn thách thức kỹ thuật", 4)
        _add_picture_fit(s5, d_time, 0.72, 1.12, 11.9, 2.25, tmp_dir)

        s5_c1 = _add_bullet_item(
            s5,
            0.75,
            3.65,
            5.65,
            1.25,
            "Chuyển động lớn & phi tuyến: ",
            "Dịch chuyển 40–80 px/frame kèm tăng tốc và rẽ cong.",
            size=15.5,
        )
        s5_c2 = _add_bullet_item(
            s5,
            6.85,
            3.65,
            5.65,
            1.25,
            "Occlusion & Disocclusion: ",
            "Vùng nền bị che khuất / mới lộ ra dễ gây bóng ma nếu trộn thô.",
            size=15.5,
        )
        s5_c3 = _add_bullet_item(
            s5,
            0.75,
            5.15,
            5.65,
            1.25,
            "PSNR cao nhưng ảnh vẫn mờ: ",
            "Hàm loss thiên về L1/Charbonnier làm mềm chi tiết chuyển động nhanh.",
            size=15.5,
        )
        s5_c4 = _add_bullet_item(
            s5,
            6.85,
            5.15,
            5.65,
            1.25,
            "Giới hạn 12 GB VRAM & video thật: ",
            "Attention toàn ảnh tràn bộ nhớ; video thật gặp cắt cảnh và rung nền tĩnh.",
            size=15.5,
        )
        add_click_appear_steps(s5, [[s5_c1, s5_c2], [s5_c3, s5_c4]])
        _set_notes(
            s5,
            """[1:30 – 2:10]
Toàn bộ các mô hình đều tuân thủ chung một hợp đồng: nhận K khung hình neo (K=2 hoặc K=4) và sinh 3 khung hình tại t = 0.25, 0.50, 0.75, nâng số khung hình từ N lên 4N − 3.
[Click 1–2] Bốn thách thức lớn xuyên suốt đề tài: chuyển động nhanh 40–80 px, vùng che khuất, nghịch lý PSNR cao nhưng mờ chi tiết, và giới hạn phần cứng RTX 4080 12 GB VRAM khi xử lý video quay thật.""",
        )

        # ===================================================================
        # SLIDE 6 — Section 2 Divider
        # ===================================================================
        add_section_toc_slide(
            prs,
            active_idx=1,
            slide_num=5,
            notes="[2:10 – 2:15] Chuyển sang Phần 2: Cơ sở lý thuyết.",
        )

        # ===================================================================
        # SLIDE 7 — Optical Flow & Backward Warping (Native Progressive Algo)
        # ===================================================================
        s7 = new_hust_slide(prs, "Optical Flow, Backward Warping & Occlusion Mask", 6)
        _add_bullet_item(
            s7,
            0.68,
            1.48,
            5.25,
            1.25,
            "Tái sử dụng pixel gốc: ",
            "Thay vì vẽ lại toàn bộ ảnh, mạng dự đoán Optical Flow để kéo trực tiếp pixel sắc nét từ I₀, I₁.",
        )
        s7_b2 = _add_bullet_item(
            s7,
            0.68,
            3.00,
            5.25,
            1.45,
            "Vì sao dùng Backward Warping? ",
            "Không tạo lỗ trống như Forward Splatting và khả vi hoàn toàn qua bilinear interpolation.",
        )
        s7_b3 = _add_bullet_item(
            s7,
            0.68,
            4.72,
            5.25,
            1.35,
            "Occlusion Mask Mₜ ∈ [0, 1]: ",
            "Tự học chọn pixel từ I₀ (Mₜ ≈ 1) hay I₁ (Mₜ ≈ 0) tại các vùng bị che khuất.",
        )

        # Right native step-by-step algorithm flowchart (exact lingine TikZ feel!)
        # Step 0 (visible on open): Input I_0, I_1, t
        _add_node_box(
            s7,
            6.35,
            1.25,
            2.80,
            0.82,
            "Khung đầu vào I₀",
            "Ảnh gốc sắc nét tại t = 0",
            border=BLUE,
            bg=BLUE_SOFT,
            title_size=13.0,
            sub_size=10.5,
        )
        _add_node_box(
            s7,
            9.75,
            1.25,
            2.80,
            0.82,
            "Khung đầu vào I₁",
            "Ảnh gốc sắc nét tại t = 1",
            border=BLUE,
            bg=BLUE_SOFT,
            title_size=13.0,
            sub_size=10.5,
        )

        # Click 1: Optical Flow + Backward Warping -> W_0, W_1
        s7_a1 = _add_arrow(s7, 7.75, 2.09, 8.75, 2.52, color=BLUE)
        s7_a2 = _add_arrow(s7, 11.15, 2.09, 10.15, 2.52, color=BLUE)
        s7_flow = _add_node_box(
            s7,
            6.95,
            2.54,
            5.00,
            0.86,
            "Optical Flow & Backward Warping",
            "Kéo ngược F(t→0), F(t→1) qua bilinear grid (không lỗ trống)",
            border=GREEN,
            bg=GREEN_SOFT,
            title_size=13.0,
            sub_size=10.5,
        )
        s7_a3 = _add_arrow(s7, 8.35, 3.42, 7.75, 3.88, color=GREEN)
        s7_a4 = _add_arrow(s7, 10.55, 3.42, 11.15, 3.88, color=GREEN)
        s7_w0 = _add_node_box(
            s7,
            6.35,
            3.90,
            2.80,
            0.78,
            "W₀ = Warp(I₀, F(t→0))",
            "Khung I₀ đã dời về t",
            border=HUST_GOLD,
            bg=HUST_GOLD_SOFT,
            title_color=INK,
            title_size=12.0,
            sub_size=10.2,
        )
        s7_w1 = _add_node_box(
            s7,
            9.75,
            3.90,
            2.80,
            0.78,
            "W₁ = Warp(I₁, F(t→1))",
            "Khung I₁ đã dời về t",
            border=HUST_GOLD,
            bg=HUST_GOLD_SOFT,
            title_color=INK,
            title_size=12.0,
            sub_size=10.2,
        )

        # Click 2: Occlusion Mask M_t -> Output Î_t
        s7_a5 = _add_arrow(s7, 7.75, 4.70, 8.85, 5.28, color=HUST_RED)
        s7_a6 = _add_arrow(s7, 11.15, 4.70, 10.05, 5.28, color=HUST_RED)
        s7_out = _add_node_box(
            s7,
            6.65,
            5.30,
            5.60,
            1.10,
            "Trộn bằng Occlusion Mask Mₜ ∈ [0, 1]",
            "Îₜ = Mₜ ⊙ W₀ + (1 − Mₜ) ⊙ W₁",
            border=HUST_RED,
            bg=HUST_RED_SOFT,
            title_size=13.5,
            sub_size=12.5,
            line_pt=2.2,
        )

        add_click_appear_steps(
            s7,
            [
                [s7_b2, s7_a1, s7_a2, s7_flow, s7_a3, s7_a4, s7_w0, s7_w1],
                [s7_b3, s7_a5, s7_a6, s7_out],
            ],
        )
        _set_notes(
            s7,
            """[2:15 – 3:00]
Trụ cột thứ nhất là Optical Flow kết hợp Backward Warping.
[Click 1] Sở dĩ không dùng Forward Splatting vì đẩy pixel xuôi dễ để lại lỗ trống (holes) khi vật thể tách nhau ra; ngược lại Backward Warping điền kín 100% ảnh đích và khả vi mượt theo tọa độ, sinh hai ảnh đã căn chỉnh W_0 và W_1.
[Click 2] Cuối cùng Occlusion Mask M_t quyết định chọn pixel từ khung nào tại các vùng bị che khuất.""",
        )

        # ===================================================================
        # SLIDE 8 — Coarse-to-Fine Pyramid (Native Progressive) & Context K=4
        # ===================================================================
        s8 = new_hust_slide(prs, "Coarse-to-Fine Pyramid & Context Window K = 4", 7)
        _add_textbox(
            s8,
            0.72,
            1.05,
            11.8,
            0.42,
            "1. Bắt chuyển động lớn 64 px nhờ ước lượng Coarse-to-Fine (thu nhỏ 1/8 → chỉ còn 8 px)",
            size=16.5,
            bold=True,
            color=BLUE,
        )

        # Native 4-stage pyramid (Stage 1 visible; Click 1 -> 1/4 & 1/2; Click 2 -> 1/1!)
        _add_node_box(
            s8,
            0.75,
            1.65,
            2.45,
            1.55,
            "Tầng 1/8",
            "64 px → 8 px\nBắt hướng tổng thể",
            border=BLUE,
            bg=BLUE_SOFT,
            title_size=15.0,
            sub_size=12.0,
        )
        s8_ar1 = _add_arrow(s8, 3.24, 2.42, 3.82, 2.42, color=INK, width_pt=2.0)
        s8_lb1 = _add_textbox(
            s8, 3.20, 2.02, 0.65, 0.34, "×2", size=11.5, bold=True, color=INK, align=PP_ALIGN.CENTER
        )
        s8_st2 = _add_node_box(
            s8,
            3.86,
            1.65,
            2.45,
            1.55,
            "Tầng 1/4",
            "64 px → 16 px\nCộng residual ΔF",
            border=BLUE,
            bg=BLUE_SOFT,
            title_size=15.0,
            sub_size=12.0,
        )
        s8_ar2 = _add_arrow(s8, 6.35, 2.42, 6.93, 2.42, color=INK, width_pt=2.0)
        s8_lb2 = _add_textbox(
            s8, 6.31, 2.02, 0.65, 0.34, "×2", size=11.5, bold=True, color=INK, align=PP_ALIGN.CENTER
        )
        s8_st3 = _add_node_box(
            s8,
            6.97,
            1.65,
            2.45,
            1.55,
            "Tầng 1/2",
            "64 px → 32 px\nSửa biên vật thể",
            border=GREEN,
            bg=GREEN_SOFT,
            title_size=15.0,
            sub_size=12.0,
        )
        s8_ar3 = _add_arrow(s8, 9.46, 2.42, 10.04, 2.42, color=HUST_RED, width_pt=2.2)
        s8_lb3 = _add_textbox(
            s8,
            9.42,
            2.02,
            0.65,
            0.34,
            "×2",
            size=11.5,
            bold=True,
            color=HUST_RED,
            align=PP_ALIGN.CENTER,
        )
        s8_st4 = _add_node_box(
            s8,
            10.08,
            1.65,
            2.50,
            1.55,
            "Tầng 1/1 (Gốc)",
            "64 px · float32\nĐầy đủ chi tiết biên",
            border=HUST_RED,
            bg=HUST_RED_SOFT,
            title_size=15.0,
            sub_size=12.0,
            line_pt=2.2,
        )

        # Click 3: Context Window K=4
        s8_t2 = _add_textbox(
            s8,
            0.72,
            3.72,
            11.8,
            0.42,
            "2. Bổ sung I₋₁, I₂ (K = 4) để nắm bắt gia tốc & quỹ đạo cong thay vì nối thẳng",
            size=16.5,
            bold=True,
            color=GREEN,
        )
        s8_fig = _add_picture_fit(s8, d_k2k4, 0.72, 4.18, 11.85, 2.52, tmp_dir)

        add_click_appear_steps(
            s8,
            [
                [s8_ar1, s8_lb1, s8_st2, s8_ar2, s8_lb2, s8_st3],
                [s8_ar3, s8_lb3, s8_st4],
                [s8_t2, s8_fig],
            ],
        )
        _set_notes(
            s8,
            """[3:00 – 3:45]
Hai cơ chế tiếp theo giải quyết chuyển động lớn và phi tuyến.
[Click 1–2] Ở tỷ lệ 1/8, dịch chuyển 64 pixel chỉ còn 8 pixel — sau đó phóng đôi ×2 qua tầng 1/4, 1/2 lên 1/1 và chỉ sửa phần residual còn dư.
[Click 3] Phía dưới: với K=2 mô hình buộc phải giả định chuyển động thẳng đều; thêm khung quá khứ I_{-1} và tương lai I_2 giúp suy ra độ cong và gia tốc thực tế.""",
        )

        # ===================================================================
        # SLIDE 9 — Section 3 Divider
        # ===================================================================
        add_section_toc_slide(
            prs,
            active_idx=2,
            slide_num=8,
            notes="[3:45 – 3:50] Chuyển sang Phần 3: Ba kiến trúc ngang tầm tham số.",
        )

        # ===================================================================
        # SLIDE 10 — Capacity-Matched Fair Comparison Matrix
        # ===================================================================
        s10 = new_hust_slide(prs, "Cuộc đua công bằng: Ba kiến trúc ngang tầm (~10–11.35M)", 9)
        _add_textbox(
            s10,
            0.72,
            1.18,
            11.85,
            0.50,
            "Cùng padding bội 64, cùng dữ liệu Adobe240 và ngân sách GPU 12 GB — đặt cạnh mốc ngoài Google FILM:",
            size=15.5,
            color=INK_MUTED,
        )
        _add_booktabs_table(
            s10,
            0.72,
            1.92,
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
        s10_co = _add_callout(
            s10,
            0.72,
            5.48,
            11.85,
            0.85,
            "Câu hỏi trung tâm: Nhỏ hơn 3 lần (~11M vs 34.4M), kiến trúc nào tối ưu cả chất lượng lẫn tốc độ?",
            accent=HUST_RED,
            bg=HUST_RED_SOFT,
            size=15.2,
        )
        add_click_appear_steps(s10, [[s10_co]])
        _set_notes(
            s10,
            """[3:50 – 4:25]
Nhóm tự xây dựng và huấn luyện từ đầu ba đại diện cho ba trường phái khác nhau trong cùng dải 9.99 đến 11.35 triệu tham số: FLAVR không dùng flow, EMA-VFI lai Shifted-Window Transformer, và IFNet ước lượng Optical Flow tường minh đa tỷ lệ. Đồng thời tích hợp mô hình pretrained nổi tiếng Google FILM (34.44 triệu tham số, lớn gấp 3 lần) làm mốc tham chiếu khách quan.""",
        )

        # ===================================================================
        # SLIDE 11 — FLAVR vs EMA-VFI (Clean 2-column, airy!)
        # ===================================================================
        s11 = new_hust_slide(prs, "FLAVR (3D CNN) và EMA-VFI (Hybrid Transformer)", 10)
        # Vertical subtle divider
        vdiv = s11.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(6.62), Inches(1.25), Inches(0.015), Inches(5.35)
        )
        vdiv.shadow.inherit = False
        vdiv.fill.solid()
        vdiv.fill.fore_color.rgb = GRAY_LINE
        vdiv.line.fill.background()

        # Left column: FLAVR
        _add_textbox(
            s11,
            0.68,
            1.22,
            5.6,
            0.48,
            "FLAVR · 9.99M (Flow-free 3D U-Net)",
            size=18.5,
            bold=True,
            color=BLUE,
        )
        _add_bullet_item(
            s11,
            0.68,
            1.88,
            5.65,
            1.15,
            "Cơ chế (2+1)D: ",
            "Tách 3D Conv thành spatial (1×3×3) + temporal (3×1×1) trên tensor 5D.",
            size=15.5,
            bullet_color=BLUE,
        )
        _add_bullet_item(
            s11,
            0.68,
            3.20,
            5.65,
            1.05,
            "Ưu điểm: ",
            "Gọn gàng — 1 lượt forward sinh đồng thời cả 3 khung hình.",
            size=15.5,
            bullet_color=GREEN,
        )
        _add_bullet_item(
            s11,
            0.68,
            4.42,
            5.65,
            1.45,
            "Điểm yếu: ",
            "Không warp pixel → bóng ma khi vượt receptive field; tensor 5D rất nặng VRAM & GMACs.",
            size=15.5,
            bullet_color=HUST_RED,
        )

        # Right column: EMA-VFI + Shifted-window diagram (appears on click 1!)
        s11_eh = _add_textbox(
            s11,
            6.95,
            1.22,
            5.75,
            0.48,
            "EMA-VFI · 10.96M (Hybrid Transformer)",
            size=18.5,
            bold=True,
            color=HUST_RED,
        )
        s11_e1 = _add_bullet_item(
            s11,
            6.95,
            1.85,
            5.75,
            1.15,
            "Cross-Frame Attention: ",
            "Giới hạn trong window 8×8 ở H/8, H/4 → tránh O((HW)²) tràn 12 GB VRAM.",
            size=15.0,
            bullet_color=HUST_RED,
        )
        s11_e2 = _add_bullet_item(
            s11,
            6.95,
            3.05,
            5.75,
            0.95,
            "Ưu / Nhược: ",
            "Giữ cấu trúc cạnh tốt hơn FLAVR, nhưng độ trễ 720p vẫn cao (640 ms).",
            size=15.0,
            bullet_color=HUST_RED,
        )
        s11_efig = _add_picture_fit(s11, d_win, 6.95, 4.12, 5.75, 2.50, tmp_dir)
        add_click_appear_steps(s11, [[vdiv, s11_eh, s11_e1, s11_e2, s11_efig]])

        _set_notes(
            s11,
            """[4:25 – 5:10]
Bên trái là FLAVR: gọn nhất về kiến trúc và 1 lượt forward ra luôn 3 khung hình, nhưng không có bước warp pixel nên chuyển động vượt receptive field sẽ sinh bóng ma, đồng thời tensor 5D ngốn bộ nhớ nhất.
[Click 1] Bên phải là EMA-VFI: dùng Cross-Frame Attention kết hợp 3 tầng flow. Để không tràn 12 GB VRAM, Attention chỉ tính trong cửa sổ 8×8 dịch 4 pixel ở H/8 và H/4, đổi lại chi phí điều phối cửa sổ đẩy latency lên 640 ms.""",
        )

        # ===================================================================
        # SLIDE 12 — IFNet Architecture (Native Progressive Model Build!)
        # ===================================================================
        s12 = new_hust_slide(prs, "IFNet · 11.35M: Multiscale Optical Flow + Refinement U-Net", 11)

        # Step 0 (visible on open): Input Anchors K = 4
        _add_node_box(
            s12,
            0.68,
            1.95,
            1.85,
            1.28,
            "Anchors K = 4",
            "[I₋₁, I₀, I₁, I₂], t",
            border=INK_MUTED,
            bg=GRAY_SOFT,
            title_color=INK,
            title_size=13.0,
            sub_size=11.0,
        )

        # Click 1: 4-Scale Coarse-to-Fine Flow Branch + Bullet 1
        s12_ar_in1 = _add_arrow(s12, 2.55, 2.35, 3.05, 1.80, color=GREEN, width_pt=2.0)
        s12_f1 = _add_node_box(
            s12,
            3.08,
            1.28,
            1.35,
            1.02,
            "Flow 1/8",
            "(float32)",
            border=GREEN,
            bg=GREEN_SOFT,
            title_size=12.5,
            sub_size=10.2,
        )
        s12_af1 = _add_arrow(s12, 4.45, 1.79, 4.74, 1.79, color=GREEN, width_pt=1.8)
        s12_f2 = _add_node_box(
            s12,
            4.77,
            1.28,
            1.35,
            1.02,
            "Flow 1/4",
            "(float32)",
            border=GREEN,
            bg=GREEN_SOFT,
            title_size=12.5,
            sub_size=10.2,
        )
        s12_af2 = _add_arrow(s12, 6.14, 1.79, 6.43, 1.79, color=GREEN, width_pt=1.8)
        s12_f3 = _add_node_box(
            s12,
            6.46,
            1.28,
            1.35,
            1.02,
            "Flow 1/2",
            "(float32)",
            border=GREEN,
            bg=GREEN_SOFT,
            title_size=12.5,
            sub_size=10.2,
        )
        s12_af3 = _add_arrow(s12, 7.83, 1.79, 8.12, 1.79, color=GREEN, width_pt=1.8)
        s12_f4 = _add_node_box(
            s12,
            8.15,
            1.28,
            1.35,
            1.02,
            "Flow 1/1",
            "(float32)",
            border=GREEN,
            bg=GREEN_SOFT,
            title_size=12.5,
            sub_size=10.2,
        )
        s12_b1 = _add_bullet_item(
            s12,
            0.72,
            4.82,
            5.65,
            1.55,
            "Tách biệt Context Encoder & Flow: ",
            "Nhánh flow chỉ nhận RGB và cộng dồn ở float32 qua 4 tỷ lệ (1/8 → 1/1), tránh nhiễu đặc trưng CNN thô.",
            size=14.8,
            bullet_color=GREEN,
        )

        # Click 2: Context Encoder + Backward Warping + Bullet 2
        s12_ar_in2 = _add_arrow(s12, 2.55, 2.82, 3.05, 3.25, color=BLUE, width_pt=2.0)
        s12_ctx = _add_node_box(
            s12,
            3.08,
            2.76,
            2.95,
            1.06,
            "Context Encoder (tách riêng)",
            "Trích feature 4 mức [H .. H/8]",
            border=BLUE,
            bg=BLUE_SOFT,
            title_size=12.5,
            sub_size=10.5,
        )
        s12_acw = _add_arrow(s12, 6.05, 3.29, 6.50, 3.29, color=BLUE, width_pt=2.0)
        s12_afw = _add_arrow(s12, 8.82, 2.32, 8.82, 2.74, color=GREEN, width_pt=2.0)
        s12_warp = _add_node_box(
            s12,
            6.53,
            2.76,
            2.97,
            1.06,
            "Backward Warping",
            "Warp ảnh + feature K = 4 về t",
            border=HUST_GOLD,
            bg=HUST_GOLD_SOFT,
            title_color=INK,
            title_size=12.5,
            sub_size=10.5,
        )
        s12_b2 = _add_bullet_item(
            s12,
            6.78,
            4.82,
            5.88,
            1.55,
            "Ngoại suy K = 4 an toàn số học: ",
            "F(t→−1) = 2·F(t→0) − F(t→1) và F(t→2) = 2·F(t→1) − F(t→0) — không chia cho t, tránh bùng nổ gần biên.",
            size=14.8,
            bullet_color=HUST_RED,
        )

        # Click 3: Refinement U-Net + Output Equation
        s12_ar_fref = _add_arrow(s12, 9.52, 1.79, 10.08, 2.28, color=INK, width_pt=2.0)
        s12_ar_wref = _add_arrow(s12, 9.52, 3.29, 10.08, 2.86, color=INK, width_pt=2.0)
        s12_ref = _add_node_box(
            s12,
            10.10,
            1.72,
            2.52,
            1.68,
            "Refinement U-Net\n(4 mức)",
            "ΔM, ΔRGB, gate\n⇒ Îₜ",
            border=HUST_RED,
            bg=HUST_RED_SOFT,
            title_size=13.5,
            sub_size=11.5,
            line_pt=2.2,
        )
        s12_eq = _add_textbox(
            s12,
            0.72,
            4.08,
            11.90,
            0.46,
            "Đầu ra:  Îₜ = M ⊙ W₀ + (1 − M) ⊙ W₁ + σ(gate) ⊙ ΔRGB",
            size=15.0,
            bold=True,
            color=HUST_RED,
            align=PP_ALIGN.CENTER,
        )

        add_click_appear_steps(
            s12,
            [
                [s12_ar_in1, s12_f1, s12_af1, s12_f2, s12_af2, s12_f3, s12_af3, s12_f4, s12_b1],
                [s12_ar_in2, s12_ctx, s12_acw, s12_afw, s12_warp, s12_b2],
                [s12_ar_fref, s12_ar_wref, s12_ref, s12_eq],
            ],
        )
        _set_notes(
            s12,
            """[5:10 – 5:55]
IFNet nhận 4 khung neo K=4 và thời điểm t.
[Click 1] Nhánh trên là 4 khối ước lượng Optical Flow từ 1/8 lên 1/1 ở float32, tách riêng khỏi Context Encoder để tránh nhiễu đặc trưng CNN thô.
[Click 2] Nhánh dưới trích đặc trưng 4 mức rồi kéo ngược ảnh và feature về t, dùng công thức ngoại suy K=4 an toàn số học không chia cho t.
[Click 3] Cuối cùng Refinement U-Net 4 mức dự đoán mặt nạ M và phần dư ΔRGB để tổng hợp khung hình Î_t sắc nét.""",
        )

        # ===================================================================
        # SLIDE 13 — Section 4 Divider
        # ===================================================================
        add_section_toc_slide(
            prs,
            active_idx=3,
            slide_num=12,
            notes="[5:55 – 6:00] Chuyển sang Phần 4: Huấn luyện & Pipeline thực tế.",
        )

        # ===================================================================
        # SLIDE 14 — Training Strategy + Real 30 FPS Story + Convergence
        # ===================================================================
        s14 = new_hust_slide(prs, "Dữ liệu Adobe240, Multi-Stride Training & Hội tụ", 13)
        _add_bullet_item(
            s14,
            0.65,
            1.25,
            5.55,
            1.05,
            "Chống data leakage: ",
            "133 clip Adobe240 tách độc lập theo thư mục clip (93 train / 20 val / 20 test).",
            size=14.8,
        )
        s14_t2 = _add_bullet_item(
            s14,
            0.65,
            2.38,
            5.55,
            1.18,
            "Sự cố 30 FPS (+12 dB): ",
            "Đợt đầu đọc nhầm bản 30 FPS kẹt ở 23 dB; sửa sang 240 FPS gốc bật lên 36 dB.",
            size=14.8,
            bullet_color=HUST_RED,
        )
        s14_t3 = _add_bullet_item(
            s14,
            0.65,
            3.65,
            5.55,
            1.22,
            "Multi-Stride (4, 8, 12, 16): ",
            "Học đồng thời 60/30/20/15 FPS, crop 384×384, mixed precision bfloat16, effective batch = 8.",
            size=14.8,
            bullet_color=BLUE,
        )
        s14_t4 = _add_bullet_item(
            s14,
            0.65,
            4.98,
            5.55,
            1.25,
            "Composite Loss (float32): ",
            "1.0·Charbonnier + 0.5·Laplacian + 0.12·VGG LPIPS (+ tùy chọn VGG Style Loss).",
            size=14.8,
            bullet_color=GREEN,
        )
        _add_picture_fit(s14, REPORT_IMG / "training_curves.png", 6.38, 1.35, 6.45, 4.70, tmp_dir)
        _add_textbox(
            s14,
            6.45,
            6.12,
            6.30,
            0.55,
            "15 epoch trên RTX 4080: IFNet K=4 đạt Val tốt nhất 36.42 dB (4.0 giờ)",
            size=12.5,
            bold=True,
            color=GREEN,
            align=PP_ALIGN.CENTER,
        )
        add_click_appear_steps(s14, [[s14_t2], [s14_t3, s14_t4]])
        _set_notes(
            s14,
            """[6:00 – 6:50]
Bộ dữ liệu 133 clip Adobe240 được tách rạch ròi theo từng clip (93/20/20) để không lọt khung hình kề nhau sang tập test.
[Click 1] Đợt chạy đầu nhóm từng vấp một lỗi rất thực tế: giải nén nhầm nhánh 30 FPS khiến PSNR kẹt quanh 23 dB; sửa sang luồng 240 FPS gốc bật lên 36 dB.
[Click 2] Multi-Stride Training (4, 8, 12, 16), crop 384×384, mixed precision bfloat16 và Composite Loss; đồ thị bên phải cho thấy cả 4 mô hình hội tụ êm sau 15 epoch, dẫn đầu là IFNet K=4 ở 36.42 dB.""",
        )

        # ===================================================================
        # SLIDE 15 — Real-World Inference Pipeline (Native 5-Stage Progressive)
        # ===================================================================
        s15 = new_hust_slide(prs, "Pipeline Inference cho Video Thực tế (1080p / 4K)", 14)

        # Native 5-stage horizontal pipeline (Stage 1 visible; Click 1 -> 2&3; Click 2 -> 4&5)
        bw, bh, gap, py = 2.08, 1.72, 0.39, 1.48
        px0 = 0.68
        _add_node_box(
            s15,
            px0,
            py,
            bw,
            bh,
            "1. FFmpeg Stream",
            "Sliding buffer\nRAM hằng số",
            border=BLUE,
            bg=BLUE_SOFT,
            title_size=13.0,
            sub_size=11.0,
        )

        # Click 1: Stages 2 & 3 + top 2 bullets
        s15_a1 = _add_arrow(s15, px0 + bw + 0.04, py + bh / 2, px0 + bw + gap - 0.04, py + bh / 2)
        s15_s2 = _add_node_box(
            s15,
            px0 + (bw + gap),
            py,
            bw,
            bh,
            "2. Scene-Cut Guard",
            "0.5 MAD + 0.5 EMD\nChặn ghost cắt cảnh",
            border=HUST_RED,
            bg=HUST_RED_SOFT,
            title_size=13.0,
            sub_size=11.0,
        )
        s15_a2 = _add_arrow(
            s15,
            px0 + 2 * bw + gap + 0.04,
            py + bh / 2,
            px0 + 2 * bw + 2 * gap - 0.04,
            py + bh / 2,
        )
        s15_s3 = _add_node_box(
            s15,
            px0 + 2 * (bw + gap),
            py,
            bw,
            bh,
            "3. Spatial Tiling",
            "Raised-Cosine 768 px\nPadding bội 64",
            border=GREEN,
            bg=GREEN_SOFT,
            title_size=13.0,
            sub_size=11.0,
        )
        s15_p1 = _add_bullet_item(
            s15,
            0.72,
            3.72,
            5.75,
            1.30,
            "Streaming I/O & Spatial Tiling: ",
            "Sliding buffer RAM hằng số + chia tile 768 px bằng trọng số raised-cosine không lộ đường nối.",
            size=15.0,
            bullet_color=BLUE,
        )
        s15_p2 = _add_bullet_item(
            s15,
            6.78,
            3.72,
            5.85,
            1.30,
            "Scene-Cut Guard: ",
            "0.5·MAD + 0.5·EMD phát hiện cắt cảnh đột ngột (0.274 vs nền 0.02–0.05) để chặn bóng ma.",
            size=15.0,
            bullet_color=HUST_RED,
        )

        # Click 2: Stages 4 & 5 + bottom bullet
        s15_a3 = _add_arrow(
            s15,
            px0 + 3 * bw + 2 * gap + 0.04,
            py + bh / 2,
            px0 + 3 * bw + 3 * gap - 0.04,
            py + bh / 2,
        )
        s15_s4 = _add_node_box(
            s15,
            px0 + 3 * (bw + gap),
            py,
            bw,
            bh,
            "4. Anti-Bleed Gate",
            "Shadow-aware\nKhóa nền tĩnh",
            border=HUST_RED,
            bg=HUST_RED_SOFT,
            title_size=13.0,
            sub_size=11.0,
        )
        s15_a4 = _add_arrow(
            s15,
            px0 + 4 * bw + 3 * gap + 0.04,
            py + bh / 2,
            px0 + 4 * bw + 4 * gap - 0.04,
            py + bh / 2,
        )
        s15_s5 = _add_node_box(
            s15,
            px0 + 4 * (bw + gap),
            py,
            bw,
            bh,
            "5. H.264 + Audio",
            "yuv420p\nAudio chậm 0.25×",
            border=PURPLE,
            bg=PURPLE_SOFT,
            title_size=13.0,
            sub_size=11.0,
        )
        s15_p3 = _add_bullet_item(
            s15,
            0.72,
            5.22,
            11.9,
            1.20,
            "Shadow-Aware Static-Background Anti-Bleed Gate: ",
            "Khóa sắc nét vùng nền tĩnh (như bàn phím cơ) chịu được bóng đổ bàn tay mà không làm giật vật thể chuyển động.",
            size=15.0,
            bullet_color=GREEN,
        )

        add_click_appear_steps(
            s15,
            [
                [s15_a1, s15_s2, s15_a2, s15_s3, s15_p1, s15_p2],
                [s15_a3, s15_s4, s15_a4, s15_s5, s15_p3],
            ],
        )
        _set_notes(
            s15,
            """[6:50 – 7:30]
Để chạy video thực tế độ phân giải cao trong 12 GB VRAM, pipeline bắt đầu bằng đọc streaming FFmpeg với RAM hằng số.
[Click 1] Tiếp theo là Scene-Cut Guard chặn bóng ma tại vết cắt cảnh và Spatial Tiling 768 px bằng trọng số raised-cosine.
[Click 2] Cuối cùng là Anti-Bleed Gate khóa sắc nét nền tĩnh trước khi xuất H.264 kèm audio chậm 0.25×.""",
        )

        # ===================================================================
        # SLIDE 16 — Section 5 Divider
        # ===================================================================
        add_section_toc_slide(
            prs,
            active_idx=4,
            slide_num=15,
            notes="[7:30 – 7:35] Chuyển sang Phần 5: Thực nghiệm & Ablation Study.",
        )

        # ===================================================================
        # SLIDE 17 — Main Benchmark (20 Unseen Clips, Strides 4 / 8 / 12)
        # ===================================================================
        s17 = new_hust_slide(prs, "Kết quả chính trên 20 Unseen Clips (Stride 4 / 8 / 12)", 16)
        _add_booktabs_table(
            s17,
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
            s17, REPORT_IMG / "motion_stride_degradation.png", 0.72, 3.56, 7.65, 3.20, tmp_dir
        )
        s17_co = _add_callout(
            s17,
            8.55,
            3.95,
            4.10,
            2.45,
            "IFNet (K = 4) dẫn đầu PSNR cả 3 stride:\n\n• 30.04 dB ở Stride 8\n• +2.24 dB trên FLAVR\n• +0.85 dB trên FILM 34.4M\n• Tuy nhiên FILM giữ LPIPS tốt nhất",
            accent=HUST_RED,
            bg=HUST_RED_SOFT,
            size=13.5,
            align=PP_ALIGN.LEFT,
        )
        add_click_appear_steps(s17, [[s17_co]])
        _set_notes(
            s17,
            """[7:35 – 8:25]
Giao thức đánh giá lấy đều 10 cửa sổ trên từng clip trong đủ 20 clip test (600 khung hình/stride) để tránh lệch mẫu.
IFNet K=4 dẫn đầu tuyệt đối nhóm tự huấn luyện (30.04 dB ở Stride 8, hơn FLAVR và EMA-VFI trên 2.2 dB) và vượt cả Google FILM ở PSNR, SSIM lẫn Flicker. Ở chiều ngược lại, FLAVR tăng LPIPS hơn gấp đôi lên 0.2340 ở Stride 12 vì không có warping; còn FILM vẫn giữ LPIPS tốt nhất (0.1142).""",
        )

        # ===================================================================
        # SLIDE 18 — 720p HD Pareto Frontier (Big Visual + 3 Punchy Stats)
        # ===================================================================
        s18 = new_hust_slide(prs, "Biên Pareto 720p HD: Ít tham số không đồng nghĩa chạy nhanh", 17)
        _add_picture_fit(
            s18, REPORT_IMG / "quality_vs_latency_720p.png", 0.75, 1.05, 11.85, 4.45, tmp_dir
        )

        s18_k1 = _add_callout(
            s18,
            0.72,
            5.62,
            3.78,
            1.12,
            "FLAVR (9.99M — nhẹ param nhất)\n2,979 GMACs · 5.89 GB VRAM!",
            accent=HUST_RED,
            bg=HUST_RED_SOFT,
            size=13.2,
        )
        s18_k2 = _add_callout(
            s18,
            4.78,
            5.62,
            3.78,
            1.12,
            "IFNet K = 4 (Đỉnh Pareto)\n13.0 FPS (2.4× FILM) · 2.69 GB",
            accent=GREEN,
            bg=GREEN_SOFT,
            size=13.2,
        )
        s18_k3 = _add_callout(
            s18,
            8.84,
            5.62,
            3.78,
            1.12,
            "IFNet K = 2 (Nhanh nhất)\n16.4 FPS · 2.35 GB VRAM",
            accent=BLUE,
            bg=BLUE_SOFT,
            size=13.2,
        )
        add_click_appear_steps(s18, [[s18_k1], [s18_k2, s18_k3]])
        _set_notes(
            s18,
            """[8:25 – 9:05]
Đo phần cứng ở 720p HD trên RTX 4080 lộ ra một phát hiện rất thú vị: FLAVR ít tham số nhất (9.99M) nhưng tensor 5D đẩy chi phí lên gần 3,000 GMACs và 5.89 GB VRAM!
Ngược lại, họ IFNet thống trị hoàn toàn biên Pareto: bản K=4 đạt 13.0 FPS — nhanh gấp 2.4 lần FILM và 1.7 lần FLAVR với chỉ 2.69 GB VRAM, còn bản K=2 đạt tới 16.4 FPS.""",
        )

        # ===================================================================
        # SLIDE 19 — EMBEDDED VIDEO 1: Truck IFNet + HSV Optical Flow
        # ===================================================================
        s19 = new_hust_slide(
            prs,
            "Trực quan hóa chuyển động: IFNet 4× & HSV Optical Flow",
            18,
            subtitle="Video nhúng: Cảnh xe bán tải 720p (chuyển động cứng) — IFNet 22.88 dB vs FILM 16.35 dB",
        )
        _add_movie_fit(
            s19, DEMO_DIR / "demo1_truck_ifnet_and_flow.mp4", posters["v1"], 0.65, 1.55, 12.0, 4.25
        )
        _add_textbox(
            s19,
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
            s19,
            """[9:05 – 9:35]
[Bấm phát video ngay trên slide (~6 giây)]
Đây là kết quả thực tế của IFNet trên cảnh xe bán tải 720p đặt cạnh bản đồ HSV Optical Flow. Trường flow tách bạch và bám sát thân xe chuyển động, giúp IFNet đạt 22.88 dB trên vùng phóng đại — bỏ xa FILM 16.35 dB.""",
        )

        # ===================================================================
        # SLIDE 20 — Ablation 1 + EMBEDDED VIDEO 2: Cyclist VGG Style FT
        # ===================================================================
        s20 = new_hust_slide(
            prs,
            "Ablation 1: VGG-16 Gram Style Loss & Perception–Distortion",
            19,
            subtitle="Video nhúng: IFNet Base vs IFNet + Style FT (3 epoch / 44 phút) vs Pretrained FILM",
        )
        _add_movie_fit(
            s20,
            DEMO_DIR / "demo2_cyclist_style_ablation.mp4",
            posters["v2"],
            0.58,
            1.48,
            12.15,
            2.75,
        )

        _add_booktabs_table(
            s20,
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
            s20,
            8.08,
            4.55,
            4.58,
            1.95,
            "Giữ nguyên 93 clip Adobe240:\nChỉ 3 epoch Style FT làm sắc tay lái & nếp áo gần sát FILM.\n\nLPIPS cải thiện · PSNR −0.52 dB (vẫn > FILM 29.19 dB)!",
            accent=HUST_RED,
            bg=HUST_RED_SOFT,
            size=13.0,
            align=PP_ALIGN.LEFT,
        )
        _set_notes(
            s20,
            """[9:35 – 10:20]
[Bấm phát video so sánh 3 khung hình cạnh nhau]
Khi soi cảnh người đi xe đạp tốc độ cao, dù IFNet có PSNR cao hơn FILM nhưng tay lái và nếp áo lại hơi mềm. Để kiểm chứng nguyên nhân, nhóm giữ nguyên 93 clip Adobe240 cũ và chỉ fine-tune thêm 3 epoch với VGG-16 Gram Style Loss (λ=40).
Như thấy trên video, độ nét bật lên gần sát FILM, LPIPS cải thiện ở Stride 8 & 12, đổi lại PSNR giảm nhẹ 0.52 dB — minh chứng thực nghiệm rõ ràng cho Perception–Distortion Tradeoff.""",
        )

        # ===================================================================
        # SLIDE 21 — Ablation 2: Context Window K=2 vs K=4
        # ===================================================================
        s21 = new_hust_slide(prs, "Ablation 2: Context Window K = 2 vs K = 4 trên IFNet", 20)
        s21_a1 = _add_callout(
            s21,
            0.70,
            1.15,
            3.78,
            1.25,
            "+3.6% Params\n10.96M → 11.35M (+339 MB VRAM)",
            accent=BLUE,
            bg=BLUE_SOFT,
            size=14.0,
        )
        s21_a2 = _add_callout(
            s21,
            4.78,
            1.15,
            3.78,
            1.25,
            "+1.41 dB ở Stride 8\nClip khó nhất tăng +2.6 đến +3.0 dB!",
            accent=GREEN,
            bg=GREEN_SOFT,
            size=14.0,
        )
        s21_a3 = _add_callout(
            s21,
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
            s21, REPORT_IMG / "per_clip_psnr_20clips.png", 0.70, 2.55, 11.95, 4.18, tmp_dir
        )
        add_click_appear_steps(s21, [[s21_a1], [s21_a2], [s21_a3]])
        _set_notes(
            s21,
            """[10:20 – 10:55]
Huấn luyện đối chứng IFNet K=2 cho thấy chỉ tăng 3.6% tham số lên K=4 mang lại mức tăng vọt +1.41 dB ở Stride 8, và trên các clip hành động khó nhất bên trái đồ thị tăng từ +2.6 đến hơn +3.0 dB.
Quan trọng nhất: ngay cả K=2 đã vượt FLAVR và EMA-VFI chạy K=4, nhưng chính K=4 là bước ngoặt giúp IFNet vượt Google FILM.""",
        )

        # ===================================================================
        # SLIDE 22 — Out-of-Domain 120 FPS Proof + EMBEDDED VIDEO 3
        # ===================================================================
        s22 = new_hust_slide(
            prs,
            "Kiểm thử Out-of-Domain: Video tự quay 120 FPS (Giải Rubik)",
            21,
            subtitle="Video nhúng: Tự quay iPhone 120 FPS → bỏ 75% khung xuống 30 FPS → chấm trực tiếp 405 khung Ground Truth",
        )
        _add_movie_fit(
            s22, DEMO_DIR / "demo5_rubiks120_ifnet_vs_gt.mp4", posters["v3"], 0.65, 1.42, 12.0, 3.45
        )

        _add_booktabs_table(
            s22,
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
            s22,
            7.48,
            5.05,
            5.20,
            0.85,
            "Anti-Bleed Gate (+0.57 dB): ",
            "Khóa sắc nét bàn phím cơ; đạt SSIM 0.9083 cao nhất cả 7 mô hình (vượt FILM).",
            size=12.8,
            bullet_color=GREEN,
        )
        _add_bullet_item(
            s22,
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
            s22,
            """[10:55 – 11:35]
[Bấm phát video 120 FPS GT vs IFNet ngay trên slide]
Để kiểm tra khách quan ngoài miền Adobe240, nhóm tự quay video giải Rubik 120 FPS gốc bằng iPhone 11 Pro, chủ động cắt bỏ 75% khung hình xuống 30 FPS rồi nội suy ngược và chấm thẳng với 405 khung hình thật của camera.
Bật Anti-Bleed Gate tăng thẳng +0.57 dB PSNR và đẩy SSIM lên 0.9083 cao nhất toàn bộ 7 cấu hình. Đồng thời nhóm ghi nhận trung thực FILM nhỉnh +0.54 dB PSNR trên bối cảnh trong nhà mới nhờ 51K cảnh Vimeo-90K.""",
        )

        # ===================================================================
        # SLIDE 23 — Side-by-Side Embedded Video Demo: Original vs 4x Slow-Mo
        # ===================================================================
        s23 = new_hust_slide(
            prs,
            "Demo Video: Đầu vào 30 FPS vs Kết quả 4× Slow-Motion",
            22,
            subtitle="So sánh trực tiếp video gốc 30 FPS (1.5 giây) và video nội suy bởi IFNet K = 4 (5.9 giây · 4N − 3 khung)",
        )
        _add_textbox(
            s23,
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
            s23,
            DEMO_DIR / "inputs/demo1_truck_rigid_30fps.mp4",
            posters["orig"],
            0.68,
            1.88,
            5.80,
            3.35,
        )
        _add_textbox(
            s23,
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
            s23,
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
            s23,
            DEMO_DIR / "per_model/demo1_ifnet.mp4",
            posters["slow4x"],
            6.85,
            1.88,
            5.80,
            3.35,
        )
        _add_textbox(
            s23,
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
            s23,
            """[10:05 – 10:30]
[Bấm phát video bên trái (1.5 giây) trước, sau đó bấm phát video bên phải (5.9 giây)]
Để trực quan nhất hiệu quả cuối cùng của hệ thống, bên trái là đoạn video gốc 720p ở tốc độ 30 FPS chỉ dài 1.5 giây với 45 khung hình.
Bên phải là kết quả 4× Slow-Motion do chính mô hình IFNet (K=4) nội suy sinh thêm 132 khung trung gian thành 177 khung hình (5.9 giây), giữ chuyển động trơn mượt và sắc nét hoàn toàn không bóng ma.""",
        )

        # ===================================================================
        # SLIDE 24 — Conclusions, Honest Limitations & Future Work
        # ===================================================================
        s24 = new_hust_slide(prs, "Kết luận, Hạn chế & Hướng phát triển", 23)
        vdiv2 = s24.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(6.62), Inches(1.25), Inches(0.015), Inches(5.35)
        )
        vdiv2.shadow.inherit = False
        vdiv2.fill.solid()
        vdiv2.fill.fore_color.rgb = GRAY_LINE
        vdiv2.line.fill.background()

        _add_textbox(
            s24, 0.68, 1.20, 5.7, 0.45, "Đóng góp chính", size=19.0, bold=True, color=GREEN
        )
        _add_bullet_item(
            s24,
            0.68,
            1.80,
            5.7,
            1.15,
            "IFNet (K = 4) dẫn đầu Pareto: ",
            "30.04 dB (Stride 8), 13.0 FPS ở 720p (nhanh 2.4× FILM), 2.69 GB VRAM.",
            size=15.0,
            bullet_color=GREEN,
        )
        _add_bullet_item(
            s24,
            0.68,
            3.05,
            5.7,
            1.25,
            "3 Ablation định lượng rõ ràng: ",
            "K=4 (+1.41 dB, vượt FILM), Style FT (Perception–Distortion), và 120 FPS OOD (+0.57 dB Gate).",
            size=15.0,
            bullet_color=GREEN,
        )
        _add_bullet_item(
            s24,
            0.68,
            4.45,
            5.7,
            1.15,
            "Pipeline hoàn chỉnh: ",
            "Streaming FFmpeg, Raised-Cosine Tiling, Scene-Cut Guard và Gradio Studio.",
            size=15.0,
            bullet_color=GREEN,
        )

        s24_h1 = _add_textbox(
            s24, 6.95, 1.20, 5.7, 0.45, "Hạn chế trung thực", size=19.0, bold=True, color=HUST_RED
        )
        s24_l1 = _add_bullet_item(
            s24,
            6.95,
            1.78,
            5.7,
            0.95,
            "Quy mô dữ liệu: ",
            "93 clip Adobe240 nhỏ hơn nhiều so với 51K cảnh Vimeo-90K.",
            size=14.5,
            bullet_color=HUST_RED,
        )
        s24_l2 = _add_bullet_item(
            s24,
            6.95,
            2.78,
            5.7,
            1.00,
            "Ca biên khó: ",
            "Vật thể cực mảnh ở Stride 12 và ngưỡng Scene-Cut cố định nhạy ánh sáng.",
            size=14.5,
            bullet_color=HUST_RED,
        )

        s24_h2 = _add_textbox(
            s24, 6.95, 4.02, 5.7, 0.45, "Hướng phát triển", size=19.0, bold=True, color=BLUE
        )
        s24_f1 = _add_bullet_item(
            s24,
            6.95,
            4.58,
            5.7,
            0.72,
            "Pretrain Vimeo-90K + Style Loss ",
            "để xóa khoảng cách OOD & LPIPS.",
            size=14.5,
            bullet_color=BLUE,
        )
        s24_f2 = _add_bullet_item(
            s24,
            6.95,
            5.30,
            5.7,
            0.72,
            "Flow pyramid 5 mức (1/16) & TensorRT fp16 ",
            "đạt real-time >30 FPS.",
            size=14.5,
            bullet_color=BLUE,
        )
        s24_f3 = _add_bullet_item(
            s24,
            6.95,
            6.02,
            5.7,
            0.72,
            "Scene-Cut classifier nhẹ ",
            "xử lý tốt cả fade và dissolve.",
            size=14.5,
            bullet_color=BLUE,
        )
        add_click_appear_steps(s24, [[s24_h1, s24_l1, s24_l2], [s24_h2, s24_f1, s24_f2, s24_f3]])

        _set_notes(
            s24,
            """Tóm lại 3 đóng góp cốt lõi, nhìn nhận thẳng thắn 2 hạn chế chính về độ đa dạng dữ liệu và ca biên Stride 12, cùng 3 hướng mở rộng khả thi sau học phần: pretrain Vimeo-90K, mở rộng tháp flow 5 mức kết hợp TensorRT FP16 đạt >30 FPS real-time.""",
        )

        # ===================================================================
        # SLIDE 25 — Official HUST Thank-You / Q&A Closing (bg-169-5.png)
        # ===================================================================
        s25 = prs.slides.add_slide(prs.slide_layouts[6])
        _apply_bg_image(s25, ASSETS / "bg-169-5.png")
        _add_textbox(
            s25,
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
            s25,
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
            s25,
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
            s25, "Cảm ơn Thầy Thân Quang Khoát và Hội đồng đã lắng nghe! Mời Thầy đặt câu hỏi ạ."
        )

        OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
        prs.save(str(OUT_PPTX))
        print(
            f"Saved {OUT_PPTX} ({OUT_PPTX.stat().st_size / (1024 * 1024):.2f} MB, {len(prs.slides)} slides)"
        )


if __name__ == "__main__":
    build_deck()
