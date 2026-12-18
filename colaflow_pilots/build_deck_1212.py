"""Build the 11 Dec weekly report from the 04 Dec deck (same master, layouts, colors, table and card styles).

Usage: python build_deck.py <template.pptx> <report_1212.json> <out.pptx>
Every number comes from report_1212.json (colaflow_pilots/report_1212.py). Missing results show as "–".
"""
import copy
import json
import os
import re
import sys

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

TEMPLATE, DATA, OUT = sys.argv[1:4]
D = json.load(open(DATA))
DARK, GRAY, TEAL, LIGHT, HL, ORANGE, GRID = "1F2A33", "4A5568", "1485A4", "F2F6F8", "DDEFF4", "C55A11", "D9DEE3"
SLATE, PALE = "6B7785", "B8C1CA"
DASH = "–"

prs = Presentation(TEMPLATE)
T = list(prs.slides)
LAYOUT = T[1].slide_layout


# ------------------------------------------------------------------ helpers
def find(slide, name):
    for sh in slide.shapes:
        if sh.name == name:
            return sh
    raise KeyError(name)


def clone(src, dst, x=None, y=None, w=None, h=None, name=None):
    el = copy.deepcopy(src._element)
    tree = dst.shapes._spTree
    ext = tree.find(qn("p:extLst"))
    if ext is not None:
        ext.addprevious(el)
    else:
        tree.append(el)
    ids = [int(v) for v in tree.xpath(".//p:cNvPr/@id")]
    el.xpath("./*[1]/p:cNvPr")[0].set("id", str(max(ids) + 1))
    sh = [x for x in dst.shapes if x._element is el][0]
    if x is not None:
        sh.left = Inches(x)
    if y is not None:
        sh.top = Inches(y)
    if w is not None:
        sh.width = Inches(w)
    if h is not None:
        sh.height = Inches(h)
    if name:
        sh._element.xpath("./*[1]/p:cNvPr")[0].set("name", name)
    return sh


def runs_of(text):
    """'x_{k+1}' -> subscript run, '^{2}' -> superscript run, '**b**' -> bold run."""
    out = []
    for tok in re.split(r"(_\{[^}]*\}|\^\{[^}]*\}|\*\*[^*]*\*\*)", text):
        if not tok:
            continue
        if tok.startswith("_{"):
            out.append((tok[2:-1], {"base": -25000}))
        elif tok.startswith("^{"):
            out.append((tok[2:-1], {"base": 30000}))
        elif tok.startswith("**"):
            out.append((tok[2:-2], {"b": True}))
        else:
            out.append((tok, {}))
    return out


def set_text(shape, paras, size=None, color=None, bold=None, italic=None, align=None, space_after=None):
    """paras: list of paragraphs; a paragraph is a str (markup allowed) or a list of (str, style) segments,
    style keys: size, color, bold. The first paragraph / run of the shape gives pPr and rPr."""
    txb = shape.text_frame._txBody
    ps = txb.findall(qn("a:p"))
    p0 = ps[0]
    r0 = p0.find(qn("a:r"))
    rpr0 = copy.deepcopy(r0.find(qn("a:rPr"))) if r0 is not None and r0.find(qn("a:rPr")) is not None \
        else etree.SubElement(etree.Element(qn("a:r")), qn("a:rPr"))
    ppr0 = p0.find(qn("a:pPr"))
    for p in ps:
        txb.remove(p)
    for para in paras:
        segs = [(para, {})] if isinstance(para, str) else para
        p = etree.SubElement(txb, qn("a:p"))
        if ppr0 is not None:
            ppr = copy.deepcopy(ppr0)
            p.append(ppr)
        else:
            ppr = etree.SubElement(p, qn("a:pPr"))
        if align:
            ppr.set("algn", align)
        if space_after is not None:
            for sa in ppr.findall(qn("a:spcAft")):
                ppr.remove(sa)
            sa = etree.SubElement(ppr, qn("a:spcAft"))
            etree.SubElement(sa, qn("a:spcPts")).set("val", str(int(space_after * 100)))
        for seg_text, seg_style in segs:
            for t, st in runs_of(seg_text):
                r = etree.SubElement(p, qn("a:r"))
                rpr = copy.deepcopy(rpr0)
                r.append(rpr)
                sz = seg_style.get("size", size)
                if sz:
                    rpr.set("sz", str(int(sz * 100)))
                b = st.get("b", seg_style.get("bold", bold))
                if b is not None:
                    rpr.set("b", "1" if b else "0")
                if italic is not None:
                    rpr.set("i", "1" if italic else "0")
                if "base" in st:
                    rpr.set("baseline", str(st["base"]))
                col = seg_style.get("color", color)
                if col:
                    for f in rpr.findall(qn("a:solidFill")):
                        rpr.remove(f)
                    sf = etree.Element(qn("a:solidFill"))
                    etree.SubElement(sf, qn("a:srgbClr")).set("val", col)
                    rpr.insert(0, sf)
                etree.SubElement(r, qn("a:t")).text = t
    return shape


def new_slide(title, number, notes=None):
    s = prs.slides.add_slide(LAYOUT)
    for ph in list(s.placeholders):           # drop the layout's empty title / body placeholders
        ph._element.getparent().remove(ph._element)
    t = clone(find(T[1], "Title 1"), s)
    set_text(t, [title], size=30, bold=True)
    n = clone(find(T[1], "Slide Number Placeholder 3"), s)
    n._element.xpath(".//a:fld/a:t")[0].text = str(number)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def textbox(slide, x, y, w, h, paras, size=13, color=DARK, bold=False, align="l", space_after=6, anchor="t",
            proto=None):
    proto = proto or find(T[7], "TextBox 8")
    tb = clone(proto, slide, x, y, w, h)
    tb.text_frame._txBody.find(qn("a:bodyPr")).set("anchor", anchor)
    return set_text(tb, paras, size=size, color=color, bold=bold, align=align, space_after=space_after)


from decimal import ROUND_HALF_UP, Decimal


def rnd(v, nd):
    return Decimal(repr(round(float(v), 6))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)


def fmt(v, nd, pm=None):
    if v is None:
        return DASH
    s = str(rnd(v, nd))
    return s if pm is None else f"{s} ± {rnd(pm, nd)}"


def sgn(v, nd=1):
    """+1.2 / −1.2 / 0.0 with a real minus sign."""
    r = rnd(v, nd)
    if r == 0:
        return str(abs(r))
    return ("+" if r > 0 else "−") + str(abs(r))


def ci_txt(b, nd=1):
    """b = [d, lo, hi] -> '−1.2' or '−0.2 (n.s.)' when the 95% CI contains 0."""
    return sgn(b[0], nd) + ("" if b[1] > 0 or b[2] < 0 else " (n.s.)")


# ------------------------------------------------------------------ table from the template's table
def table(slide, x, y, widths, header, rows, highlight=(), bold=None, size=12, row_h=0.36, name="table", row_hs=None,
          left=()):
    """rows: list of lists of str; highlight: row indices with the 'ours' fill; bold: set of (row, col).
    A cell 'a\\nb' gets b as a second, smaller gray line (seed sd). row_hs: {row index: height} overrides."""
    row_hs = row_hs or {}
    src = find(T[2], "CIFAR-10 table")._element
    gf = copy.deepcopy(src)
    slide.shapes._spTree.append(gf)
    ids = [int(v) for v in slide.shapes._spTree.xpath(".//p:cNvPr/@id")]
    gf.find(".//" + qn("p:cNvPr")).set("id", str(max(ids) + 1))
    tbl = gf.find(".//" + qn("a:tbl"))
    trs = tbl.findall(qn("a:tr"))
    proto = {"head": trs[0], "white": trs[1], "band": trs[2], "ours": trs[10]}
    for tr in trs:
        tbl.remove(tr)
    grid = tbl.find(qn("a:tblGrid"))
    for gc in list(grid):
        grid.remove(gc)
    for w in widths:
        etree.SubElement(grid, qn("a:gridCol")).set("w", str(int(Inches(w))))

    def make_row(kind, cells, ri):
        tr = copy.deepcopy(proto[kind])
        tcs = tr.findall(qn("a:tc"))
        first, other = tcs[0], tcs[1]
        for tc in tcs:
            tr.remove(tc)
        tr.set("h", str(int(Inches(row_hs.get(ri, row_h)))))
        for ci, txt in enumerate(cells):
            tc = copy.deepcopy(first if ci == 0 else other)
            r = tc.find(".//" + qn("a:r"))
            main, _, sub = txt.partition("\n")
            r.find(qn("a:t")).text = main
            rpr = r.find(qn("a:rPr"))
            rpr.set("sz", str(int(size * 100)))
            if kind != "head":
                rpr.set("b", "1" if bold and (ri, ci) in bold else "0")
            if ci in left and kind != "head":
                pp = r.getparent().find(qn("a:pPr"))
                if pp is None:
                    pp = etree.Element(qn("a:pPr"))
                    r.getparent().insert(0, pp)
                pp.set("algn", "l")
            segs = runs_of(main)
            if len(segs) > 1:
                last = r
                for k_, (seg, st) in enumerate(segs):
                    rr = r if k_ == 0 else copy.deepcopy(r)
                    if k_:
                        last.addnext(rr)
                        last = rr
                    rr.find(qn("a:t")).text = seg
                    rr.find(qn("a:rPr")).attrib.pop("baseline", None)
                    if "base" in st:
                        rr.find(qn("a:rPr")).set("baseline", str(st["base"]))
            if sub:
                p1 = r.getparent()
                p2 = copy.deepcopy(p1)
                p1.addnext(p2)
                r2 = p2.find(qn("a:r"))
                r2.find(qn("a:t")).text = sub
                rpr2 = r2.find(qn("a:rPr"))
                rpr2.set("sz", str(int((size - 2) * 100)))
                rpr2.set("b", "0")
                for f in rpr2.findall(qn("a:solidFill")):
                    rpr2.remove(f)
                sf = etree.Element(qn("a:solidFill"))
                etree.SubElement(sf, qn("a:srgbClr")).set("val", GRAY)
                rpr2.insert(0, sf)
            tr.append(tc)
        return tr
    tbl.append(make_row("head", header, -1))
    for ri, cells in enumerate(rows):
        kind = "ours" if ri in highlight else ("white" if ri % 2 == 0 else "band")
        tbl.append(make_row(kind, cells, ri))
    xfrm = gf.find(qn("p:xfrm"))
    xfrm.find(qn("a:off")).set("x", str(int(Inches(x))))
    xfrm.find(qn("a:off")).set("y", str(int(Inches(y))))
    xfrm.find(qn("a:ext")).set("cx", str(int(Inches(sum(widths)))))
    xfrm.find(qn("a:ext")).set("cy", str(int(Inches(row_h + sum(row_hs.get(i, row_h) for i in range(len(rows)))))))
    gf.find(".//" + qn("p:cNvPr")).set("name", name)
    return gf


def best(rows_vals, col, lower=True, skip=()):
    vals = [(v[col], i) for i, v in enumerate(rows_vals) if v[col] is not None and i not in skip]
    return min(vals)[1] if lower else max(vals)[1]


# ------------------------------------------------------------------ charts (native, styled like the template)
def style_axis_text(ax, size=11, color=GRAY):
    ax.tick_labels.font.size = Pt(size)
    ax.tick_labels.font.color.rgb = RGBColor.from_string(color)


def chart(slide, kind, x, y, w, h, cats, series, colors, title, y_title=None, y_min=None, y_max=None,
          num_fmt="0", legend=True, markers=True, dashed=(), gap=60, labels_for=()):
    cd = CategoryChartData()
    cd.categories = cats
    for name, vals in series:
        cd.add_series(name, [None if v is None else round(float(v), 2) for v in vals])
    gframe = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gframe.chart
    ch.font.size = Pt(11)
    ch.font.color.rgb = RGBColor.from_string(GRAY)
    ch.has_title = True
    ch.chart_title.text_frame.text = title
    tp = ch.chart_title.text_frame.paragraphs[0]
    tp.runs[0].font.size = Pt(13)
    tp.runs[0].font.bold = True
    tp.runs[0].font.color.rgb = RGBColor.from_string(DARK)
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(11)
        ch.legend.font.color.rgb = RGBColor.from_string(DARK)
    va, ca = ch.value_axis, ch.category_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor.from_string(GRID)
    va.format.line.fill.background()
    ca.format.line.color.rgb = RGBColor.from_string(GRID)
    style_axis_text(va)
    style_axis_text(ca)
    va.tick_labels.number_format = num_fmt
    va.tick_labels.number_format_is_linked = False
    if y_min is not None:
        va.minimum_scale = y_min
    if y_max is not None:
        va.maximum_scale = y_max
    if y_title:
        va.has_title = True
        va.axis_title.text_frame.text = y_title
        r = va.axis_title.text_frame.paragraphs[0].runs[0]
        r.font.size = Pt(11)
        r.font.bold = False
        r.font.color.rgb = RGBColor.from_string(GRAY)
    plot = ch.plots[0]
    if kind == XL_CHART_TYPE.COLUMN_CLUSTERED:
        plot.gap_width = gap
        plot.overlap = -10
    for i, s in enumerate(plot.series):
        col = RGBColor.from_string(colors[i])
        if kind == XL_CHART_TYPE.COLUMN_CLUSTERED:
            s.format.fill.solid()
            s.format.fill.fore_color.rgb = col
            s.format.line.fill.background()
            s.invert_if_negative = False
        else:
            s.format.line.color.rgb = col
            s.format.line.width = Pt(2.5 if i == len(series) - 1 else 2)
            s.smooth = False
            if i in dashed:
                s.format.line.dash_style = 4   # dash
            if markers:
                s.marker.style = XL_MARKER_STYLE.CIRCLE
                s.marker.size = 7
                s.marker.format.fill.solid()
                s.marker.format.fill.fore_color.rgb = col
                s.marker.format.line.color.rgb = col
        if i in labels_for:
            s.data_labels.show_value = True
            s.data_labels.number_format = num_fmt
            s.data_labels.number_format_is_linked = False
            s.data_labels.font.size = Pt(10)
            s.data_labels.font.color.rgb = RGBColor.from_string(colors[i])
            s.data_labels.font.bold = True
            if kind != XL_CHART_TYPE.COLUMN_CLUSTERED:
                s.data_labels.position = XL_LABEL_POSITION.ABOVE
    return gframe


# ------------------------------------------------------------------ data access
TE, OOD, B, SW, CS, TT = D["test"], D["ood"], D["bench"], D["sweep"], D["csev"], D["T"]
SEEDS = [k for k in ("codes", "codes_s1", "codes_s2") if k in TE]


def bget(s, m, k):
    return B.get(s, {}).get(m, {}).get(k)


def seed_stats(getter, keys=None):
    vals = [getter(k) for k in (SEEDS if keys is None else keys)]
    vals = [v for v in vals if v is not None]
    if len(vals) < 2:
        return None, None
    return float(sum(vals) / len(vals)), float((sum((v - sum(vals) / len(vals)) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5)


def sweep(m, n):
    v = SW.get(m, {}).get(str(n))
    return None if v is None else v["acc"]


# ================================================================== slide 1: title (template slide 1, edited)
s1 = T[0]
d = find(s1, "TextBox 3")
d.text_frame.paragraphs[0].runs[0].text = "11/12"
set_text(find(s1, "TextBox 7"), ["Results: CoDeS, a continuous-depth compile of a ViT, and its uncertainty"])
sub = find(s1, "TextBox 7")
sub.left, sub.width = Inches(1.17), Inches(11.0)

# ------------------------------------------------------------------ plain shapes for the method diagrams
from pptx.enum.shapes import MSO_SHAPE


def shape(slide, kind, x, y, w, h, fill, name):
    sh = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = RGBColor.from_string(fill)
    sh.line.fill.background()
    sh.shadow.inherit = False
    sh.name = name
    return sh


def label(slide, cx, y, text, size=13, color=DARK, bold=False, w=1.2):
    return textbox(slide, cx - w / 2, y, w, 0.34, [text], size=size, color=color, bold=bold, align="ctr", space_after=0)


# ================================================================== slide 2: the field
s = new_slide("CoDeS: the ViT's blocks become one ODE", 2, notes=(
    "CoDeS = continuous-depth straightening. Block k of the ViT is placed at time t = k/12. For t in [k/12, (k+1)/12), "
    "u = 12t - k is the fraction of the way to the next block, and every weight and bias of the block (attention qkv and "
    "proj, MLP fc1 and fc2; the LayerNorm scale and shift are folded into qkv and fc1) is W(t) = (1-u) W_k + u W_{k+1}. "
    "The weights are mixed and one block is run; this is not the average of two block outputs, because a block is "
    "nonlinear. After the last block (t >= 11/12) there is nothing to interpolate to, so W(t) = W_11. W(t), hence F, is "
    "continuous in t on [0, 1] with kinks at the blocks. One Euler step of size 1/12 from t = k/12 is "
    "x + (1/12) 12 f(x; W_k) = block k of the ViT. The patch embedding and the classification head stay the ViT's and are "
    "outside the ODE. Linear interpolation with equally spaced blocks is the simplest choice; other schemes were not "
    "compared."))
src = T[1]
for nm in ["Idea box 1", "Arrow 1", "Idea box 2", "Arrow 2", "Idea box 3"]:
    c_ = clone(find(src, nm), s)
    c_.top = c_.top - Inches(0.35)
for a, b, c, t1, t2, t3 in [
        ("TextBox 5", "TextBox 6", "TextBox 7", "ViT-B/16: 12 blocks", "x_{k+1} = x_{k} + f(x_{k}; W_{k})",
         "weights W_{k},  k = 0 … 11"),
        ("TextBox 10", "TextBox 11", "TextBox 12", "Mix the weights", "W(t) = (1−u)·W_{k} + u·W_{k+1}",
         "u = 12t − k,  from 0 to 1"),
        ("TextBox 15", "TextBox 16", "TextBox 17", "One ODE in depth", "dx/dt = 12 · f(x; W(t))",
         "t from 0 to 1, continuous in t")]:
    for nm, tx, sz in ((a, t1, 17), (b, t2, 14), (c, t3, 12)):
        c_ = set_text(clone(find(src, nm), s), [tx], size=sz)
        c_.top = c_.top - Inches(0.35)
X0, LEN, YL = 1.0, 11.3, 4.42
shape(s, MSO_SHAPE.RECTANGLE, X0, YL - 0.02, LEN, 0.04, SLATE, "Depth axis")
for k in range(12):
    cx = X0 + LEN * k / 12
    shape(s, MSO_SHAPE.OVAL, cx - 0.09, YL - 0.09, 0.18, 0.18, TEAL, f"Block {k}")
    label(s, cx, YL - 0.47, f"W_{{{k}}}", color=TEAL, bold=True, w=0.8)
    if k in (0, 3, 4, 11):
        label(s, cx, YL + 0.1, "t = 0" if k == 0 else f"{k}/12", size=11, color=GRAY, w=0.8)
label(s, X0 + LEN, YL + 0.1, "t = 1", size=11, color=GRAY, w=0.8)
cx = X0 + LEN * 3.25 / 12
shape(s, MSO_SHAPE.OVAL, cx - 0.09, YL - 0.09, 0.18, 0.18, ORANGE, "Example time")
label(s, cx + 0.1, YL + 0.36, "example  t = 3.25/12:  W(t) = 0.75·W_{3} + 0.25·W_{4}", size=13, color=ORANGE, bold=True, w=6.0)
cols = [
    [[("At the blocks, t = k/12. ", {"bold": True}),
      ("u = 0, so W(t) = W_{k}. An Euler step of 1/12 is exactly ViT block k: before training, 12 steps are the ViT.", {})]],
    [[("Between the blocks. ", {"bold": True}),
      (f"Mixed weights the ViT never used. Untrained, 24 / 48 Euler steps fall to {fmt(sweep('init', 24), 1)} / "
       f"{fmt(sweep('init', 48), 1)}% top-1. Training targets this region.", {})]],
    [[("Parameters and cost. ", {"bold": True}),
      ("Only the 12 sets W_{k} are trained, nothing is added. Weights are mixed, then one block runs per step: ViT "
       "FLOPs at 12 steps.", {})]],
]
for i_, para in enumerate(cols):
    textbox(s, 0.56 + i_ * 4.18, 5.4, 3.85, 1.4, para, size=13, space_after=0)

# ================================================================== slide 3: training
s = new_slide("Training: follow the ViT's path between blocks", 3, notes=(
    "The ViT gives 13 states x_0 ... x_12 per image (197 tokens x 768) and nothing in between; we define the path between "
    "two consecutive states as the straight segment. Per image, one block k and one u are drawn; the same u mixes the two "
    "states (the input) and the two weight sets (the network). The target velocity is constant on a segment. FM is "
    "normalized per channel. Loss = FM + state rollout + 0.1 KL, AdamW lr 1e-4 with cosine decay to 0, 30k steps, batch 32 "
    "(FM) + 64 (rollout). At the start the rollout and KL terms are 0 (12 steps are the ViT), so only FM moves the "
    "weights. Prop. 1: the FM residual measures curvature, about (h^2/3)|D|^2 with D = dF/dt + (dF/dx)F. Prop. 2: if "
    "D = 0 along the path, Euler with any 12m steps returns the ViT's states at every block. Prop. 3: a field continuous "
    "in t cannot match a target velocity that jumps at the blocks. Proofs: DEPTH_STRAIGHTENING.md. Deployed model: the "
    "field read at the 12 blocks folds into a plain ViT-B/16 (86.6M parameters, max |dlogit| = 1e-5)."))
bx = clone(find(T[1], "Idea box 1"), s, 0.56, 1.3, 12.3, 2.05)
XA, XB, YL = 1.35, 5.75, 2.42
XS = XA + 0.25 * (XB - XA)
shape(s, MSO_SHAPE.RECTANGLE, XA, YL - 0.02, XB - XA, 0.04, SLATE, "Segment")
shape(s, MSO_SHAPE.RIGHT_ARROW, XS + 0.12, YL - 0.13, 1.3, 0.26, ORANGE, "Velocity arrow")
for x_, col, nm in ((XA, TEAL, "State k"), (XB, TEAL, "State k+1"), (XS, ORANGE, "Sampled point")):
    shape(s, MSO_SHAPE.OVAL, x_ - 0.11, YL - 0.11, 0.22, 0.22, col, nm)
label(s, XA, YL + 0.15, "x_{k}", size=15, color=TEAL, bold=True, w=0.9)
label(s, XB, YL + 0.15, "x_{k+1}", size=15, color=TEAL, bold=True, w=0.9)
label(s, XS + 0.25, YL + 0.15, "x  (u = 0.25)", size=13, color=ORANGE, bold=True, w=1.6)
label(s, XS + 0.95, YL - 0.58, "velocity 12(x_{k+1} − x_{k})", size=13, color=ORANGE, bold=True, w=3.2)
textbox(s, 6.75, 1.42, 5.95, 1.85, [
    [("1. ", {"bold": True, "color": TEAL}), ("Run the ViT on an unlabeled image: states x_{0}, …, x_{12}", {})],
    [("2. ", {"bold": True, "color": TEAL}), ("Draw a block k ∈ {0, …, 11} and u ∈ [0, 1) at random", {})],
    [("3. ", {"bold": True, "color": TEAL}), ("Input: x = (1−u)·x_{k} + u·x_{k+1}  at time  t = (k+u)/12", {})],
    [("4. ", {"bold": True, "color": TEAL}), ("Train F(x, t) to output the segment's velocity", {})],
], size=14, space_after=6)
table(s, 0.56, 3.6, [2.6, 5.6, 4.1], ["Loss = sum of", "Minimized", "Role"], [
    ["Flow matching", "‖ F(x, t) − 12(x_{k+1} − x_{k}) ‖^{2}", "right direction between blocks"],
    ["Rollout", "12 Euler steps from x_{0}: state error at every block", "keep the ViT's states"],
    ["0.1 × KL", "KL( p_{ViT} ‖ p_{CoDeS} )", "keep the ViT's predictions"],
], size=13, row_h=0.4, name="Loss table", left=(1, 2))
textbox(s, 0.56, 5.4, 12.3, 1.4, [
    [("Why: ", {"bold": True, "color": TEAL}),
     ("if F is right on the whole segment, one long step and many short steps reach the same x_{k+1} (Prop. 2).", {})],
    [("Limit: ", {"bold": True, "color": TEAL}),
     ("the target velocity jumps at every block, a field continuous in t cannot, so an error remains (Prop. 3).", {})],
    [("Setup: ", {"bold": True, "color": TEAL}),
     ("30k steps on ImageNet-1k train images, no labels. Result at 12 steps: a plain ViT-B/16 with new weights.", {})],
], size=14, space_after=5)

# ================================================================== slide 4: relation to Thrust 1
MC = json.load(open(DATA.rsplit("/", 1)[0] + "/method_compare_1212.json"))
s = new_slide("What is new compared with Thrust 1", 4, notes=(
    "The flow-matching compile objective is Thrust 1's and is not claimed as new. What changes is how F(x, t) is built. "
    "Our earlier compile used one 6-layer transformer (66.3M parameters) with a single weight set for all t, where t only "
    "enters as a conditioning signal; it has to imitate 12 different blocks and, at 12 Euler steps, costs 6x the ViT's "
    "FLOPs. CoDeS keeps the 12 weight sets and t selects and mixes them. The two runs also differ in training (the shared "
    "network: 60k steps, smaller rollout batch), so the gap is not due to the field alone. CoDeS does not compress the ViT. "
    "Both rows: all 12 blocks compiled, 12 Euler steps, 10k ImageNet test images; agreement = same top-1 class as the ViT "
    "(CoDeS seeds: " + ", ".join(fmt(v, 1) for v in MC["codes"]["agree_seeds"]) + "). Uncertainty: with g = 0 the law of "
    "x(1) given x(0) in Eq. 6 is a single point, so today's uncertainty is the softmax at x(1), not U(x) of Eq. 6."))
table(s, 0.56, 1.35, [2.2, 4.25, 4.25, 1.6], ["", "Thrust 1", "This work", "Status"], [
    ["Field F(x, t)", "one field distilled from the blocks", "the ViT's 12 blocks, weights interpolated in t", "new"],
    ["Compile loss", "flow matching + λ term (Eq. 7)", "same; λ term = 12-step rollout (states, logits)", "kept"],
    ["Uncertainty", "SDE noise g dW; U(x) = law of x(1) (Eq. 5–6)", "no noise: x(1) is one point; softmax at x(1)", "SDE not done"],
    ["Design of g", "reference scaffold (Eq. 8–9)", DASH, "not done"],
], highlight=[0], size=12, row_h=0.42, name="Thrust 1 table", left=(1, 2), bold={(0, 3)})
textbox(s, 0.56, 3.75, 12.3, 0.4, [[("Why this field: all 12 blocks compiled on ImageNet, 12 Euler steps", {"bold": True})]],
        size=15, space_after=0)
table(s, 0.56, 4.2, [3.0, 3.5, 2.2, 1.2, 1.4, 1.0], ["", "Weights", "Before training", "Top-1", "Agree w/ ViT", "FLOPs"], [
    ["Shared network (earlier)", "one set for every t", "far from the ViT", fmt(MC["shared"]["acc"], 1),
     fmt(MC["shared"]["agree"], 1), "6×"],
    ["CoDeS", "12 sets, t selects and mixes them", "equals the ViT", fmt(MC["codes"]["acc"], 1),
     fmt(MC["codes"]["agree"], 1), "1×"],
], highlight=[1], size=12, row_h=0.42, name="Field table", left=(1,))
textbox(s, 0.56, 5.7, 12.3, 1.0, [
    "The two runs also differ in training budget and rollout batch, so the gap is not due to the field alone. "
    f"ViT top-1: {fmt(TE['vit']['acc'], 1)}%. CoDeS does not compress the ViT: it keeps all 12 weight sets."],
    size=12, color=GRAY, space_after=0)

# ================================================================== slide 4: solver check (between the blocks)
NS_ALL = [6, 12, 18, 24, 36, 48]
NS = [12, 24, 36, 48]                       # on the block grid; 6 (coarser than the blocks) and 18 (off-grid) in text
lines = [("Untrained field", "init", PALE), ("Label fine-tune (CE)", "ce", DARK),
         ("Self-distillation, no FM", "r2", ORANGE), ("CoDeS", "codes", TEAL)]
MS = "codes_ms" in SW and sweep("codes_ms", 48) is not None   # multi-step fine-tune of CoDeS (12-11 night)
R2MS = MS and "r2_ms" in SW and sweep("r2_ms", 48) is not None   # the same fine-tune of the no-FM control
if R2MS:
    lines.insert(3, ("No FM + 5k multi-step", "r2_ms", ORANGE))
if MS:
    lines.append(("CoDeS + 5k multi-step", "codes_ms", TEAL))
ms_ok = MS and sweep("codes_ms", 48) - sweep("codes", 48) >= 2.0          # the fine-tune helps at 48 steps
MS_SEEDS = [k for k in ("codes_ms", "codes_ms_s1", "codes_ms_s2") if MS and sweep(k, 48) is not None]
ms_m48, ms_s48 = seed_stats(lambda k: sweep(k, 48), MS_SEEDS) if len(MS_SEEDS) >= 2 else (None, None)
ms_md, ms_sd = (seed_stats(lambda k: sweep(k, 12) - sweep(k, 48), MS_SEEDS) if len(MS_SEEDS) >= 2 else (None, None))
ms_closed = ms_ok and (sweep("codes_ms", 12) - sweep("codes_ms", 48) < 1.5
                       and sweep("codes_ms", 12) >= sweep("codes", 12) - 0.5)   # ... and keeps the 12-step map
s = new_slide(f"Solver check: 48-step drop {fmt(rnd(sweep('codes', 12), 1) - rnd(sweep('codes', 48), 1), 1)} → "
              f"{fmt(rnd(sweep('codes_ms', 12), 1) - rnd(sweep('codes_ms', 48), 1), 1)} pts" if ms_ok else
              "Solver check: straighter, not yet solver-free", 5, notes=(
    ("Title: 48-step drop = top-1 at 12 Euler steps minus top-1 at 48, CoDeS → CoDeS + 5k multi-step (one seed). "
     if ms_ok else "") +
    "Top-1 (%) on the 10k test images when the same field is integrated with N Euler steps. N = 12 (one step per block) "
    "is the deployed model and, for every model, a plain ViT-B. N = 24, 36, 48 put 2-4 steps inside each block interval, "
    "so they query the field between the blocks, where only flow matching trains it; if the flow were straight (D = 0) "
    "they would return the 12-step result (Prop. 2). N = 18 is off the block grid, N = 6 skips every other block. All "
    "step counts: " + "; ".join(f"{lab}: " + ", ".join(f"N={n} {fmt(sweep(m, n), 1)}" for n in NS_ALL if sweep(m, n) is not None)
                               for lab, m, _ in lines if m in SW) +
    ". Agreement with the model's own 12-step prediction: " +
    "; ".join(f"{lab}: " + ", ".join(f"N={n} {SW[m][str(n)]['agree12']:.1f}%" for n in NS_ALL
                                     if str(n) in SW.get(m, {}) and n != 12) for lab, m, _ in lines if m in SW) +
    (". CoDeS snapshots, top-1 at N = 12 / 24 / 48: " + "; ".join(
        f"{k[-3:]} steps {fmt(sweep(k, 12), 1)} / {fmt(sweep(k, 24), 1)} / {fmt(sweep(k, 48), 1)}"
        for k in ("codes_10k", "codes_20k") if k in SW) if "codes_10k" in SW else "") +
    (". CoDeS + 5k multi-step = CoDeS fine-tuned 5k more steps (lr 3e-5, no labels) with the rollout term cycled over "
     "12 / 24 / 48 Euler steps (states matched at the block times, logits at t = 1); FM term unchanged. Top-1 at N = "
     + ", ".join(f"{n}: {fmt(sweep('codes_ms', n), 1)}" for n in NS if sweep("codes_ms", n) is not None)
     + (f"; its 12-step test NLL {fmt(TE['codes_ms']['nll'], 3)}, ECE {fmt(TE['codes_ms']['ece'], 2)} (CoDeS "
        f"{fmt(TE['codes']['nll'], 3)}, {fmt(TE['codes']['ece'], 2)})" if "codes_ms" in TE else "")
     + ("; ECE / top-1 of the 12-step map, fine-tuned vs CoDeS (seed 0 only): " + ", ".join(
         f"{nm} {fmt(bget(k, 'codes_ms', 'ece'), 2)} vs {fmt(bget(k, 'codes', 'ece'), 2)} / "
         f"{fmt(bget(k, 'codes_ms', 'acc'), 2)} vs {fmt(bget(k, 'codes', 'acc'), 2)}"
         for nm, k in (("V2", "v2"), ("Sketch", "sketch"), ("R", "r"), ("A", "a"), ("C", "c")))
        + f"; T* {TT['codes_ms']:.3f} (CoDeS {TT['codes']:.3f})"
        if bget("c", "codes_ms", "ece") is not None and "codes_ms" in TT else "")
     + (f"; after 2.5k of the 5k fine-tune steps: {fmt(sweep('codes_ms_2500', 12), 1)} / "
        f"{fmt(sweep('codes_ms_2500', 24), 1)} / {fmt(sweep('codes_ms_2500', 48), 1)} at N = 12 / 24 / 48"
        if "codes_ms_2500" in SW else "")
     + ("; seeds of the fine-tune (each started from a different CoDeS seed), top-1 at N = 12 / 24 / 36 / 48: " + "; ".join(
         f"{k}: " + " / ".join(fmt(sweep(k, n), 2) for n in NS) for k in MS_SEEDS)
        + f"; 12-to-48 drop {fmt(ms_md, 2)} ± {fmt(ms_sd, 2)}; test ECE per seed " + ", ".join(
            f"{fmt(TE[k]['ece'], 2)}" for k in MS_SEEDS if k in TE) + " (CoDeS seeds " + ", ".join(
            f"{fmt(TE[k]['ece'], 2)}" for k in SEEDS) + "). Table, chart and title: seed 0" if len(MS_SEEDS) >= 2 else "")
     + (". No FM + 5k multi-step = the same fine-tune of the no-FM control, its recipe kept (no FM term, drop-path "
        "0.1): top-1 at N = " + ", ".join(f"{n}: {fmt(sweep('r2_ms', n), 1)}" for n in NS if sweep("r2_ms", n) is not None)
        + (f"; 12-step test NLL {fmt(TE['r2_ms']['nll'], 3)}, ECE {fmt(TE['r2_ms']['ece'], 2)}" if "r2_ms" in TE else "")
        if R2MS else "") + "." if MS else "")))
present = [(lab, m, c) for lab, m, c in lines if m in SW]
lo = min(v for _, m, _ in present for n in NS for v in [sweep(m, n)] if v is not None)
i_codes = [m for _, m, _ in present].index("codes")
chart(s, XL_CHART_TYPE.LINE_MARKERS, 0.56, 1.45, 7.6, 4.75, [str(n) for n in NS],
      [(lab, [sweep(m, n) for n in NS]) for lab, m, _ in present], [c for _, _, c in present],
      "Top-1 (%) vs Euler steps (12 = one step per block, deployed)", y_min=max(0, 10 * int(lo // 10)),
      y_max=90, num_fmt="0", labels_for=(i_codes,), dashed=tuple(i for i, (_, m, _) in enumerate(present)
                                                                 if m.endswith("_ms")))
ROWN = {"r2": "No FM, 30k steps", "r2_ms": "No FM + 5k multi-step", "codes": "CoDeS, 30k steps"}
rows = [[ROWN.get(m, lab.split(" (")[0]), fmt(sweep(m, 12), 1), fmt(sweep(m, 24), 1), fmt(sweep(m, 48), 1)] for lab, m, _ in present]
ROW4 = 0.28 if R2MS else 0.3 if MS else 0.33
table(s, 8.45, 1.55, [2.2, 0.75, 0.75, 0.75], ["Top-1 (%), N steps", "12", "24", "48"], rows,
      highlight=list(range(i_codes, len(rows))), size=11, row_h=ROW4, name="Steps table")
a24, a48, a18 = sweep("codes", 24), sweep("codes", 48), sweep("codes", 18)
others48 = [(lab.split(" (")[0].replace("Self-distillation, no FM", "no FM").replace("Label fine-tune", "CE")
             .replace("Untrained field", "untrained"), sweep(m, 48)) for lab, m, _ in present
            if m not in ("codes", "codes_ms", "r2_ms")]
sw_seeds = [k for k in ("codes", "codes_s1", "codes_s2") if sweep(k, 48) is not None]
m48, s48 = seed_stats(lambda k: sweep(k, 48), sw_seeds) if len(sw_seeds) >= 2 else (None, None)
txt = [
    [("Degrades least: ", {"bold": True}),
     (f"48 steps {fmt(a48, 1)}%" + (f" ({len(sw_seeds)} seeds: {fmt(m48, 1)} ± {fmt(s48, 1)})" if m48 is not None else "")
      + " vs " + ", ".join(f"{fmt(v, 1)}% {n_}" for n_, v in others48 if v is not None) + ".", {})],
    [("Not solver-free: ", {"bold": True}),
     (f"top-1 falls past 24 steps and off the block grid (18 steps: {fmt(a18, 1)}%). The corners at the blocks "
      "remain (Prop. 3); the deployed model is the 12-step map.", {})],
]
if MS:   # one item for "not solver-free" + saturation, to leave room for the fine-tune
    s10, s20 = sweep("codes_10k", 48), sweep("codes_20k", 48)
    txt[0][0] = ("Degrades least of the 30k-step models: ", {"bold": True})
    txt[1] = [("Not solver-free by FM alone: ", {"bold": True}),
              (f"48-step top-1 is {fmt(s10, 1)} → {fmt(s20, 1)} → {fmt(a48, 1)}% after 10k / 20k / 30k steps; the gain "
               "slows as the learning rate decays to 0.", {})]
elif "codes_10k" in SW and "codes_20k" in SW:
    s10, s20 = sweep("codes_10k", 48), sweep("codes_20k", 48)
    trend = ("Saturating: " if abs(a48 - s20) < 0.5 else
             "Still improving: " if s10 < s20 < a48 else "Over training: ")
    txt.append([(trend, {"bold": True}),
                (f"48-step top-1 {fmt(s10, 1)} → {fmt(s20, 1)} → {fmt(a48, 1)}% after 10k / 20k / 30k training "
                 "steps" + ("; longer training alone will not close the gap." if trend == "Saturating: " else "."), {})])
if MS:
    ece_pairs = [(TE.get("codes_ms", {}).get("ece"), TE["codes"]["ece"])] + \
                [(bget(k, "codes_ms", "ece"), bget(k, "codes", "ece")) for k in ("v2", "sketch", "r", "a", "c")]
    ece_pairs = [(a_, b_) for a_, b_ in ece_pairs if a_ is not None and b_ is not None]
    n_low = sum(a_ < b_ for a_, b_ in ece_pairs)
    ece_txt = ((f"ECE lower on all {n_low} sets" if n_low == len(ece_pairs) else
                f"ECE lower on {n_low} of {len(ece_pairs)} sets")
               + (f" (test {fmt(TE['codes_ms']['ece'], 2)}, was {fmt(TE['codes']['ece'], 2)})" if "codes_ms" in TE else "")
               + f", 12-step top-1 {sgn(sweep('codes_ms', 12) - sweep('codes', 12))}") if ece_pairs else ""
    te_ms = [k for k in MS_SEEDS if k in TE]
    if len(te_ms) >= 2 and len(SEEDS) >= 2:
        e_m, e_s = seed_stats(lambda k: TE[k]["ece"], te_ms)
        c_m, c_s = seed_stats(lambda k: TE[k]["ece"])
        a_ms, _ = seed_stats(lambda k: sweep(k, 12), MS_SEEDS)
        a_c, _ = seed_stats(lambda k: sweep(k, 12), sw_seeds)
        ece_txt = (f"test ECE {fmt(e_m, 2)} ± {fmt(e_s, 2)} (CoDeS {fmt(c_m, 2)} ± {fmt(c_s, 2)}), 12-step top-1 "
                   f"{sgn(a_ms - a_c)}")
    r2ms_txt = ((f". Without FM the same fine-tune also reaches {fmt(sweep('r2_ms', 48), 1)}% at 48 steps"
                 + (f" (test ECE {fmt(TE['r2_ms']['ece'], 2)})" if "r2_ms" in TE else "")
                 + (": the rollout, not FM, does most of it"
                    if sweep("r2_ms", 48) >= sweep("codes_ms", 48) - 1.0 else ""))
                if R2MS else "")
    txt.append([("+ 5k multi-step: ", {"bold": True}),
                (f"the same model, 5k more steps with rollouts at 12 / 24 / 48, no labels"
                 + (f". Mean of {len(MS_SEEDS)} seeds: {fmt(ms_m48, 1)} ± {fmt(ms_s48, 1)} at 48 steps" if ms_m48 is not None else "")
                 + ("; " + ece_txt if ece_txt else "")
                 + r2ms_txt + ".", {})])
tb_y = 1.55 + ROW4 * (len(rows) + 1) + 0.25
textbox(s, 8.45, tb_y, 4.42, 6.95 - tb_y, txt, size=12 if MS else 13, space_after=6 if MS else 8)

# ================================================================== slide 5: main ImageNet table
def row_vals(m, ts=False):
    t = TE.get(m + ("_ts" if ts else ""))
    if t is None:
        return None
    bm = "vit" if m == "vit" else m
    return [t["acc"], t["nll"], t["ece"], t["aurc"],
            bget("c", bm, "acc"), bget("c", bm, "nll_ts" if ts else "nll"), bget("c", bm, "ece_ts" if ts else "ece"),
            OOD[m + ("_ts" if ts else "")]["imagenet_o"]["auroc"], OOD[m + ("_ts" if ts else "")]["dtd"]["auroc"]]


spec = [("ViT-B/16 (teacher)", "vit", False), ("ViT + TS (5k labels)", "vit", True),
        ("Label fine-tune (CE)", "ce", False), ("Self-distillation, no FM", "r2", False), ("CoDeS (ours)", "codes", False)]
vals = [row_vals(m, ts) for _, m, ts in spec]
nd = [2, 3, 2, 2, 2, 3, 2, 1, 1]
lower = [False, True, True, True, False, True, True, False, False]
rows = [[lab] + [fmt(v, nd[j]) for j, v in enumerate(vv)] for (lab, _, _), vv in zip(spec, vals)]
bold = set()
for j in range(9):
    try:
        bold.add((best(vals, j, lower[j]), j + 1))
    except ValueError:
        pass
def seeds_row(label, keys):
    def sg(f):
        return seed_stats(f, keys)
    stats = [sg(lambda k: TE[k]["acc"]), sg(lambda k: TE[k]["nll"]), sg(lambda k: TE[k]["ece"]),
             sg(lambda k: TE[k]["aurc"]),
             sg(lambda k: bget("c", k, "acc")),
             sg(lambda k: bget("c", k, "nll")), sg(lambda k: bget("c", k, "ece")),
             sg(lambda k: OOD[k]["imagenet_o"]["auroc"]), sg(lambda k: OOD[k]["dtd"]["auroc"])]
    return [f"{label}, {len(keys)} seeds\nmean ± sd"] + [f"{fmt(m_, nd[j])}\n±{rnd(s_, nd[j])}" if m_ is not None
                                                          else DASH for j, (m_, s_) in enumerate(stats)]


R2SEEDS = [k for k in ("r2", "r2_s1") if k in TE]
seed_rows = set()
if len(R2SEEDS) >= 2:                       # mean ± sd row under the single-seed no-FM row
    rows.insert(4, seeds_row("No FM", R2SEEDS))
    bold = {(r + (1 if r >= 4 else 0), c) for r, c in bold}
    seed_rows.add(4)
hl = [len(rows) - 1]
if len(SEEDS) >= 2:
    rows.append(seeds_row("CoDeS", SEEDS))
    hl.append(len(rows) - 1)
    seed_rows.add(len(rows) - 1)
ROW_H, SEED_H = 0.38, 0.6
tab_h = ROW_H + sum(SEED_H if i in seed_rows else ROW_H for i in range(len(rows)))
s = new_slide("ImageNet: label-free calibration, same accuracy", 6, notes=(
    "Test: 10,000 ImageNet validation images (disjoint from calB). ImageNet-C: 375k images, 15 corruptions x 5 "
    "severities (class-balanced 10%), ECE averaged over the 75 cells. OOD: entropy AUROC vs ImageNet-O (2,000) and DTD "
    "(5,640); FPR95 (%): " + "; ".join(f"{lab}: IN-O {OOD[m + ('_ts' if ts else '')]['imagenet_o']['fpr95']:.1f}, "
                                        f"DTD {OOD[m + ('_ts' if ts else '')]['dtd']['fpr95']:.1f}"
                                        for lab, m, ts in spec if (m + ('_ts' if ts else '')) in OOD) +
    ". AURC = area under the risk-coverage curve (%). Misclassification AUROC (MSP): " +
    ", ".join(f"{lab} {TE[m + ('_ts' if ts else '')]['misc_auroc']:.2f}" for lab, m, ts in spec
              if (m + ('_ts' if ts else '')) in TE) + ". Label fine-tune: the same field and budget with label "
    "cross-entropy instead of flow matching (it also has a time-conditioning adapter, folded away at test time)."))
table(s, 0.56, 1.45, [3.05, 0.92, 0.95, 0.9, 0.92, 0.95, 0.98, 0.95, 0.88, 0.85], ["Method", "Acc", "NLL", "ECE",
      "AURC", "C-Acc", "C-NLL", "C-ECE", "IN-O", "DTD"], rows, highlight=hl, bold=bold, size=12, row_h=ROW_H,
      name="ImageNet table", row_hs={i: SEED_H for i in seed_rows})
foot = clone(find(T[2], "TextBox 5"), s)
foot.top = Inches(1.45 + tab_h + 0.2)
set_text(foot, ["Test 10,000 · ImageNet-C 375k (15 corruptions × 5 severities, ECE averaged over the 75 cells) · OOD = "
                "entropy AUROC vs ImageNet-O 2,000 and DTD 5,640 · TS: T fitted on 5,000 labelled calB images · NLL in "
                "nats, ECE and AURC in %. Bold = best."])
msg = textbox(s, 0.56, 1.45 + tab_h + 0.85, 12.3, 0.9, [
    [("Reading: ", {"bold": True, "color": TEAL}),
     ("CoDeS has the lowest ECE on Test and ImageNet-C with no labels; its accuracy equals the ViT's. "
      "The no-FM control has the best accuracy and NLL but stays overconfident (ECE ≈ ViT) and loses "
      f"{fmt(OOD['vit']['imagenet_o']['auroc'] - OOD['r2']['imagenet_o']['auroc'], 0)} AUROC on ImageNet-O.", {})]],
    size=14)

# ================================================================== slide 6: shift benchmarks
SETS = [("Test", None), ("V2", "v2"), ("Sketch", "sketch"), ("R", "r"), ("A", "a"), ("C", "c")]


def ece_of(m, s_, ts=False):
    if s_ is None:
        t = TE.get(m + ("_ts" if ts else ""))
        return None if t is None else t["ece"]
    return bget(s_, m, "ece_ts" if ts else "ece")


bars = [("ViT", lambda s_: ece_of("vit", s_), SLATE), ("ViT + TS (labels)", lambda s_: ece_of("vit", s_, True), ORANGE),
        ("Self-distillation, no FM", lambda s_: ece_of("r2", s_), PALE), ("CoDeS", lambda s_: ece_of("codes", s_), TEAL)]
s = new_slide("Under distribution shift: lower ECE, label-free", 7, notes=(
    "ImageNet-V2 (10k), -Sketch (50,889), -R (30k), -A (7,500), -C (375k). Significance: paired bootstrap (images "
    "resampled, 300 draws), 95% CI excludes 0. CoDeS minus no FM: " + "; ".join(
        f"{n_}: acc {D['boot'][k]['r2']['acc'][0]:+.2f} [{D['boot'][k]['r2']['acc'][1]:+.2f}, {D['boot'][k]['r2']['acc'][2]:+.2f}], "
        f"NLL {D['boot'][k]['r2']['nll'][0]:+.3f} [{D['boot'][k]['r2']['nll'][1]:+.3f}, {D['boot'][k]['r2']['nll'][2]:+.3f}], "
        f"ECE {D['boot'][k]['r2']['ece'][0]:+.2f} [{D['boot'][k]['r2']['ece'][1]:+.2f}, {D['boot'][k]['r2']['ece'][2]:+.2f}]"
        for n_, k in [("Test", "test")] + SETS[1:] if "r2" in D["boot"].get(k, {})) + ". "
    "CoDeS minus ViT, 95% CI: " + "; ".join(
        f"{n_}: acc {D['boot'][k]['vit']['acc'][0]:+.2f} [{D['boot'][k]['vit']['acc'][1]:+.2f}, {D['boot'][k]['vit']['acc'][2]:+.2f}], "
        f"NLL {D['boot'][k]['vit']['nll'][0]:+.3f} [{D['boot'][k]['vit']['nll'][1]:+.3f}, {D['boot'][k]['vit']['nll'][2]:+.3f}], "
        f"ECE {D['boot'][k]['vit']['ece'][0]:+.2f}" for n_, k in [("Test", "test")] + SETS[1:] if k in D["boot"]) +
    ". CoDeS (raw) minus ViT + TS: " + "; ".join(
        f"{n_}: NLL {D['boot'][k]['vit_ts']['nll'][0]:+.3f} [{D['boot'][k]['vit_ts']['nll'][1]:+.3f}, "
        f"{D['boot'][k]['vit_ts']['nll'][2]:+.3f}], ECE {D['boot'][k]['vit_ts']['ece'][0]:+.2f} "
        f"[{D['boot'][k]['vit_ts']['ece'][1]:+.2f}, {D['boot'][k]['vit_ts']['ece'][2]:+.2f}]" for n_, k in [("Test", "test")] + SETS[1:] if k in D["boot"])))
chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, 0.56, 1.45, 7.9, 4.75, [n_ for n_, _ in SETS],
      [(lab, [f(k) for _, k in SETS]) for lab, f, _ in bars], [c for _, _, c in bars],
      "ECE (%), lower is better", y_min=0, num_fmt="0", gap=70)


def dl(k, ref, key):
    b = D["boot"].get(k, {}).get(ref, {}).get(key)
    return None if b is None else b[0]


BT = D["boot"]


def sig_sets(ref, key):
    """(better, tie, worse): sets where CoDeS - ref is significantly < 0, contains 0, significantly > 0."""
    out = ([], [], [])
    for n_, k in SETS:
        b = BT.get("test" if k is None else k, {}).get(ref, {}).get(key)
        if b is None:
            continue
        out[0 if b[2] < 0 else (2 if b[1] > 0 else 1)].append(n_)
    return out


def join(names):
    return ", ".join(names) if names else "none"


def sets_txt(lst):
    return f"all {len(SETS)} sets" if len(lst) == len(SETS) else join(lst)


e_vit = [BT[k]["vit"]["ece"][0] for k in ["test"] + [k for _, k in SETS[1:]] if k in BT]
evb, _, _ = sig_sets("vit", "ece")
nb_, nt_, nw_ = sig_sets("vit", "nll")
eb, et, ew = sig_sets("vit_ts", "ece")
rb, rt, rw = sig_sets("r2", "ece")          # vs the no-FM control: [0] = CoDeS significantly lower
ab2, at2, aw2 = sig_sets("r2", "acc")       # [0] = CoDeS significantly less accurate
nb2, nt2, nw2 = sig_sets("r2", "nll")       # [2] = CoDeS significantly higher NLL
txt = [
    [("vs ViT: ", {"bold": True}),
     (f"ECE lower on {sets_txt(evb)} ({sgn(max(e_vit))} to {sgn(min(e_vit))} pts); NLL lower on {join(nb_)}"
      + (f", higher on {join(nw_)}" if nw_ else "") + ".", {})],
    [("vs ViT + TS (5k labels): ", {"bold": True}),
     (f"ECE lower on {join(eb)}" + (f", tie on {join(et)}" if et else "") + (f", higher on {join(ew)}" if ew else "")
      + ".", {})],
    [("Accuracy vs ViT: ", {"bold": True}),
     (", ".join(f"{n_} {ci_txt(BT[k]['vit']['acc'])}" for n_, k in [("Test", "test")] + SETS[1:] if k in BT)
      + " pts.", {})],
    [("vs no FM (control): ", {"bold": True}),
     (f"ECE lower on {sets_txt(rb)}; but accuracy lower on {sets_txt(ab2)} and NLL higher on {join(nw2)}.", {})],
]
textbox(s, 8.75, 1.6, 4.12, 4.6, txt, size=13, space_after=9)

# ================================================================== slide 8: NLP
with open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[2])), "nlp_1212.json")) as fh:
    NL = json.load(fh)
NSETS = [("IMDB", "imdb"), ("CoLA", "cola_test"), ("CoLA OOD", "cola_ood")]
s = new_slide("NLP: faithful compile, no calibration gain", 8, notes=(
    "Baseline = the 5-block Transformers of the DIRECTOR paper's NLP experiments, trained with the authors' code in our "
    "reproduction (IMDB: 25k test reviews; CoLA: ELMo inputs, in-domain test and out-of-domain split). DIRECTOR = the "
    "authors' method from the same baseline checkpoints; it retrains the embedding and heads with labels. CoDeS = one "
    "weight set per block at t = k/5, interpolated in t, trained without labels (flow matching + 5-step rollout + 0.1 KL); "
    "IMDB 20 epochs, checkpoint by agreement with the baseline on validation; CoLA 100 epochs, last checkpoint. The "
    "authors select the CoLA baseline and DIRECTOR checkpoints on test MCC (no validation split). "
    "Mean and standard deviation over 5 seeds, metrics with the authors' formulas; NLL in nats (the paper prints it x10). "
    "Difference to the ImageNet CoDeS: the NLP field also has a time modulation (adaLN) per weight set. "
    "CoDeS minus baseline, ECE per seed: " + "; ".join(
        f"{n_} " + ", ".join(sgn(v, 2) for v in NL[k]["paired"]["ECE"]) for n_, k in NSETS) +
    ". Shared network = one block for every t (1x FLOPs here), 297k vs 1,040k parameters on IMDB, 1.12M vs 4.08M on CoLA; "
    "5-step ECE / NLL: " + "; ".join(
        f"{n_} {NL[k]['ours_d1_n5']['ECE'][0]:.2f} / {NL[k]['ours_d1_n5']['NLL'][0] / 10:.3f}" for n_, k in NSETS) +
    ". Three steps (fewer than blocks): CoDeS agreement " + ", ".join(
        f"{n_} {NL[k]['exp5i_n3']['agree'][0]:.1f}%" for n_, k in NSETS) + "."))


def nv(k, m, c, nd=1, sc=1.0):
    v = NL[k][m][c]
    return f"{rnd(v[0] * sc, nd)} ± {rnd(v[1] * sc, nd)}"


rows = []
for n_, k in NSETS:
    for lab, m in (("Baseline", "teacher"), ("DIRECTOR (labels)", "director"), ("CoDeS*", "exp5i_n5")):
        rows.append([n_ if m == "teacher" else "", lab, nv(k, m, "Acc."), DASH if m == "teacher" else nv(k, m, "agree"),
                     nv(k, m, "ECE"), nv(k, m, "NLL", 2, 0.1)])
table(s, 0.56, 1.45, [1.15, 1.9, 1.3, 1.4, 1.3, 1.35], ["", "Model", "Acc (%)", "Agree (%)", "ECE (%)", "NLL"], rows,
      highlight=(2, 5, 8), size=12, row_h=0.38, name="NLP table", left=(1,))
textbox(s, 0.56, 5.4, 8.4, 0.95, [
    "5-block Transformers, all blocks compiled, 5 Euler steps, 5 seeds. Agree = same prediction as the baseline.",
    "* CoDeS here also has a time modulation (adaLN) per weight set; the ImageNet model does not."],
    size=12, color=GRAY, space_after=2)
srows = [[n_, lab] + [fmt(NL[k][f"{m}_n{n}"]["agree"][0], 1) for n in (5, 10, 40)]
         for n_, k in NSETS[:2] for lab, m in (("CoDeS*", "exp5i"), ("Shared", "ours_d1"))]
for i in (1, 3):
    srows[i][0] = ""
table(s, 9.25, 1.45, [0.72, 0.98, 0.64, 0.64, 0.64], ["Agree", "N steps", "5", "10", "40"], srows, highlight=(0, 2),
      size=11, row_h=0.34, name="NLP steps table", left=(1,))
de = [sum(NL[k]["paired"]["ECE"]) / 5 for _, k in NSETS]
assert max(abs(v) for v in de) < 0.2 and all(NL[k]["director"]["ECE"][0] < NL[k]["exp5i_n5"]["ECE"][0] for _, k in NSETS)
textbox(s, 9.25, 3.4, 3.62, 3.2, [
    [("Faithful: ", {"bold": True}),
     (f"{fmt(min(NL[k]['exp5i_n5']['agree'][0] for _, k in NSETS), 1)}% agreement or more; "
      f"still {fmt(min(NL[k]['exp5i_n40']['agree'][0] for _, k in NSETS[:2]), 1)}% or more at 40 steps.", {})],
    [("No calibration gain: ", {"bold": True}),
     (f"ECE changes by {sgn(de[0], 2)} / {sgn(de[1], 2)} / {sgn(de[2], 2)} pts. DIRECTOR has the lower ECE and NLL, "
      "with 10–15% of predictions changed.", {})],
    [("Shared network is enough here: ", {"bold": True}),
     ("similar agreement with about 3.5× fewer parameters, unlike on ImageNet.", {})],
], size=12, space_after=7)

# ================================================================== slide 7: how the uncertainty is produced
s = new_slide("UQ today: calibrated softmax at the endpoint", 9, notes=(
    "The flow is deterministic: the same image always gives the same x(1). The predictive over labels is the ViT head's "
    "softmax at x(1), computed with the 12 Euler steps the field was trained for (one step per block). This is not U(x) of "
    "Thrust 1, Eq. 6, which is the law of x(1) under the SDE of Eq. 5; with g = 0 that law is a single point. "
    "Nothing is sampled and no post-hoc temperature is used. Overconfidence = mean max-softmax "
    "minus accuracy on ImageNet-C, per severity (75k images each). ViT: " +
    ", ".join(f"{e['conf'] - e['acc']:+.1f}" for e in CS.get("vit", [])) + "; ViT + TS: " +
    ", ".join(f"{e['conf_ts'] - e['acc']:+.1f}" for e in CS.get("vit", [])) + "; no FM: " +
    ", ".join(f"{e['conf'] - e['acc']:+.1f}" for e in CS.get("r2", [])) + "; CoDeS: " +
    ", ".join(f"{e['conf'] - e['acc']:+.1f}" for e in CS.get("codes", [])) + " (points, severity 1 to 5). ECE per "
    "severity, ViT / ViT + TS / CoDeS: " + "; ".join(
        f"s{j + 1} {CS['vit'][j]['ece']:.2f} / {CS['vit'][j]['ece_ts']:.2f} / {CS['codes'][j]['ece']:.2f}" for j in range(5))
    if "codes" in CS else ""))
src = T[1]
ys = [1.5, 3.05, 4.6]
boxes = [("Input", "x(0) = patch embedding of x", LIGHT), ("Compiled flow, 12 Euler steps", "dx/dt = F(x, t),  t ∈ [0, 1]", HL),
         ("Predictive over labels", "softmax( head( x(1) ) )", LIGHT)]
for (t1, t2, fill), yy in zip(boxes, ys):
    bx = clone(find(src, "Idea box 1"), s, 0.56, yy, 4.6, 1.15)
    bx.fill.fore_color.rgb = RGBColor.from_string(fill)
    textbox(s, 0.7, yy + 0.08, 4.32, 0.45, [t1], size=16, bold=True, align="ctr", space_after=0,
            proto=find(src, "TextBox 5"))
    textbox(s, 0.7, yy + 0.55, 4.32, 0.5, [t2], size=15, bold=True, color=TEAL, align="ctr", space_after=0,
            proto=find(src, "TextBox 6"))
textbox(s, 0.56, 5.9, 4.6, 0.8, [
    "No noise yet (g = 0): x(1) is one point, not a distribution. The SDE of Eq. 5–6 is the next step."],
    size=12, color=GRAY, space_after=0)
for yy in (2.70, 4.25):
    ar = clone(find(src, "Arrow 1"), s, 2.68, yy, 0.36, 0.30)
    ar.rotation = 90
sev_series = []
if "vit" in CS and "codes" in CS:
    sev_series = [("ViT", [e["conf"] - e["acc"] for e in CS["vit"]], SLATE),
                  ("ViT + TS (labels)", [e["conf_ts"] - e["acc"] for e in CS["vit"]], ORANGE)]
    if "r2" in CS:
        sev_series.append(("Self-distillation, no FM", [e["conf"] - e["acc"] for e in CS["r2"]], PALE))
    sev_series.append(("CoDeS", [e["conf"] - e["acc"] for e in CS["codes"]], TEAL))
    chart(s, XL_CHART_TYPE.LINE_MARKERS, 5.55, 1.45, 7.3, 3.55, ["1", "2", "3", "4", "5"],
          [(a, b) for a, b, _ in sev_series], [c for _, _, c in sev_series],
          "Overconfidence on ImageNet-C (confidence − accuracy, pts) vs severity", y_min=0, num_fmt="0",
          labels_for=(len(sev_series) - 1,))
v0, v4 = CS["vit"][0], CS["vit"][4]
c0, c4 = CS["codes"][0], CS["codes"][4]
ts_slope = (v4["conf_ts"] - v4["acc"]) - (v0["conf_ts"] - v0["acc"])
txt = [
    [("Shift-adaptive: ", {"bold": True}),
     (f"from severity 1 to 5 the ViT's overconfidence grows {sgn(v4['conf'] - v4['acc'] - (v0['conf'] - v0['acc']))} pts, "
      f"CoDeS's {sgn(c4['conf'] - c4['acc'] - (c0['conf'] - c0['acc']))}. A global temperature lowers the curve but it "
      f"still grows {sgn(ts_slope)}; without FM the curve stays near the ViT's.", {})],
    [("Cost: ", {"bold": True}), ("one pass at the ViT's FLOPs; no sampling, no labels, no post-hoc temperature.", {})],
]
textbox(s, 5.55, 5.1, 7.3, 1.35, txt, size=13, space_after=6)

# ================================================================== slide 8: what holds, what does not
s = new_slide("What holds, what does not", 10)
src = T[7]
for nm in ["Holds card", "Oval 6", "TextBox 7", "Open / against card", "Oval 10", "TextBox 11"]:
    clone(find(src, nm), s)
a48 = sweep("codes", 48)
i48 = sweep("init", 48)
slope_v = (CS["vit"][4]["conf"] - CS["vit"][4]["acc"]) - (CS["vit"][0]["conf"] - CS["vit"][0]["acc"])
slope_c = (CS["codes"][4]["conf"] - CS["codes"][4]["acc"]) - (CS["codes"][0]["conf"] - CS["codes"][0]["acc"])
holds = [
    "No added parameters: the ViT's own weights interpolated in depth; read at the 12 blocks it is again a ViT-B/16.",
    f"Straighter flow: of the 30k-step models, CoDeS degrades least between the blocks (24 Euler steps: "
    f"{fmt(sweep('init', 24), 1)}% untrained "
    f"→ {fmt(sweep('codes', 24), 1)}%"
    + (f"; 48: {fmt(i48, 1)}% → {fmt(a48, 1)}%)." if a48 is not None and i48 is not None else ")."),
    f"Label-free calibration: T* {fmt(TT['vit'], 2)} → {fmt(TT['codes'], 2)}; ECE below the ViT on {sets_txt(evb)}, "
    f"below ViT + TS on {join(eb)}.",
    f"Shift-adaptive confidence: overconfidence grows {sgn(slope_c)} instead of {sgn(slope_v)} pts from ImageNet-C "
    "severity 1 to 5; not seen without FM.",
]
if len(SEEDS) >= 2:
    m_, s_ = seed_stats(lambda k: TE[k]["ece"])
    ma, sa = seed_stats(lambda k: TE[k]["acc"])
    holds.append(f"{len(SEEDS)} training seeds: test ECE {fmt(m_, 2)} ± {fmt(s_, 2)}, top-1 {fmt(ma, 2)} ± {fmt(sa, 2)}.")
r2_dc = bget("c", "r2", "acc") - bget("c", "vit", "acc")
opens = [
    f"No accuracy gain: test {ci_txt(BT['test']['vit']['acc'], 2)}, ImageNet-A {ci_txt(BT['a']['vit']['acc'])} pts; on A, "
    "ViT + TS also has the better NLL and ECE.",
    f"The no-FM control beats CoDeS on accuracy ({sgn(-BT['test']['r2']['acc'][0])} test, "
    f"{sgn(-BT['c']['r2']['acc'][0])} ImageNet-C) and NLL ({join(nw2)}); CoDeS is better calibrated on {sets_txt(rb)}.",
    f"OOD by entropy is mixed: DTD {sgn(OOD['codes']['dtd']['auroc'] - OOD['vit']['dtd']['auroc'])}, ImageNet-O "
    f"{sgn(OOD['codes']['imagenet_o']['auroc'] - OOD['vit']['imagenet_o']['auroc'])} AUROC vs the ViT.",
    (f"Solver dependence is mostly removed by the rollout, not by FM: a 5k-step multi-step fine-tune gives "
     f"{fmt(sweep('codes_ms', 48), 1)}% at 48 steps (CoDeS {fmt(a48, 1)}%"
     + (f"; {len(MS_SEEDS)} seeds: {fmt(ms_m48, 1)} ± {fmt(ms_s48, 1)}), and " if ms_m48 is not None else "), and ")
     + f"{fmt(sweep('r2_ms', 48), 1)}% without FM" + (" (one seed)." if ms_m48 is not None else "; one seed.")
     if R2MS and sweep("r2_ms", 48) >= sweep("codes_ms", 48) - 1.0 else
     f"Not solver-free by FM alone: 48 Euler steps give {fmt(a48, 1)}% (12 steps: {fmt(sweep('codes', 12), 1)}%); "
     f"a 5k-step multi-step fine-tune gives {fmt(sweep('codes_ms', 48), 1)}% "
     f"(12 steps: {fmt(sweep('codes_ms', 12), 1)}%), one seed"
     + (f"; the no-FM control with the same fine-tune: {fmt(sweep('r2_ms', 48), 1)}%." if R2MS else ".") if MS else
     f"Not solver-free: 48 Euler steps give {fmt(a48, 1)}% (12 steps: {fmt(sweep('codes', 12), 1)}%); the exact flow "
     "is not yet the ViT."),
    "Not general yet: no ECE gain on NLP; on CIFAR-10 not straighter and −0.6% top-1.",
]
textbox(s, 0.86, 2.45, 5.46, 3.55, holds, size=13, space_after=8)
textbox(s, 7.11, 2.45, 5.46, 3.55, opens, size=13, space_after=8)
nb = clone(find(src, "TextBox 4"), s)
set_text(nb, [[("Next: ", {"bold": True, "color": TEAL}),
               (("multi-step rollouts from the start (seeds) and their UQ; why calibration does not improve on NLP; the SDE of Eq. 5." if ms_ok else
                 "map the straightness–fidelity trade-off (FM weight vs rollout); CIFAR-10; then the SDE of Eq. 5, "
                 "not used yet."), {"bold": False, "color": DARK})]])

# ------------------------------------------------------------------ drop the old content slides (keep the title slide)
sld = prs.slides._sldIdLst
for sid in list(sld)[1:8]:
    prs.part.drop_rel(sid.rId)
    sld.remove(sid)
prs.save(OUT)
print("saved", OUT, "slides:", len(prs.slides))
