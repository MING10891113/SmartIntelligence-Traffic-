"""Build the IN312 final report from the IEEE A4 Word template and content.py.
usage (from the repo root):
    python docs/report/ieee/build.py docs/report/ieee/ieee_template_a4.docx docs/report/IN312_final_report.docx
"""
import copy, re, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
import content as C

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def make_fig2(out):
    names = ["accident_tree.jpg", "fallen_tree.jpg", "animal_nara_deer.jpg", "web_console.jpg"]
    pw, ph, gap = 960, 540, 16
    canvas = Image.new("RGB", (2 * pw + gap, 2 * ph + gap), "white")
    font = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf", 44)
    for i, n in enumerate(names):
        im = Image.open(REPO / "docs/images" / n).convert("RGB")
        w, h = im.size
        if abs(w / h - 16 / 9) > 0.01:  # centre-crop to 16:9
            nh = int(w * 9 / 16)
            top = (h - nh) // 2
            im = im.crop((0, top, w, top + nh))
        im = im.resize((pw, ph), Image.LANCZOS)
        x, y = (i % 2) * (pw + gap), (i // 2) * (ph + gap)
        canvas.paste(im, (x, y))
        d = ImageDraw.Draw(canvas)
        lab = "(%s)" % "abcd"[i]
        d.rectangle((x + 10, y + 10, x + 92, y + 64), fill="white")
        d.text((x + 16, y + 12), lab, fill="black", font=font)
    canvas.save(out, quality=92)


# ---------- citations ----------
order = []


def cite(text):
    def rep(m):
        keys = [k.strip().lstrip("@") for k in m.group(1).split(",")]
        nums = []
        for k in keys:
            if k not in C.REFS:
                raise KeyError(k)
            if k not in order:
                order.append(k)
            nums.append(order.index(k) + 1)
        nums = sorted(set(nums))
        runs, cur = [], [nums[0]]
        for n in nums[1:]:
            if n == cur[-1] + 1:
                cur.append(n)
            else:
                runs.append(cur); cur = [n]
        runs.append(cur)
        parts = []
        for r in runs:
            if len(r) >= 3:
                parts.append("[%d]–[%d]" % (r[0], r[-1]))
            else:
                parts.extend("[%d]" % n for n in r)
        return ", ".join(parts)
    return re.sub(r"\[(@[^\]]+)\]", rep, text)


# ---------- helpers ----------
_STY = {}


def sty(doc, name):
    if not _STY:
        for s in doc.styles:
            _STY[s.element.name_val] = s
    return _STY[name]


def para_before(anchor_el, doc, text="", style=None):
    p = doc.add_paragraph(text, style=sty(doc, style) if style else None)
    anchor_el.addprevious(p._p)
    return p


def cell_borders(cell):
    tcPr = cell._tc.get_or_add_tcPr()
    b = OxmlElement("w:tcBorders")
    for side in ("top", "left", "bottom", "right"):
        e = OxmlElement("w:" + side)
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "2"); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000")
        b.append(e)
    tcPr.append(b)
    va = OxmlElement("w:vAlign"); va.set(qn("w:val"), "center"); tcPr.append(va)


def add_table(doc, anchor_el, key):
    spec = C.TABLES[key]
    caption, widths, head, body = spec[:4]
    note = spec[4] if len(spec) > 4 else None
    para_before(anchor_el, doc, cite(caption), "table head").paragraph_format.keep_with_next = True
    rows = head + body
    t = doc.add_table(rows=len(rows), cols=len(widths))
    t.alignment = 1
    tblPr = t._tbl.tblPr
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
    for gc, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(w))
    for ri, row in enumerate(rows):
        tr = t.rows[ri]
        trPr = tr._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit"); trPr.append(cs)
        if ri < len(head):
            th = OxmlElement("w:tblHeader"); trPr.append(th)
        for ci, txt in enumerate(row):
            c = tr.cells[ci]
            c.width = docx.shared.Twips(widths[ci])
            cell_borders(c)
            p = c.paragraphs[0]
            p.style = sty(doc, "table col head" if ri < len(head) else "table copy")
            p.add_run(cite(txt))
            if ri < len(rows) - 1:
                p.paragraph_format.keep_with_next = True
            if ri >= len(head):
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (ci > 0 and len(txt) < 12) else WD_ALIGN_PARAGRAPH.LEFT
            if ri >= len(head) and row[0] == "Total":
                for r in p.runs: r.bold = True
    anchor_el.addprevious(t._tbl)
    if note:
        fp = para_before(anchor_el, doc, cite(note), "table footnote")
        pPr = fp._p.get_or_add_pPr()
        numPr = OxmlElement("w:numPr")
        il = OxmlElement("w:ilvl"); il.set(qn("w:val"), "0"); numPr.append(il)
        ni = OxmlElement("w:numId"); ni.set(qn("w:val"), "0"); numPr.append(ni)
        pPr.insert(1, numPr)
        fp.paragraph_format.space_after = Pt(8)
    else:
        para_before(anchor_el, doc, "", "Normal").paragraph_format.space_after = Pt(2)


def add_figure(doc, anchor_el, key):
    fn, width, cap = C.FIGURES[key]
    p = para_before(anchor_el, doc, "", "Normal")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(HERE / fn), width=Inches(width))
    para_before(anchor_el, doc, cite(cap), "figure caption")


def main(tpl, out):
    make_fig2(HERE / "fig2.jpg")
    doc = docx.Document(tpl)
    body = doc.element.body
    els = list(body.iterchildren())
    P = lambda i: docx.text.paragraph.Paragraph(els[i], doc)

    # title
    t = P(0)
    for r in list(t.runs): r._r.getparent().remove(r._r)
    t.add_run(C.TITLE)

    # authors: a borderless table, one column per author, in the section ending at paragraph 10
    sect_auth = els[10]
    cols = sect_auth.find(".//" + W + "cols")
    cols.set(qn("w:num"), "1")
    at = doc.add_table(rows=1, cols=len(C.AUTHORS))
    at.alignment = 1
    for i, (name, sid) in enumerate(C.AUTHORS):
        c = at.rows[0].cells[i]
        c.width = docx.shared.Twips(10120 // len(C.AUTHORS))
        p = c.paragraphs[0]
        p.style = sty(doc, "Author")
        r = p.add_run()
        for j, ln in enumerate([x for x in [name, "Student ID " + sid, C.DEPT, C.ORG, C.CITY] if x]):
            if j: r.add_break()
            r.add_text(ln)
    sect_auth.addprevious(at._tbl)
    for i in [1, 2, 4, 5, 6, 7, 8, 9, 11, 12, 13]:
        body.remove(els[i])
    # body: drop sample content 14..94, insert ours before the two-column section end (95)
    anchor = els[95]
    for i in range(14, 95):
        body.remove(els[i])

    para_before(anchor, doc, "", "Abstract")
    ab = anchor.getprevious()
    abp = docx.text.paragraph.Paragraph(ab, doc)
    abp.paragraph_format.space_before = Pt(14)
    r = abp.add_run("Abstract—"); r.bold = True; r.italic = True
    r = abp.add_run(cite(C.ABSTRACT)); r.bold = True
    kp = para_before(anchor, doc, "", "Keywords")
    r = kp.add_run("Keywords—"); r.bold = True; r.italic = True
    r = kp.add_run(C.KEYWORDS); r.bold = True; r.italic = True

    for blk in C.BODY:
        kind = blk[0]
        if kind == "h1":
            para_before(anchor, doc, blk[1], "Heading 1")
        elif kind == "h2":
            para_before(anchor, doc, blk[1], "Heading 2")
        elif kind == "p":
            txt = cite(blk[1])
            m = re.match(r"^(Track stitching|Truncation check|Frame-freeze check|Pre-processing|Larger detector and tiling|Speed)\. ", txt)
            p = para_before(anchor, doc, "", "Body Text")
            if m:
                r = p.add_run(m.group(1) + "."); r.italic = True
                p.add_run(txt[len(m.group(1)) + 1:])
            else:
                p.add_run(txt)
        elif kind == "bullets":
            for b in blk[1]:
                para_before(anchor, doc, cite(b), "bullet list")
        elif kind == "eq":
            ep = para_before(anchor, doc, "", "equation")
            r = ep.add_run("\t%s\t(%d)" % (blk[1], blk[2]))
            r.font.name = "Times New Roman"; r.italic = False
            rf = r._r.rPr.rFonts
            for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"): rf.set(qn(a), "Times New Roman")
        elif kind == "table":
            add_table(doc, anchor, blk[1])
        elif kind == "figure":
            add_figure(doc, anchor, blk[1])
        else:
            raise ValueError(kind)

    para_before(anchor, doc, "Acknowledgment", "Heading 5")
    para_before(anchor, doc, C.ACK, "Body Text")
    para_before(anchor, doc, "References", "Heading 5")
    unused = [k for k in C.REFS if k not in order]
    if unused:
        raise SystemExit("uncited references: %s" % unused)
    for k in order:
        para_before(anchor, doc, C.REFS[k], "references")

    for sec in doc.sections:
        for f in (sec.footer, sec.first_page_footer, sec.even_page_footer):
            for fp in f.paragraphs:
                for r in fp.runs: r.text = ""
    doc.core_properties.title = C.TITLE
    doc.core_properties.author = ", ".join(a for a, _ in C.AUTHORS)
    doc.save(out)
    print("references:", len(order))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
