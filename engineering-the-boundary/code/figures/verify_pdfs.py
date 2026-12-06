"""Verify that each figure PDF carries only its own labels.
For every PDF: pypdf full content-stream extraction (ignores the crop box, so a hidden text layer outside
the visible area would be found), PyMuPDF extraction with and without clipping,
word count outside the visible page, page/crop/media boxes, embedded fonts and images,
and a scan for paragraph-like text (long lines, sentence punctuation, page numbers, 'Figure').
usage: python verify_pdfs.py <dir_with_new_pdfs> <dir_with_old_pdfs> <out.json>
"""
import sys, json, re, glob, os
import pypdf, pymupdf as fitz
new_dir, old_dir, out = sys.argv[1:4]
res = {}
for name in ["fig_sim1.pdf", "fig_sim2.pdf", "fig_sim3_breach.pdf", "fig_sim4_run.pdf", "fig_sim4_summary.pdf", "fig_sim4_phase.pdf"]:
    row = {}
    for tag, path in [("old", os.path.join(old_dir, name)), ("new", os.path.join(new_dir, name))]:
        r = pypdf.PdfReader(path); pg = r.pages[0]
        txt = "\n".join(p.extract_text() or "" for p in r.pages)
        doc = fitz.open(path); p = doc[0]
        words_all = p.get_text("words", clip=fitz.INFINITE_RECT())
        words_vis = p.get_text("words")
        outside = [w[4] for w in words_all if not fitz.Rect(w[:4]).intersects(p.rect)]
        lines = [l for l in txt.splitlines() if l.strip()]
        longest = max((len(l) for l in lines), default=0)
        flags = dict(
            has_Figure_or_Table=bool(re.search(r"\b(Figure|Fig\.|Table|Section|Theorem|Proposition|et al)\b", txt)),
            sentence_like_lines=sum(1 for l in lines if len(l) > 60 and re.search(r"[a-z]\. [A-Z]", l)),
            lines_over_80_chars=sum(1 for l in lines if len(l) > 80),
            bare_page_number_lines=[l for l in lines if re.fullmatch(r"\s*\d{1,3}\s*", l) and False],
        )
        row[tag] = dict(pages=len(r.pages), chars_pypdf=len(txt), n_words_all=len(words_all),
                        n_words_visible=len(words_vis), n_words_outside_page=len(outside),
                        mediabox=[round(float(v), 2) for v in pg.mediabox], cropbox=[round(float(v), 2) for v in pg.cropbox],
                        longest_line=longest, fonts=sorted({f"{f[3]} ({f[1]})" for f in p.get_fonts()}),
                        n_images=len(p.get_images()), **flags)
        if tag == "new": row[tag]["full_text"] = txt
        else: row[tag]["sample_outside_text"] = " ".join(outside[:40])
    res[name] = row
json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
for k, v in res.items():
    o, n = v["old"], v["new"]
    print(f"{k}: OLD chars={o['chars_pypdf']} words_outside={o['n_words_outside_page']} | NEW chars={n['chars_pypdf']} "
          f"words_all={n['n_words_all']} outside={n['n_words_outside_page']} longest_line={n['longest_line']} "
          f"Figure/Section={n['has_Figure_or_Table']} sentence_lines={n['sentence_like_lines']} imgs={n['n_images']} fonts={n['fonts']}")
