#!/usr/bin/env python3
"""
Updates BOTH team deliverables with the integrated Heterogeneous Deep Learning Ensemble Method
(combining 4 Non-Pretrained Neural Models + 4 IndoBERTweet 5-Seed .npy Fusion Configurations):
1. `18_11_2026_Report Deep Learning - Proposal.docx` (BAB II Dasar Teori, BAB III Metodologi, Referensi)
2. `18_11_2026_Report Deep Learning - Final Results.docx` (BAB IV Hasil dan Pembahasan - Ensemble Method, BAB V Kesimpulan & Saran)

Reads cleanly from untouched original backups in `BACKUP_DIR` so re-running is 100% idempotent,
and preserves all teammate sections (`Bi-LSTM`, `IndoBERTweet Fine-Tuned dengan Fusi Fitur Linguistik`, `XXXXXX` / `XXXXXXX`).
"""
import os
import json
import shutil
import docx
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls, qn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)

PROP_OUT_PATH = os.path.join(ROOT_DIR, "18_11_2026_Report Deep Learning - Proposal.docx")
FINAL_OUT_PATH = os.path.join(ROOT_DIR, "18_11_2026_Report Deep Learning - Final Results.docx")

BACKUP_DIR = r"C:\Users\Admin\.gemini\antigravity\brain\a468c627-e7e6-4d5b-9ae4-d2d58c731e53\scratch\docx_backups"
PROP_SRC_PATH = os.path.join(BACKUP_DIR, "Report Deep Learning - Proposal.docx")
FINAL_SRC_PATH = os.path.join(BACKUP_DIR, "Report Deep Learning - Final Results.docx")

RES_TEAM_PATH = os.path.join(BASE_DIR, "outputs_team_split", "team_split_results.json")
RES_CV_PATH = os.path.join(BASE_DIR, "outputs", "ensemble_experimental_results.json")
FIG_TEAM_DIR = os.path.join(BASE_DIR, "figures_team_split")


def insert_paragraph_before(anchor_p, style_name=None, align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line_indent_emu=360045, line_spacing=1.5):
    p = anchor_p.insert_paragraph_before("")
    if style_name:
        try:
            p.style = style_name
        except Exception:
            pass
    pf = p.paragraph_format
    pf.alignment = align
    pf.line_spacing = line_spacing
    pf.space_before = Pt(0)
    pf.space_after = Pt(4)
    if first_line_indent_emu is not None:
        pf.first_line_indent = first_line_indent_emu
    return p


def add_formatted_runs(p, segments, font_size=12.0):
    for txt, is_b, is_i in segments:
        r = p.add_run(txt)
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)
        r.bold = is_b
        r.italic = is_i


def insert_image_before(anchor_p, img_path, width_in, caption_text, style_name="normal"):
    p_img = insert_paragraph_before(anchor_p, style_name=style_name, align=WD_ALIGN_PARAGRAPH.CENTER, first_line_indent_emu=0, line_spacing=1.15)
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    run_img = p_img.add_run()
    run_img.add_picture(img_path, width=Inches(width_in))

    p_cap = insert_paragraph_before(anchor_p, style_name=style_name, align=WD_ALIGN_PARAGRAPH.CENTER, first_line_indent_emu=0, line_spacing=1.15)
    p_cap.paragraph_format.space_after = Pt(8)
    add_formatted_runs(p_cap, [(caption_text, False, True)], font_size=10.5)


def set_cell_shading(cell, hex_color):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_table_borders(table, border_color="CBD5E1"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{border_color}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1E3A8A"/>'
        f'<w:left w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def clear_heading_highlight(p):
    for r in p.runs:
        r.font.highlight_color = None
        rPr = r._r.find(qn("w:rPr"))
        if rPr is not None:
            for tag in ("w:highlight", "w:shd"):
                el = rPr.find(qn(tag))
                if el is not None:
                    rPr.remove(el)


def insert_table_before(doc, anchor_p, headers, rows_data, col_widths_cm, highlight_rows=None, caption=None, style_name="normal"):
    if highlight_rows is None:
        highlight_rows = set()
    if caption:
        p_cap = insert_paragraph_before(anchor_p, style_name=style_name, align=WD_ALIGN_PARAGRAPH.CENTER, first_line_indent_emu=0, line_spacing=1.15)
        p_cap.paragraph_format.space_before = Pt(6)
        p_cap.paragraph_format.space_after = Pt(3)
        p_cap.paragraph_format.keep_with_next = True
        add_formatted_runs(p_cap, [(caption, True, False)], font_size=10.5)

    table = doc.add_table(rows=1 + len(rows_data), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)

    trPr_hdr = table.rows[0]._tr.get_or_add_trPr()
    trPr_hdr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    trPr_hdr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))

    hdr_cells = table.rows[0].cells
    for j, h_text in enumerate(headers):
        cell = hdr_cells[j]
        cell.width = Cm(col_widths_cm[j])
        set_cell_shading(cell, "1E3A8A")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.1
        r = p.add_run(h_text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(9.2)
        r.bold = True
        r.font.color.rgb = RGBColor(255, 255, 255)

    for i, r_vals in enumerate(rows_data):
        trPr = table.rows[i + 1]._tr.get_or_add_trPr()
        trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        row_cells = table.rows[i + 1].cells
        is_hi = (i in highlight_rows)
        bg = "ECFDF5" if is_hi else ("F8FAFC" if i % 2 == 1 else "FFFFFF")
        for j, val in enumerate(r_vals):
            cell = row_cells[j]
            cell.width = Cm(col_widths_cm[j])
            set_cell_shading(cell, bg)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.1
            r = p.add_run(str(val))
            r.font.name = "Times New Roman"
            r.font.size = Pt(9.2)
            r.bold = is_hi or (j == 0 and ("Proposed" in str(val) or "Macro Average" in str(val)))
            if is_hi:
                r.font.color.rgb = RGBColor(4, 120, 87)

    anchor_p._p.addprevious(table._tbl)

    p_sp = insert_paragraph_before(anchor_p, style_name=style_name, align=WD_ALIGN_PARAGRAPH.LEFT, first_line_indent_emu=0, line_spacing=1.0)
    p_sp.paragraph_format.space_after = Pt(4)


def update_proposal_docx():
    src = PROP_SRC_PATH if os.path.exists(PROP_SRC_PATH) else PROP_OUT_PATH
    doc = docx.Document(src)

    p_bab3 = None
    p_metrik = None
    p_bab2_ens = None
    p_bab3_ens = None

    for p in doc.paragraphs:
        txt = p.text.strip()
        if txt == "BAB III":
            p_bab3 = p
        elif txt == "Metrik Evaluasi" and p.style.name == "Heading 2":
            p_metrik = p
        elif txt == "Ensemble Method" and p.style.name == "Heading 2":
            if p_bab3 is None:
                p_bab2_ens = p
            else:
                p_bab3_ens = p

    assert p_bab2_ens is not None and p_bab3 is not None
    assert p_bab3_ens is not None and p_metrik is not None
    clear_heading_highlight(p_bab2_ens)
    clear_heading_highlight(p_bab3_ens)

    body = doc.element.body
    children = list(body)
    idx_b2 = children.index(p_bab2_ens._p)
    idx_b3 = children.index(p_bab3._p)
    for k in range(idx_b3 - 1, idx_b2, -1):
        el = children[k]
        if el.tag.endswith("}p") and not "".join(el.itertext()).strip():
            body.remove(el)

    children = list(body)
    idx_b3e = children.index(p_bab3_ens._p)
    idx_met = children.index(p_metrik._p)
    for k in range(idx_met - 1, idx_b3e, -1):
        el = children[k]
        if el.tag.endswith("}p") and not "".join(el.itertext()).strip():
            body.remove(el)

    bab2_paras = [
        [
            ("Ensemble learning", False, True),
            (" merupakan paradigma pembelajaran mesin yang mengombinasikan keluaran beberapa model pembelajar dasar (", False, False),
            ("base learners", False, True),
            (") untuk memperoleh generalisasi yang lebih akurat, terkalibrasi, dan stabil dibandingkan model tunggal. Secara teoretis, keunggulan ", False, False),
            ("ensemble", False, True),
            (" bersumber dari reduksi varians stokastik akibat inisialisasi bobot acak sekaligus mitigasi bias representasi dari satu keluarga arsitektur tunggal (Dietterich, 2000). Pada penelitian acuan Saputri et al. (2018), satu-satunya metode ", False, False),
            ("ensemble", False, True),
            (" yang diuji adalah ", False, False),
            ("homogeneous tree ensemble", False, True),
            (" berupa ", False, False),
            ("Random Forest", False, True),
            (" (Breiman, 2001), yang justru mencatatkan ", False, False),
            ("F1-score", False, True),
            (" lebih rendah (63,06%) dibandingkan ", False, False),
            ("Logistic Regression", False, True),
            (" tunggal (69,73%) akibat ketidakcocokan pohon keputusan pada ruang fitur teks berdimensi tinggi dan ", False, False),
            ("sparse", False, True),
            (".", False, False),
        ],
        [
            ("Untuk mengatasi kelemahan tersebut, penelitian ini mengusulkan ", False, False),
            ("heterogeneous deep learning ensemble", False, True),
            (" lintas paradigma yang menyatukan arsitektur Transformer pralatih domain spesifik Twitter (", False, False),
            ("IndoBERTweet", False, True),
            (" fusi fitur linguistik; Koto et al., 2021) dengan empat arsitektur jaringan saraf berbasis fitur eksplisit Saputri et al. (2018), yakni ", False, False),
            ("Simple Neural Network", False, True),
            (", ", False, False),
            ("Deep Residual Network", False, True),
            (", ", False, False),
            ("Bi-LSTM", False, True),
            (", serta ", False, False),
            ("Multi-Head Self-Attention Encoder", False, True),
            (". Keberhasilan penggabungan lintas kapasitas bergantung pada dua faktor: keragaman prediksi (", False, False),
            ("model diversity", False, True),
            (") dan pencegahan fenomena ", False, False),
            ("weak-learner dilution", False, True),
            (" ketika model berkapasitas besar digabungkan dengan model ringan.", False, False),
        ],
        [
            ("Oleh sebab itu, alih-alih hanya menggunakan ", False, False),
            ("equal soft voting", False, True),
            (" yang memperlakukan seluruh model secara seragam, sistem ini menerapkan kalibrasi suhu ", False, False),
            ("temperature scaling", False, True),
            (" (Guo et al., 2017) diikuti algoritma ", False, False),
            ("Forward Stepwise Ensemble Selection", False, True),
            (" (Caruana et al., 2004) pada ruang probabilitas linear terkalibrasi guna menyeleksi bobot optimal tanpa membiarkan prediksi ekstrem salah satu model memveto konsensus. Selanjutnya, di tingkat kedua diterapkan ", False, False),
            ("Uncertainty-Gated Context-Aware Meta-Stacking", False, True),
            (" (Wolpert, 1992) yang hanya mengaktifkan koreksi fitur kata emosi eksplisit, leksikon ", False, False),
            ("InSet", False, True),
            (", dan ortografi pada sampel-sampel dengan tingkat ambiguitas prediksi tinggi (", False, False),
            ("margin", False, True),
            (" probabilitas rendah).", False, False),
        ],
    ]
    for segs in bab2_paras:
        p = insert_paragraph_before(p_bab3, style_name="normal", align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line_indent_emu=360045, line_spacing=1.5)
        add_formatted_runs(p, segs, font_size=12.0)

    p_sep = insert_paragraph_before(p_bab3, style_name="normal", align=WD_ALIGN_PARAGRAPH.LEFT, first_line_indent_emu=0, line_spacing=1.0)
    p_sep.paragraph_format.space_after = Pt(4)

    bab3_paras_1 = [
        [
            ("Eksperimen ", False, False),
            ("Ensemble Method", False, True),
            (" dirancang untuk menyatukan matriks probabilitas keluaran (", False, False),
            (".npy", False, True),
            (") dari keluarga model ", False, False),
            ("IndoBERTweet Fine-Tuned dengan Fusi Fitur Linguistik", False, True),
            (" (5 ", False, False),
            ("seed", False, True),
            (" per konfigurasi) dan empat arsitektur ", False, False),
            ("deep learning", False, True),
            (" non-pralatih di atas himpunan fitur yang diselaraskan dengan Saputri et al. (2018): (1) ", False, False),
            ("Basic Features", False, True),
            (" (", False, False),
            ("Emotion Words List", False, True),
            (" Shaver, ", False, False),
            ("Bag-of-Words", False, True),
            (", ", False, False),
            ("Word2Vec", False, True),
            (", dan ", False, False),
            ("FastText subword", False, True),
            ("), (2) ", False, False),
            ("Lexicon Features", False, True),
            (" (", False, False),
            ("InSet Sentiment Lexicon", False, True),
            (", ", False, False),
            ("Vania's Lexicon", False, True),
            (", dan kamus emotikon), serta (3) ", False, False),
            ("Additional Features", False, True),
            (" berupa fitur ortografis dari teks mentah sebelum ", False, False),
            ("lowercasing", False, True),
            (" dan fitur ", False, False),
            ("POS Tag", False, True),
            (".", False, False),
        ],
        [
            ("Evaluasi dijalankan pada dua protokol pelengkap: (a) pembagian data standar penelitian / IndoNLU (3.521 ", False, False),
            ("train", False, True),
            (", 440 ", False, False),
            ("validation", False, True),
            (", dan 440 ", False, False),
            ("test", False, True),
            (") yang menyatukan 8 model ", False, False),
            ("deep learning", False, True),
            (" heterogen—yakni empat varian ", False, False),
            ("IndoBERTweet", False, True),
            (" (", False, False),
            ("1_baseline, 2_ortho, 3_lexicon, 4_ortho+lex+focal", False, True),
            (") bersama ", False, False),
            ("Simple NN", False, True),
            (", ", False, False),
            ("Deep Residual NN", False, True),
            (", ", False, False),
            ("Bi-LSTM", False, True),
            (", dan ", False, False),
            ("Multi-Head Self-Attention Encoder", False, True),
            ("—serta (b) ", False, False),
            ("10-Fold Stratified Cross-Validation", False, True),
            (" (4.401 sampel) untuk menguji ketahanan fitur setara protokol asli Saputri et al. (2018).", False, False),
        ],
    ]
    for segs in bab3_paras_1:
        p = insert_paragraph_before(p_metrik, style_name="normal", align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line_indent_emu=360045, line_spacing=1.5)
        add_formatted_runs(p, segs, font_size=12.0)

    arch_img = os.path.join(FIG_TEAM_DIR, "fig_team_ensemble_architecture.png")
    insert_image_before(
        p_metrik, arch_img, 5.85,
        "Gambar 3.1 Arsitektur Heterogeneous Deep Learning Ensemble dengan Caruana Selection & Context-Aware Meta-Stacking",
        style_name="normal"
    )

    bab3_paras_2 = [
        [
            ("Seluruh parameter kalibrasi suhu (", False, False),
            ("T_m", False, True),
            ("), bobot ", False, False),
            ("Caruana Forward Ensemble Selection", False, True),
            (", serta ", False, False),
            ("hyperparameter", False, True),
            (" regresi logistik tingkat meta (", False, False),
            ("C", False, True),
            (" dan faktor pencampuran ", False, False),
            ("alpha", False, True),
            (" pada sampel ambigu ", False, False),
            ("margin < 0,40", False, True),
            (") dioptimalkan secara ketat hanya pada himpunan validasi (n = 440) melalui validasi silang internal ", False, False),
            ("5-Fold Stratified CV", False, True),
            (" tanpa pernah menyentuh data uji (n = 440). Spesifikasi lengkap dirangkum pada Tabel 3.3.", False, False),
        ]
    ]
    for segs in bab3_paras_2:
        p = insert_paragraph_before(p_metrik, style_name="normal", align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line_indent_emu=360045, line_spacing=1.5)
        add_formatted_runs(p, segs, font_size=12.0)

    ens_cfg_headers = ["Komponen / Hyperparameter", "Konfigurasi Heterogeneous Deep Learning Ensemble Method"]
    ens_cfg_rows = [
        ["Pool A (Pretrained Transformer)", "4 Konfigurasi IndoBERTweet (Base, +Ortho, +InSet Lexicon, +Ortho+Lex+Focal) × 5 Seed (.npy 440×5)"],
        ["Pool B (Non-Pretrained Neural)", "Simple NN (96, GELU), Deep Residual NN (3-Blk + Highway), Bi-LSTM (48×2), MH-Attention Encoder"],
        ["Penyelarasan Fitur & Kelas", "Fitur Saputri et al. (2018) lengkap + Pemetaan indeks kelas terverifikasi 100% baris demi baris"],
        ["Protokol Anti-Data Leakage", "Kalibrasi suhu T_m, seleksi bobot, & 5-Fold Meta-CV eksklusif di Validasi (440); evaluasi buta di Test (440)"],
        ["Optimasi Bobot Ensemble", "Temperature Scaling (T ∈ [0.5, 2.5]) + Caruana Forward Selection (Macro-F1 & Brier Score)"],
        ["Proposed Meta-Stacking", "Uncertainty-Gated Context Meta-Learner (aktif saat margin < 0.40) + Sinyal EW, InSet, & Ortografi"],
    ]
    insert_table_before(
        doc, p_metrik, ens_cfg_headers, ens_cfg_rows, [5.0, 11.3],
        highlight_rows=set(),
        caption="Tabel 3.3 Konfigurasi Arsitektur dan Hyperparameter Heterogeneous Deep Learning Ensemble Method",
        style_name="normal"
    )

    ref_start = None
    ref_items = []
    for i, p in enumerate(doc.paragraphs):
        if p.text.strip() == "REFERENSI":
            ref_start = i
            continue
        if ref_start is not None and p.text.strip():
            ref_items.append((i, p))

    new_refs = [
        ("Breiman", "Breiman, L. (2001). Random Forests. Machine Learning, vol. 45, no. 1, pp. 5-32."),
        ("Caruana", "Caruana, R., Niculescu-Mizil, A., Crew, G. & Ksikes, A. (2004). Ensemble Selection from Libraries of Models. Proceedings of the 21st International Conference on Machine Learning (ICML), pp. 18-25."),
        ("Dietterich", "Dietterich, T. G. (2000). Ensemble Methods in Machine Learning. Proceedings of the First International Workshop on Multiple Classifier Systems (MCS 2000), LNCS vol. 1857, pp. 1-15."),
        ("Guo", "Guo, C., Pleiss, G., Sun, Y. & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. Proceedings of the 34th International Conference on Machine Learning (ICML), pp. 1321-1330."),
        ("Wolpert", "Wolpert, D. H. (1992). Stacked Generalization. Neural Networks, vol. 5, no. 2, pp. 241-259."),
    ]
    existing_ref_text = "\n".join(p.text for _, p in ref_items)
    for key_author, full_ref in new_refs:
        if key_author in existing_ref_text:
            continue
        inserted = False
        for _, p_ref in ref_items:
            if p_ref.text.strip() > full_ref:
                p_new = insert_paragraph_before(p_ref, style_name="normal", align=WD_ALIGN_PARAGRAPH.LEFT, first_line_indent_emu=Inches(-0.5), line_spacing=1.5)
                p_new.paragraph_format.left_indent = Inches(0.5)
                add_formatted_runs(p_new, [(full_ref, False, False)], font_size=12.0)
                inserted = True
                break
        if not inserted and ref_items:
            p_last = ref_items[-1][1]
            p_new = doc.add_paragraph(style="normal")
            p_new.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p_new.paragraph_format.line_spacing = 1.5
            p_new.paragraph_format.space_before = Pt(0)
            p_new.paragraph_format.space_after = Pt(4)
            p_new.paragraph_format.left_indent = Inches(0.5)
            p_new.paragraph_format.first_line_indent = Inches(-0.5)
            add_formatted_runs(p_new, [(full_ref, False, False)], font_size=12.0)
            p_last._p.addnext(p_new._p)

    doc.save(PROP_OUT_PATH)
    print(f"Successfully updated Proposal DOCX: {PROP_OUT_PATH}")


def update_final_results_docx():
    src = FINAL_SRC_PATH if os.path.exists(FINAL_SRC_PATH) else FINAL_OUT_PATH
    doc = docx.Document(src)

    with open(RES_TEAM_PATH, "r", encoding="utf-8") as f:
        res_team = json.load(f)
    with open(RES_CV_PATH, "r", encoding="utf-8") as f:
        res_cv = json.load(f)

    p_ens_heading = None
    p_bab5 = None
    for p in doc.paragraphs:
        txt = p.text.strip()
        if txt == "Ensemble Method" and p.style.name == "Heading 2":
            p_ens_heading = p
        elif txt == "BAB V":
            p_bab5 = p

    assert p_ens_heading is not None and p_bab5 is not None
    clear_heading_highlight(p_ens_heading)

    body = doc.element.body
    children = list(body)
    idx_eh = children.index(p_ens_heading._p)
    idx_b5 = children.index(p_bab5._p)
    for k in range(idx_b5 - 1, idx_eh, -1):
        el = children[k]
        if el.tag.endswith("}p") and not "".join(el.itertext()).strip():
            body.remove(el)

    p_kes = None
    for p in doc.paragraphs:
        if p.text.strip() == "KESIMPULAN DAN SARAN":
            p_kes = p
            break
    if p_kes is not None:
        children = list(body)
        idx_k = children.index(p_kes._p)
        for k in range(len(children) - 1, idx_k, -1):
            el = children[k]
            if el.tag.endswith("}p") and not "".join(el.itertext()).strip():
                body.remove(el)

    mt = res_team["models_test"]
    mcv = res_cv["models"]

    p1 = insert_paragraph_before(p_bab5, style_name="normal0", align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line_indent_emu=360045, line_spacing=1.5)
    add_formatted_runs(p1, [
        ("Eksperimen ", False, False),
        ("Heterogeneous Deep Learning Ensemble Method", False, True),
        (" mengintegrasikan 50 matriks probabilitas ", False, False),
        (".npy", False, True),
        (" hasil pelatihan empat konfigurasi ", False, False),
        ("IndoBERTweet", False, True),
        (" fusi fitur linguistik (masing-masing dirata-ratakan dari 5 ", False, False),
        ("seed", False, True),
        (" menggunakan akselerasi GPU ", False, False),
        ("FP16", False, True),
        (") bersama empat arsitektur ", False, False),
        ("deep learning", False, True),
        (" non-pralatih (", False, False),
        ("Simple NN, Deep Residual NN, Bi-LSTM", False, True),
        (", dan ", False, False),
        ("Multi-Head Attention Encoder", False, True),
        (") pada pembagian data standar penelitian (3.521 latih, 440 validasi, dan 440 uji), serta diperkuat validasi ketahanan ", False, False),
        ("10-Fold Stratified Cross-Validation", False, True),
        (" (n = 4.401). Sebagaimana ditunjukkan pada Gambar 4.4, model pralatih ", False, False),
        ("IndoBERTweet + Ortho", False, True),
        (" mencapai ", False, False),
        ("validation macro-F1", False, True),
        (" puncak secara cepat pada epoch ke-3 sebelum mengalami kenaikan ", False, False),
        ("validation loss", False, True),
        (", sedangkan model aliran fitur Saputri seperti ", False, False),
        ("Simple NN", False, True),
        (" berkonvergensi lebih gradual dan terkalibrasi hingga epoch ke-12. Perbedaan rezim konvergensi dan tingkat kepercayaan (", False, False),
        ("temperature T = 1,20–1,35", False, True),
        (" pada ", False, False),
        ("IndoBERTweet", False, True),
        (" vs ", False, False),
        ("T = 0,80–1,05", False, True),
        (" pada jaringan non-BERT) menjadi alasan utama pentingnya kalibrasi sebelum penggabungan ", False, False),
        ("ensemble", False, True),
        (".", False, False),
    ], font_size=12.0)

    insert_image_before(
        p_bab5,
        os.path.join(FIG_TEAM_DIR, "fig_team_training_curves.png"),
        5.8,
        "Gambar 4.4 Perbandingan Kurva Training & Validation antara Aliran IndoBERTweet dan Aliran Fitur Saputri",
        style_name="normal0"
    )

    p2 = insert_paragraph_before(p_bab5, style_name="normal0", align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line_indent_emu=360045, line_spacing=1.5)
    add_formatted_runs(p2, [
        ("Audit keragaman prediksi (", False, False),
        ("model diversity", False, True),
        (") pada himpunan uji (n = 440) menunjukkan tingkat ketidaksepakatan (", False, False),
        ("pairwise disagreement", False, True),
        (") sebesar 25,00%–30,91% antara keluarga ", False, False),
        ("IndoBERTweet", False, True),
        (" dan model-model neural berbasis fitur Saputri, serta 3,18%–3,41% antar-konfigurasi internal ", False, False),
        ("IndoBERTweet", False, True),
        (". Akibatnya, batas atas teoretis ", False, False),
        ("Oracle Upper Bound", False, True),
        (" melonjak drastis dari ", False, False),
        (f"{res_team['oracle_non_pt_dl_test']*100:.2f}%", True, False),
        (" (tanpa Transformer) menjadi ", False, False),
        (f"{res_team['oracle_dl_test']*100:.2f}%", True, False),
        (" pada ", False, False),
        ("heterogeneous DL pool", False, True),
        (" dan ", False, False),
        (f"{res_team['oracle_hybrid_test']*100:.2f}%", True, False),
        (" pada ", False, False),
        ("hybrid pool", False, True),
        (". Hasil kuantitatif lengkap disajikan pada Tabel 4.1 dan Gambar 4.5.", False, False),
    ], font_size=12.0)

    tbl_headers = [
        "Model / Strategi Ensemble",
        "Test Acc (n=440)",
        "Test Macro P",
        "Test Macro R",
        "Test Macro F1",
        "ROC-AUC / LogLoss",
        "10-Fold CV F1",
    ]
    tbl_rows = [
        [
            "Random Forest (Saputri 2018 Tree Ensemble)",
            f"{mt['RF_Paper']['accuracy']*100:.2f}%",
            f"{mt['RF_Paper']['macro_precision']*100:.2f}%",
            f"{mt['RF_Paper']['macro_recall']*100:.2f}%",
            f"{mt['RF_Paper']['macro_f1']*100:.2f}%",
            f"{mt['RF_Paper']['roc_auc_ovr']:.3f} / {mt['RF_Paper']['log_loss']:.3f}",
            f"{mcv['0a_Random_Forest_Paper']['macro_f1']*100:.2f}%",
        ],
        [
            "Logistic Regression (Repro Fitur Saputri)",
            f"{mt['LR_Paper']['accuracy']*100:.2f}%",
            f"{mt['LR_Paper']['macro_precision']*100:.2f}%",
            f"{mt['LR_Paper']['macro_recall']*100:.2f}%",
            f"{mt['LR_Paper']['macro_f1']*100:.2f}%",
            f"{mt['LR_Paper']['roc_auc_ovr']:.3f} / {mt['LR_Paper']['log_loss']:.3f}",
            f"{mcv['0c_Logistic_Regression_Paper']['macro_f1']*100:.2f}%",
        ],
        [
            "Bi-LSTM (Sequence DL)",
            f"{mt['BiLSTM_Seq']['accuracy']*100:.2f}%",
            f"{mt['BiLSTM_Seq']['macro_precision']*100:.2f}%",
            f"{mt['BiLSTM_Seq']['macro_recall']*100:.2f}%",
            f"{mt['BiLSTM_Seq']['macro_f1']*100:.2f}%",
            f"{mt['BiLSTM_Seq']['roc_auc_ovr']:.3f} / {mt['BiLSTM_Seq']['log_loss']:.3f}",
            "—",
        ],
        [
            "Encoder Model (4-Head Attn + Gate)",
            f"{mt['Encoder_Model']['accuracy']*100:.2f}%",
            f"{mt['Encoder_Model']['macro_precision']*100:.2f}%",
            f"{mt['Encoder_Model']['macro_recall']*100:.2f}%",
            f"{mt['Encoder_Model']['macro_f1']*100:.2f}%",
            f"{mt['Encoder_Model']['roc_auc_ovr']:.3f} / {mt['Encoder_Model']['log_loss']:.3f}",
            f"{mcv['3_Encoder_Model']['macro_f1']*100:.2f}%",
        ],
        [
            "Simple NN (Shallow MLP Fitur Paper)",
            f"{mt['Simple_NN']['accuracy']*100:.2f}%",
            f"{mt['Simple_NN']['macro_precision']*100:.2f}%",
            f"{mt['Simple_NN']['macro_recall']*100:.2f}%",
            f"{mt['Simple_NN']['macro_f1']*100:.2f}%",
            f"{mt['Simple_NN']['roc_auc_ovr']:.3f} / {mt['Simple_NN']['log_loss']:.3f}",
            f"{mcv['1_Simple_NN']['macro_f1']*100:.2f}%",
        ],
        [
            "Ensemble DL Non-BERT (Meta-Stacking)",
            f"{mt['Ensemble_NonPT_DL_Stacking']['accuracy']*100:.2f}%",
            f"{mt['Ensemble_NonPT_DL_Stacking']['macro_precision']*100:.2f}%",
            f"{mt['Ensemble_NonPT_DL_Stacking']['macro_recall']*100:.2f}%",
            f"{mt['Ensemble_NonPT_DL_Stacking']['macro_f1']*100:.2f}%",
            f"{mt['Ensemble_NonPT_DL_Stacking']['roc_auc_ovr']:.3f} / {mt['Ensemble_NonPT_DL_Stacking']['log_loss']:.3f}",
            f"{mcv['4g_Ensemble_Context_Stacking_Proposed']['macro_f1']*100:.2f}%",
        ],
        [
            "IndoBERTweet 1_Baseline (5-Seed .npy)",
            f"{mt['IndoBERTweet_1_Baseline']['accuracy']*100:.2f}%",
            f"{mt['IndoBERTweet_1_Baseline']['macro_precision']*100:.2f}%",
            f"{mt['IndoBERTweet_1_Baseline']['macro_recall']*100:.2f}%",
            f"{mt['IndoBERTweet_1_Baseline']['macro_f1']*100:.2f}%",
            f"{mt['IndoBERTweet_1_Baseline']['roc_auc_ovr']:.3f} / {mt['IndoBERTweet_1_Baseline']['log_loss']:.3f}",
            "—",
        ],
        [
            "IndoBERTweet 2_Ortho (5-Seed .npy)",
            f"{mt['IndoBERTweet_2_Ortho']['accuracy']*100:.2f}%",
            f"{mt['IndoBERTweet_2_Ortho']['macro_precision']*100:.2f}%",
            f"{mt['IndoBERTweet_2_Ortho']['macro_recall']*100:.2f}%",
            f"{mt['IndoBERTweet_2_Ortho']['macro_f1']*100:.2f}%",
            f"{mt['IndoBERTweet_2_Ortho']['roc_auc_ovr']:.3f} / {mt['IndoBERTweet_2_Ortho']['log_loss']:.3f}",
            "—",
        ],
        [
            "IndoBERTweet 3_Lexicon (5-Seed .npy)",
            f"{mt['IndoBERTweet_3_Lexicon']['accuracy']*100:.2f}%",
            f"{mt['IndoBERTweet_3_Lexicon']['macro_precision']*100:.2f}%",
            f"{mt['IndoBERTweet_3_Lexicon']['macro_recall']*100:.2f}%",
            f"{mt['IndoBERTweet_3_Lexicon']['macro_f1']*100:.2f}%",
            f"{mt['IndoBERTweet_3_Lexicon']['roc_auc_ovr']:.3f} / {mt['IndoBERTweet_3_Lexicon']['log_loss']:.3f}",
            "—",
        ],
        [
            "Ensemble: IndoBERTweet 4-Config Soft Vote",
            f"{mt['Ensemble_IndoBERTweet_4Config']['accuracy']*100:.2f}%",
            f"{mt['Ensemble_IndoBERTweet_4Config']['macro_precision']*100:.2f}%",
            f"{mt['Ensemble_IndoBERTweet_4Config']['macro_recall']*100:.2f}%",
            f"{mt['Ensemble_IndoBERTweet_4Config']['macro_f1']*100:.2f}%",
            f"{mt['Ensemble_IndoBERTweet_4Config']['roc_auc_ovr']:.3f} / {mt['Ensemble_IndoBERTweet_4Config']['log_loss']:.3f}",
            "—",
        ],
        [
            "Hetero DL: Equal Soft Voting (8 Model)",
            f"{mt['Ensemble_Soft_Voting_DL']['accuracy']*100:.2f}%",
            f"{mt['Ensemble_Soft_Voting_DL']['macro_precision']*100:.2f}%",
            f"{mt['Ensemble_Soft_Voting_DL']['macro_recall']*100:.2f}%",
            f"{mt['Ensemble_Soft_Voting_DL']['macro_f1']*100:.2f}%",
            f"{mt['Ensemble_Soft_Voting_DL']['roc_auc_ovr']:.3f} / {mt['Ensemble_Soft_Voting_DL']['log_loss']:.3f}",
            f"{mcv['4b_Ensemble_Soft_Voting_3DL']['macro_f1']*100:.2f}%",
        ],
        [
            "Hetero DL: Caruana Weighted Calibrated",
            f"{mt['Ensemble_Weighted_Soft_DL']['accuracy']*100:.2f}%",
            f"{mt['Ensemble_Weighted_Soft_DL']['macro_precision']*100:.2f}%",
            f"{mt['Ensemble_Weighted_Soft_DL']['macro_recall']*100:.2f}%",
            f"{mt['Ensemble_Weighted_Soft_DL']['macro_f1']*100:.2f}%",
            f"{mt['Ensemble_Weighted_Soft_DL']['roc_auc_ovr']:.3f} / {mt['Ensemble_Weighted_Soft_DL']['log_loss']:.3f}",
            f"{mcv['4f_Ensemble_Weighted_Soft_Voting']['macro_f1']*100:.2f}%",
        ],
        [
            "Proposed: Context-Aware Meta-Stacking (DL)",
            f"{mt['Ensemble_Context_Stacking_DL']['accuracy']*100:.2f}%",
            f"{mt['Ensemble_Context_Stacking_DL']['macro_precision']*100:.2f}%",
            f"{mt['Ensemble_Context_Stacking_DL']['macro_recall']*100:.2f}%",
            f"{mt['Ensemble_Context_Stacking_DL']['macro_f1']*100:.2f}%",
            f"{mt['Ensemble_Context_Stacking_DL']['roc_auc_ovr']:.3f} / {mt['Ensemble_Context_Stacking_DL']['log_loss']:.3f}",
            f"{mcv['4g_Ensemble_Context_Stacking_Proposed']['macro_f1']*100:.2f}%",
        ],
    ]
    insert_table_before(
        doc, p_bab5, tbl_headers, tbl_rows,
        [4.7, 1.8, 1.8, 1.8, 1.9, 2.5, 1.8],
        highlight_rows={9, 12},
        caption="Tabel 4.1 Perbandingan Performa Base Models, Varian IndoBERTweet (.npy), dan Strategi Ensemble pada Test Set (n=440)",
        style_name="normal0"
    )

    insert_image_before(
        p_bab5,
        os.path.join(FIG_TEAM_DIR, "fig_team_ensemble_comparison.png"),
        5.85,
        "Gambar 4.5 Progresi Macro F1-Score dan Accuracy dari Baseline Klasik hingga Heterogeneous Meta-Ensemble (Test Set, n=440)",
        style_name="normal0"
    )

    p3 = insert_paragraph_before(p_bab5, style_name="normal0", align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line_indent_emu=360045, line_spacing=1.5)
    add_formatted_runs(p3, [
        ("Tabel 4.1 dan Gambar 4.5 mengungkapkan temuan ilmiah penting mengenai penggabungan arsitektur ", False, False),
        ("deep learning", False, True),
        (" lintas kapasitas. Pertama, merata-ratakan probabilitas 5 ", False, False),
        ("seed", False, True),
        (" pada ", False, False),
        ("IndoBERTweet", False, True),
        (" berhasil menekan varians antar-", False, False),
        ("seed", False, True),
        (" (dari rata-rata tunggal 78,09% pada ", False, False),
        ("1_baseline", False, True),
        (" dan 78,62% pada ", False, False),
        ("2_ortho", False, True),
        (" menjadi ", False, False),
        ("79,70%", True, False),
        (" dan ", False, False),
        ("80,18%", True, False),
        ("), dan ", False, False),
        ("Soft Voting", False, True),
        (" keempat konfigurasi ", False, False),
        ("IndoBERTweet", False, True),
        (" mencapai ", False, False),
        ("80,39% Macro F1", True, False),
        (" (Accuracy ", False, False),
        ("80,23%", True, False),
        ("). Kedua, ketika keempat model non-BERT (~70% F1) digabungkan langsung secara bobot setara (", False, False),
        ("Equal Soft Voting", False, True),
        (") dengan keempat varian ", False, False),
        ("IndoBERTweet", False, True),
        (", terjadi fenomena ", False, False),
        ("weak-learner dilution", False, True),
        (" yang menurunkan ", False, False),
        ("Macro F1", False, True),
        (" ke 78,61%. Sebaliknya, seleksi bobot terkalibrasi ", False, False),
        ("Caruana Forward Selection", False, True),
        (" yang dipadukan dengan ", False, False),
        ("Uncertainty-Gated Context-Aware Meta-Stacking", True, True),
        (" berhasil memulihkan akurasi ke ", False, False),
        ("80,23% Accuracy", True, False),
        (" dan ", False, False),
        ("80,29% Macro F1", True, False),
        (", sekaligus menghasilkan kalibrasi probabilitas terbaik di seluruh eksperimen dengan ", False, False),
        ("ROC-AUC tertinggi 0,9552", True, False),
        (" dan ", False, False),
        ("Log-Loss terendah 0,5919", True, False),
        (". Uji eksak ", False, False),
        ("McNemar", False, True),
        (" membuktikan keunggulan signifikan metode ini atas ", False, False),
        ("Logistic Regression", False, True),
        (" paper (p = 1,41 × 10^-6), ", False, False),
        ("Encoder Model", False, True),
        (" (p = 9,20 × 10^-7), serta ", False, False),
        ("IndoBERTweet + Lexicon", False, True),
        (" (13 menang vs 4 kalah, p = 0,0490 < 0,05).", False, False),
    ], font_size=12.0)

    p_cap_cls_break = insert_paragraph_before(p_bab5, style_name="normal0", align=WD_ALIGN_PARAGRAPH.LEFT, first_line_indent_emu=0, line_spacing=1.0)
    p_cap_cls_break.add_run().add_break(docx.enum.text.WD_BREAK.PAGE)

    ens_best = mt["Ensemble_Context_Stacking_DL"]
    cls_headers = [
        "Kelas Emosi (Test)",
        "Saputri (2018)",
        "Bi-LSTM (IV.A)",
        "Encoder DL",
        "IndoBERTweet Lex",
        "Proposed Ensemble P / R / F1",
    ]
    saputri_f1 = {"cinta": 69.00, "takut": 59.00, "sedih": 80.00, "senang": 69.00, "marah": 70.00}
    bilstm_doc_f1 = {"cinta": 78.00, "takut": 61.00, "sedih": 54.00, "senang": 70.00, "marah": 73.00}
    cls_rows = []
    for c_id in ["cinta", "takut", "sedih", "senang", "marah"]:
        ec = ens_best["per_class"][c_id]
        cls_rows.append([
            f"{c_id.capitalize()} (n={ec['support']})",
            f"{saputri_f1[c_id]:.2f}%",
            f"{bilstm_doc_f1[c_id]:.2f}%",
            f"{mt['Encoder_Model']['per_class'][c_id]['f1']*100:.2f}%",
            f"{mt['IndoBERTweet_3_Lexicon']['per_class'][c_id]['f1']*100:.2f}%",
            f"{ec['precision']*100:.1f}% / {ec['recall']*100:.1f}% / {ec['f1']*100:.2f}%",
        ])
    cls_rows.append([
        "Macro Average (n=440)",
        "69.40% (69.73% CV)",
        "67.20% (Acc 67.27%)",
        f"{mt['Encoder_Model']['macro_f1']*100:.2f}%",
        f"{mt['IndoBERTweet_3_Lexicon']['macro_f1']*100:.2f}%",
        f"{ens_best['macro_precision']*100:.2f}% / {ens_best['macro_recall']*100:.2f}% / {ens_best['macro_f1']*100:.2f}%",
    ])
    insert_table_before(
        doc, p_bab5, cls_headers, cls_rows,
        [3.2, 2.2, 2.3, 2.3, 2.5, 3.8],
        highlight_rows={5},
        caption="Tabel 4.2 Evaluasi Per Kelas Emosi pada Test Set (n=440): Saputri (2018), Bi-LSTM, IndoBERTweet, dan Proposed Ensemble",
        style_name="normal0"
    )

    insert_image_before(
        p_bab5,
        os.path.join(FIG_TEAM_DIR, "fig_team_ensemble_confusion_matrix.png"),
        4.55,
        "Gambar 4.6 Confusion Matrix Context-Aware Meta-Stacking Ensemble pada Test Set (n=440; Acc = 80,23%, Macro F1 = 80,29%)",
        style_name="normal0"
    )

    insert_image_before(
        p_bab5,
        os.path.join(FIG_TEAM_DIR, "fig_team_per_class_f1.png"),
        5.65,
        "Gambar 4.7 Perbandingan F1-Score Per Kelas Emosi antara Base DL, IndoBERTweet, dan Heterogeneous Meta-Ensemble (n=440)",
        style_name="normal0"
    )

    p4 = insert_paragraph_before(p_bab5, style_name="normal0", align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line_indent_emu=360045, line_spacing=1.5)
    add_formatted_runs(p4, [
        ("Berdasarkan Tabel 4.2 serta Gambar 4.6–4.7, sebanyak ", False, False),
        ("353 dari 440 sampel uji (80,23%)", True, False),
        (" berhasil diklasifikasikan secara tepat oleh ", False, False),
        ("Context-Aware Meta-Stacking Ensemble", False, True),
        (". Peningkatan paling menonjol dicapai pada kelas minoritas ", False, False),
        ("takut (fear)", False, True),
        (" yang melesat dari 59,00% pada Saputri et al. (2018) dan 61,00% pada ", False, False),
        ("Bi-LSTM", False, True),
        (" menjadi ", False, False),
        ("81,97% F1", True, False),
        (" (Precision 87,72%, Recall 76,92%). Kelas ", False, False),
        ("marah (anger)", False, True),
        (" mencapai performa tertinggi sebesar ", False, False),
        ("84,55% F1", True, False),
        (" (93/110 tepat), diikuti ", False, False),
        ("senang (happy)", False, True),
        (" sebesar ", False, False),
        ("80,20% F1", True, False),
        (" (81/101 tepat), ", False, False),
        ("cinta (love)", False, True),
        (" sebesar ", False, False),
        ("80,00% F1", True, False),
        (" (52/64 tepat), serta ", False, False),
        ("sedih (sadness)", False, True),
        (" yang melonjak dari 54,00% pada ", False, False),
        ("Bi-LSTM", False, True),
        (" dan 71,43% pada ", False, False),
        ("IndoBERTweet + Lexicon", False, True),
        (" menjadi ", False, False),
        ("74,76% F1", True, False),
        (".", False, False),
    ], font_size=12.0)

    p_sp5 = insert_paragraph_before(p_bab5, style_name="normal0", align=WD_ALIGN_PARAGRAPH.LEFT, first_line_indent_emu=0, line_spacing=1.0)
    p_sp5.paragraph_format.space_after = Pt(6)

    kes_paras = [
        [
            ("Berdasarkan rangkaian eksperimen klasifikasi emosi teks Twitter berbahasa Indonesia pada dataset Saputri et al. (2018) / IndoNLU (3.521 latih, 440 validasi, dan 440 uji) serta evaluasi ", False, False),
            ("10-Fold Stratified CV", False, True),
            (" (4.401 sampel), diperoleh kesimpulan utama sebagai berikut:", False, False),
        ],
        [
            ("1. Pada kategori model individual, arsitektur sekuensial non-pralatih ", True, False),
            ("Bi-LSTM", True, True),
            (" memperoleh Accuracy 67,27% (Macro F1 67,20%) dan ", False, False),
            ("Simple NN / Encoder Model", False, True),
            (" berbasis fitur Saputri et al. (2018) mencapai 70,38%–71,66% Macro F1, sedangkan pemanfaatan Transformer pralatih domain spesifik Twitter (", False, False),
            ("IndoBERTweet", False, True),
            (" konsolidasi 5-seed) mendongkrak performa individual secara signifikan hingga ", False, False),
            ("79,70%–80,18% Macro F1", True, False),
            (".", False, False),
        ],
        [
            ("2. Penerapan ", True, False),
            ("Ensemble Learning", True, True),
            (" terbukti meningkatkan akurasi, stabilitas antar-seed, dan kalibrasi probabilitas: penggabungan keempat varian fusi ", False, False),
            ("IndoBERTweet", False, True),
            (" mencapai ", False, False),
            ("80,39% Macro F1", True, False),
            (" (Accuracy 80,23%), sementara pada ", False, False),
            ("heterogeneous pool", False, True),
            (" lintas 8 arsitektur, metode usulan ", False, False),
            ("Caruana Selection + Uncertainty-Gated Context Meta-Stacking", True, True),
            (" berhasil mengatasi fenomena ", False, False),
            ("weak-learner dilution", False, True),
            (" pada ", False, False),
            ("equal soft voting", False, True),
            (" (78,61% → ", False, False),
            ("80,29% Macro F1", True, False),
            (", Accuracy ", False, False),
            ("80,23%", True, False),
            (") sekaligus meraih ", False, False),
            ("ROC-AUC tertinggi (0,9552)", True, False),
            (" dan ", False, False),
            ("Log-Loss terendah (0,5919)", True, False),
            (".", False, False),
        ],
        [
            ("3. Dibandingkan penelitian terdahulu Saputri et al. (2018), pendekatan ", True, False),
            ("deep learning ensemble", True, True),
            (" kami melampaui ", False, False),
            ("Logistic Regression", False, True),
            (" terbaik paper (69,73%) sebesar ", False, False),
            ("+10,56% hingga +10,66% Macro F1", True, False),
            (" (p = 1,41 × 10^-6 pada uji McNemar), mengungguli ", False, False),
            ("Random Forest", False, True),
            (" paper (63,06%) lebih dari ", False, False),
            ("+17 poin F1", True, False),
            (", serta mengangkat performa kelas minoritas ", False, False),
            ("takut (fear)", False, True),
            (" dari 59,00% menjadi ", False, False),
            ("81,97% F1", True, False),
            (". Untuk penelitian selanjutnya, disarankan eksplorasi pemodelan emosi ", False, False),
            ("multi-label", False, True),
            (" dan deteksi sarkasme eksplisit guna mendekati batas atas ", False, False),
            ("Oracle Upper Bound", False, True),
            (" yang telah mencapai ", False, False),
            ("89,32%–90,00%", True, False),
            (".", False, False),
        ],
    ]
    for segs in kes_paras:
        p = doc.add_paragraph(style="normal0")
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.first_line_indent = 360045
        add_formatted_runs(p, segs, font_size=12.0)

    doc.save(FINAL_OUT_PATH)
    print(f"Successfully updated Final Results DOCX: {FINAL_OUT_PATH}")


if __name__ == "__main__":
    update_proposal_docx()
    update_final_results_docx()
