#!/usr/bin/env python3
"""
Updates BOTH team deliverables with the synchronized Project Deliverables:
1. `18_11_2026_Report Deep Learning - Proposal.docx` (BAB II Dasar Teori, BAB III Metodologi, Referensi)
2. `18_11_2026_Report Deep Learning - Final Results.docx`:
   - Preserves `IV.A Bi-LSTM` intact
   - Populates `IV.B IndoBERTweet Fine-Tuned` (replacing first `XXXXXXX` Heading 2, with Tabel 4.1-4.4 & Gambar 4.3-4.4)
   - Preserves `IV.C XXXXXXX` intact as teammate placeholder
   - Populates `IV.D Ensemble Method` (Gambar 4.5-4.9, Tabel 4.5-4.6 combining Test Set n=440 + 10-Fold CV 5M & 6M)
   - Populates `BAB V KESIMPULAN DAN SARAN` (single opening paragraph, fixed IV.B references, up-to-date future work)

Reads cleanly from untouched original backups in `BACKUP_DIR` so every run is 100% idempotent.
"""
import os
import json
import base64
import docx
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

IBT_NOTEBOOK_PATH = r"C:\Users\Admin\.gemini\antigravity\brain\a468c627-e7e6-4d5b-9ae4-d2d58c731e53\.user_uploaded\media_1795952210498_3162547f.ipynb"

RES_TEAM_PATH = os.path.join(BASE_DIR, "outputs_team_split", "team_split_results.json")
RES_CV_PATH = os.path.join(BASE_DIR, "outputs", "ensemble_experimental_results.json")
RES_CV6_PATH = os.path.join(BASE_DIR, "outputs", "ensemble_results_with_indobertweet.json")
FIG_TEAM_DIR = os.path.join(BASE_DIR, "figures_team_split")
FIG_CV_DIR = os.path.join(BASE_DIR, "figures")


def extract_and_render_ivb_figures():
    os.makedirs(FIG_TEAM_DIR, exist_ok=True)
    # 1. Extract Cell 16 training curve PNG from IndoBERTweet notebook
    curve_out = os.path.join(FIG_TEAM_DIR, "fig_indobertweet_training_curves.png")
    if os.path.exists(IBT_NOTEBOOK_PATH):
        with open(IBT_NOTEBOOK_PATH, "r", encoding="utf-8") as f:
            nb = json.load(f)
        found = False
        for o in nb["cells"][16].get("outputs", []):
            if "image/png" in o.get("data", {}):
                raw_b64 = o["data"]["image/png"]
                if isinstance(raw_b64, list):
                    raw_b64 = "".join(raw_b64)
                with open(curve_out, "wb") as out_f:
                    out_f.write(base64.b64decode(raw_b64))
                found = True
                break
        if not found:
            raise RuntimeError("Could not locate PNG in Cell 16 of IndoBERTweet notebook!")
    else:
        assert os.path.exists(curve_out), f"Missing {curve_out} and notebook not found!"

    # 2. Render crisp 300-DPI Confusion Matrix for IndoBERTweet Fine-Tuned (Test, n=440, seed 42)
    cm_out = os.path.join(FIG_TEAM_DIR, "fig_indobertweet_confusion_matrix.png")
    cm = np.array([
        [50, 0,  9,  5,  0],
        [2,  48, 7,  3,  5],
        [4,  1,  76, 7,  12],
        [6,  2,  11, 78, 4],
        [0,  2,  13, 6,  89],
    ])
    cls_labels = ["Cinta", "Takut", "Sedih", "Senang", "Marah"]
    fig, ax = plt.subplots(figsize=(6.2, 5.1), dpi=300)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels(cls_labels, fontsize=10, fontweight="bold")
    ax.set_yticklabels(cls_labels, fontsize=10, fontweight="bold")
    ax.set_xlabel("Predicted", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Actual", fontsize=10.5, fontweight="bold")
    ax.set_title("Confusion Matrix - IndoBERTweet Fine-Tuned (Test, n=440, seed 42)", fontsize=10.3, fontweight="bold", pad=10)
    for i in range(5):
        for j in range(5):
            val = cm[i, j]
            ax.text(j, i, str(val), ha="center", va="center", fontsize=10, fontweight="bold",
                    color="white" if val > cm.max() * 0.5 else "#0f172a")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(cm_out, dpi=300, bbox_inches="tight")
    plt.close()
    return curve_out, cm_out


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


def rename_heading(p, new_text):
    clear_heading_highlight(p)
    if p.runs:
        p.runs[0].text = new_text
        for r in p.runs[1:]:
            r._r.getparent().remove(r._r)
    else:
        p.add_run(new_text)


def insert_table_before(doc, anchor_p, headers, rows_data, col_widths_cm, highlight_rows=None, caption=None, style_name="normal", font_pt=9.0):
    assert sum(col_widths_cm) <= 16.35, f"Table width {sum(col_widths_cm):.2f} cm exceeds 16.35 cm safe limit"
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
    for j, w_cm in enumerate(col_widths_cm):
        table.columns[j].width = Cm(w_cm)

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
        r.font.size = Pt(font_pt)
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
            r.font.size = Pt(font_pt)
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
    curve_ivb_path, cm_ivb_path = extract_and_render_ivb_figures()
    src = FINAL_SRC_PATH if os.path.exists(FINAL_SRC_PATH) else FINAL_OUT_PATH
    doc = docx.Document(src)

    with open(RES_TEAM_PATH, "r", encoding="utf-8") as f:
        res_team = json.load(f)
    with open(RES_CV_PATH, "r", encoding="utf-8") as f:
        res_cv5 = json.load(f)
    with open(RES_CV6_PATH, "r", encoding="utf-8") as f:
        res_cv6 = json.load(f)

    x_headings = [p for p in doc.paragraphs if p.style.name == "Heading 2" and p.text.strip() == "XXXXXXX"]
    assert len(x_headings) == 2, f"Expected 2 XXXXXXX Heading 2 paragraphs, found {len(x_headings)}"
    p_ivb_heading = x_headings[0]
    p_ivc_heading = x_headings[1]  # Preserved untouched as C. XXXXXXX

    p_ens_heading = None
    p_bab5 = None
    for p in doc.paragraphs:
        txt = p.text.strip()
        if txt == "Ensemble Method" and p.style.name == "Heading 2":
            p_ens_heading = p
        elif txt == "BAB V":
            p_bab5 = p

    assert p_ens_heading is not None and p_bab5 is not None
    rename_heading(p_ivb_heading, "IndoBERTweet Fine-Tuned")
    clear_heading_highlight(p_ens_heading)

    # Clean empty spacer paragraphs between Ensemble Method and BAB V, and after KESIMPULAN DAN SARAN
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

    # =========================================================================
    # SUBBAB IV.B: INDOBERTWEET FINE-TUNED (inserted directly before C. XXXXXXX)
    # =========================================================================
    ivb_intro = [
        [
            ("Eksperimen ", False, False),
            ("IndoBERTweet", False, True),
            (" dievaluasi pada dua protokol yang sama dengan bagian lain penelitian ini, yaitu pembagian data standar (3.521 data latih, 440 data validasi, dan 440 data uji) serta validasi silang ", False, False),
            ("10-Fold Stratified Cross-Validation", False, True),
            (" atas 4.401 sampel keseluruhan dengan ", False, False),
            ("seed", False, True),
            (" 42. Model pralatih ", False, False),
            ("indolem/indobertweet-base-uncased", False, True),
            (" dilatih ulang secara penuh (", False, False),
            ("full fine-tuning", False, True),
            ("), sehingga seluruh bobot ", False, False),
            ("encoder", False, True),
            (" ikut diperbarui — berbeda dengan eksperimen ", False, False),
            ("Bi-LSTM", False, True),
            (" yang memanfaatkan ", False, False),
            ("IndoBERT", False, True),
            (" sebagai pengekstrak fitur beku.", False, False),
        ],
        [
            ("Berbeda pula dengan eksperimen lain, model ini menggunakan teks asli tanpa melalui tahapan ", False, False),
            ("preprocessing", False, True),
            (" pada Subbab 3.2. ", False, False),
            ("IndoBERTweet", False, True),
            (" telah dilatih awal pada korpus Twitter apa adanya, sehingga penghapusan ", False, False),
            ("stopwords", False, True),
            (" dan tanda baca justru merusak struktur kalimat yang menjadi dasar pralatihnya.", False, False),
        ],
        [
            ("Mengingat data uji hanya berjumlah 440 sampel — satu prediksi setara 0,23 poin F1 — setiap konfigurasi dijalankan lima hingga sepuluh kali dengan nilai ", False, False),
            ("seed", False, True),
            (" berbeda dan dilaporkan sebagai rata-rata beserta simpangan baku. Perbandingan antarkonfigurasi menggunakan ", False, False),
            ("paired t-test", False, True),
            (" karena seluruh konfigurasi memakai himpunan ", False, False),
            ("seed", False, True),
            (" yang identik.", False, False),
        ],
    ]
    for segs in ivb_intro:
        p = insert_paragraph_before(p_ivc_heading, style_name="normal0", align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line_indent_emu=360045, line_spacing=1.5)
        add_formatted_runs(p, segs, font_size=12.0)

    insert_image_before(
        p_ivc_heading, curve_ivb_path, 5.75,
        "Gambar 4.3 Kurva Training & Validation Accuracy serta Loss Model IndoBERTweet Fine-Tuned (seed 42)",
        style_name="normal0"
    )

    p_ivb_conv = insert_paragraph_before(p_ivc_heading, style_name="normal0", align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line_indent_emu=360045, line_spacing=1.5)
    add_formatted_runs(p_ivb_conv, [
        ("Kurva pada Gambar 4.3 memperlihatkan konvergensi yang cepat dengan ", False, False),
        ("early stopping", False, True),
        (" aktif pada epoch kelima. ", False, False),
        ("Validation loss", False, True),
        (" mulai meningkat sejak epoch kedua sementara ", False, False),
        ("validation accuracy", False, True),
        (" relatif stabil, yang mengindikasikan model menjadi semakin ", False, False),
        ("overconfident", False, True),
        (" tanpa disertai penurunan kualitas keputusan. Atas dasar itu, kriteria ", False, False),
        ("early stopping", False, True),
        (" memantau ", False, False),
        ("validation macro-F1", False, True),
        (", bukan ", False, False),
        ("validation loss", False, True),
        (".", False, False),
    ], font_size=12.0)

    insert_table_before(
        doc, p_ivc_heading,
        ["Konfigurasi", "Macro F1", "Δ vs Baseline", "p (paired)"],
        [
            ["IndoBERTweet fine-tuned (baseline)", "77,77 ± 0,92", "-", "-"],
            ["+ jalur fitur ortografis", "77,45 ± 1,85", "-0,32", "0,787"],
            ["+ jalur fitur leksikon", "78,72 ± 0,72", "+0,96", "0,051"],
            ["+ kedua jalur + Focal Loss", "78,07 ± 0,85", "+0,30", "0,607"],
        ],
        [5.8, 3.6, 3.5, 3.4],
        highlight_rows=set(),
        caption="Tabel 4.1 Studi Ablasi Fusi Fitur Linguistik pada Test Set (n = 440, 5 seed)",
        style_name="normal0",
        font_pt=9.5
    )

    p_ivb_abl = insert_paragraph_before(p_ivc_heading, style_name="normal0", align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line_indent_emu=360045, line_spacing=1.5)
    add_formatted_runs(p_ivb_abl, [
        ("Hasil pada Tabel 4.1 menunjukkan bahwa hipotesis fusi fitur linguistik tidak terbukti pada arsitektur tunggal berbasis penggabungan langsung. Jalur fitur ortografis menurunkan performa sebesar 0,32 poin sekaligus menggandakan simpangan baku dari 0,92 menjadi 1,85, yang menandakan ketidakstabilan pelatihan. Penyebabnya berasal dari sebaran fiturnya: hanya sekitar 11% tweet pada data latih yang memuat kata berhuruf kapital seluruhnya, sehingga tujuh fitur ortografis bernilai nol pada sebagian besar sampel dan masuk ke jaringan sebagai derau. Selain itu, tokenisasi ", False, False),
        ("uncased", False, True),
        (" hanya menghilangkan informasi kapitalisasi, sedangkan tanda seru dan tanda tanya tetap terbaca model sebagai token tersendiri.", False, False),
    ], font_size=12.0)

    insert_table_before(
        doc, p_ivc_heading,
        ["Himpunan seed", "Baseline", "+Leksikon", "Δ", "Menang", "p (paired)"],
        [
            ["5 seed pertama (42–46)", "77,77", "78,72", "+0,96", "4/5", "0,051"],
            ["5 seed tambahan (47–51)", "77,69", "76,74", "-0,95", "2/5", "0,300"],
            ["10 seed gabungan (42–51)", "77,73 ± 0,94", "77,73 ± 1,43", "+0,00", "6/10", "0,999"],
        ],
        [3.8, 2.5, 2.5, 2.2, 2.3, 3.0],
        highlight_rows=set(),
        caption="Tabel 4.2 Pengaruh Penambahan Jumlah Seed terhadap Kesimpulan Statistik",
        style_name="normal0",
        font_pt=9.5
    )

    ivb_seed_paras = [
        [
            ("Tabel 4.2 memperlihatkan temuan metodologis yang berlaku lintas eksperimen. Peningkatan yang semula tampak menjanjikan pada lima ", False, False),
            ("seed", False, True),
            (" pertama sepenuhnya menghilang setelah jumlah ", False, False),
            ("seed", False, True),
            (" ditambah; lima ", False, False),
            ("seed", False, True),
            (" berikutnya bergerak ke arah berlawanan dengan besaran yang hampir identik.", False, False),
        ],
        [
            ("Variasi ", False, False),
            ("seed", False, True),
            (" semata menggeser hasil ", False, False),
            ("baseline", False, True),
            (" dari 76,23% hingga 79,13%, yaitu rentang ", False, False),
            ("2,90 poin", True, False),
            (" tanpa perubahan metode apa pun. Dengan demikian, klaim peningkatan yang besarnya di bawah kisaran tersebut dan dilaporkan dari satu kali pelatihan tidak dapat dipertahankan secara statistik pada dataset berukuran ini.", False, False),
        ],
    ]
    for segs in ivb_seed_paras:
        p = insert_paragraph_before(p_ivc_heading, style_name="normal0", align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line_indent_emu=360045, line_spacing=1.5)
        add_formatted_runs(p, segs, font_size=12.0)

    insert_table_before(
        doc, p_ivc_heading,
        ["Encoder", "Korpus Pralatih", "Macro F1", "Publikasi", "Δ", "p (paired)"],
        [
            ["IndoBERTweet", "Twitter Indonesia", "77,77 ± 0,92", "76,00", "-", "-"],
            ["IndoBERT", "teks formal Indonesia", "73,40 ± 1,24", "75,48", "−4,37", "0,004"],
            ["XLM-R", "multilingual", "71,84 ± 1,69", "71,15", "−5,93", "0,001"],
        ],
        [3.1, 4.1, 3.0, 2.1, 1.9, 2.1],
        highlight_rows=set(),
        caption="Tabel 4.3 Perbandingan Encoder Pralatih pada Test Set (n = 440, 5 seed)",
        style_name="normal0",
        font_pt=9.5
    )

    ivb_enc_paras = [
        [
            ("Berbeda dengan hasil ablasi fusi fitur, perbandingan ", False, False),
            ("encoder", False, True),
            (" pada Tabel 4.3 menghasilkan selisih yang signifikan secara statistik. Ketiga model dilatih dengan arsitektur, ", False, False),
            ("hyperparameter", False, True),
            (", pembagian data, dan himpunan ", False, False),
            ("seed", False, True),
            (" yang identik sehingga satu-satunya variabel yang berbeda adalah korpus pralatihnya. ", False, False),
            ("IndoBERTweet", False, True),
            (" mengungguli ", False, False),
            ("IndoBERT", False, True),
            (" sebesar 4,37 poin dan ", False, False),
            ("XLM-R", False, True),
            (" sebesar 5,93 poin, unggul pada seluruh lima ", False, False),
            ("seed", False, True),
            (", dengan p masing-masing 0,004 dan 0,001. Kedua selisih berada jauh di atas rentang derau 2,90 poin.", False, False),
        ],
        [
            ("Kedua rangkaian eksperimen tersebut mengarah pada satu kesimpulan: kesesuaian domain korpus pralatih berpengaruh jauh lebih besar daripada penambahan fitur linguistik buatan tangan pada satu jaringan tunggal. Penambahan fitur memberikan 0,00 poin pada 10 ", False, False),
            ("seed", False, True),
            (", sedangkan penggantian korpus pralatih memberikan 4,37 poin.", False, False),
        ],
    ]
    for segs in ivb_enc_paras:
        p = insert_paragraph_before(p_ivc_heading, style_name="normal0", align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line_indent_emu=360045, line_spacing=1.5)
        add_formatted_runs(p, segs, font_size=12.0)

    insert_table_before(
        doc, p_ivc_heading,
        ["Kelas Emosi", "Test Set (n=440, 5 seed)", "10-Fold CV (n=4.401)", "Saputri (2018)"],
        [
            ["Cinta", "78,38 ± 1,74", "83,71", "69,00"],
            ["Takut", "80,74 ± 1,30", "82,17", "59,00"],
            ["Sedih", "69,66 ± 1,57", "70,36", "80,00"],
            ["Senang", "78,49 ± 1,23", "80,74", "69,00"],
            ["Marah", "81,58 ± 0,88", "82,95", "70,00"],
            ["Macro Average", "77,77 ± 0,92", "79,99", "69,73"],
        ],
        [3.7, 4.5, 4.3, 3.8],
        highlight_rows={5},
        caption="Tabel 4.4 Evaluasi Per Kelas Emosi Model IndoBERTweet Fine-Tuned",
        style_name="normal0",
        font_pt=9.5
    )

    insert_image_before(
        p_ivc_heading, cm_ivb_path, 4.45,
        "Gambar 4.4 Confusion Matrix Model IndoBERTweet Fine-Tuned pada Test Set (n = 440, seed 42)",
        style_name="normal0"
    )

    ivb_close_paras = [
        [
            ("Analisis per kelas pada Tabel 4.4 memperlihatkan keunggulan yang merata. Pada protokol ", False, False),
            ("10-Fold CV", False, True),
            (", model mencatat peningkatan terbesar pada kelas minoritas ", False, False),
            ("takut", False, True),
            (" (82,17% atau +23,17 poin dari penelitian acuan) dan ", False, False),
            ("cinta", False, True),
            (" (83,71% atau +14,71 poin). Kelas ", False, False),
            ("sedih", False, True),
            (" menjadi satu-satunya kelas yang tertinggal dari penelitian acuan (70,36% berbanding 80,00%).", False, False),
        ],
        [
            ("Pada protokol ", False, False),
            ("10-Fold Stratified CV", False, True),
            (", ", False, False),
            ("IndoBERTweet", False, True),
            (" memperoleh Macro Precision 80,17%, Macro Recall 79,86%, Macro F1 79,99%, dan Accuracy 79,57%, dengan performa per fold berkisar 78,04% hingga 81,92%. Capaian ini 10,26 poin di atas penelitian acuan Saputri et al. (2018) dan merupakan performa model tunggal tertinggi dalam penelitian ini.", False, False),
        ],
        [
            ("Kontribusi model ", False, False),
            ("IndoBERTweet", False, True),
            (" terhadap ", False, False),
            ("Ensemble Method", False, True),
            (" — baik melalui integrasi 4 varian fusi × 5 ", False, False),
            ("seed", False, True),
            (" (.npy) pada pembagian uji 440 maupun melalui probabilitas ", False, False),
            ("out-of-fold", False, True),
            (" pada protokol 10-Fold CV — dibahas lengkap pada ", False, False),
            ("Subbab IV.D", True, False),
            (". Sebagai keterbatasan perbandingan pada Tabel 4.3, ketiga ", False, False),
            ("encoder", False, True),
            (" dilatih menggunakan ", False, False),
            ("hyperparameter", False, True),
            (" identik agar terkendali.", False, False),
        ],
    ]
    for segs in ivb_close_paras:
        p = insert_paragraph_before(p_ivc_heading, style_name="normal0", align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line_indent_emu=360045, line_spacing=1.5)
        add_formatted_runs(p, segs, font_size=12.0)

    # Small clean spacer before C. XXXXXXX
    p_sp_ivb = insert_paragraph_before(p_ivc_heading, style_name="normal0", align=WD_ALIGN_PARAGRAPH.LEFT, first_line_indent_emu=0, line_spacing=1.0)
    p_sp_ivb.paragraph_format.space_after = Pt(4)

    # =========================================================================
    # SUBBAB IV.D: ENSEMBLE METHOD (directly before BAB V)
    # =========================================================================
    mt = res_team["models_test"]
    mcv5 = res_cv5["models"]
    mcv6 = res_cv6["models"]

    p1 = insert_paragraph_before(p_bab5, style_name="normal0", align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line_indent_emu=360045, line_spacing=1.5)
    add_formatted_runs(p1, [
        ("Eksperimen ", False, False),
        ("Heterogeneous Deep Learning Ensemble Method", False, True),
        (" menyatukan keluaran probabilitas lintas paradigma secara lengkap pada kedua protokol evaluasi. Pada pembagian data standar penelitian / IndoNLU (3.521 latih, 440 validasi, dan 440 uji), 50 matriks probabilitas ", False, False),
        (".npy", False, True),
        (" dari empat konfigurasi fusi ", False, False),
        ("IndoBERTweet", False, True),
        (" (5 ", False, False),
        ("seed", False, True),
        (" per konfigurasi pada GPU lokal ", False, False),
        ("FP16", False, True),
        (") digabungkan bersama empat arsitektur ", False, False),
        ("deep learning", False, True),
        (" aliran fitur Saputri et al. (2018), yakni ", False, False),
        ("Simple NN, Deep Residual NN, Bi-LSTM", False, True),
        (", dan ", False, False),
        ("Multi-Head Attention Encoder", False, True),
        (". Sementara itu, pada validasi ketahanan ", False, False),
        ("10-Fold Stratified Cross-Validation", False, True),
        (" (n = 4.401), ", False, False),
        ("pool", False, True),
        (" 5 model awal diperluas menjadi 6 model dengan mengintegrasikan matriks OOF ", False, False),
        ("oof_IndoBERTweet.npy", False, True),
        (" dari Subbab IV.B. Sebagaimana tampak pada Gambar 4.5, perbedaan rezim konvergensi antara Transformer pralatih (mencapai puncak pada epoch ke-3) dan jaringan berbasis fitur Saputri (epoch ke-12) menghasilkan skala keyakinan logit yang berbeda sehingga memerlukan kalibrasi suhu sebelum penggabungan.", False, False),
    ], font_size=12.0)

    insert_image_before(
        p_bab5,
        os.path.join(FIG_TEAM_DIR, "fig_team_training_curves.png"),
        5.8,
        "Gambar 4.5 Perbandingan Kurva Training & Validation antara Aliran IndoBERTweet dan Aliran Fitur Saputri",
        style_name="normal0"
    )

    p2 = insert_paragraph_before(p_bab5, style_name="normal0", align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line_indent_emu=360045, line_spacing=1.5)
    add_formatted_runs(p2, [
        ("Audit keragaman prediksi pada data uji (n = 440) mengonfirmasi tingkat ketidaksepakatan (", False, False),
        ("pairwise disagreement", False, True),
        (") sebesar 25,00%–30,91% antara varian ", False, False),
        ("IndoBERTweet", False, True),
        (" dan model-model ", False, False),
        ("deep learning", False, True),
        (" non-BERT, serta 3,18%–3,41% antar-konfigurasi internal ", False, False),
        ("IndoBERTweet", False, True),
        (". Batas atas teoretis ", False, False),
        ("Oracle Upper Bound", False, True),
        (" melonjak tajam dari ", False, False),
        (f"{res_team['oracle_non_pt_dl_test']*100:.2f}%", True, False),
        (" (tanpa Transformer) menjadi ", False, False),
        (f"{res_team['oracle_dl_test']*100:.2f}%", True, False),
        (" pada ", False, False),
        ("heterogeneous DL pool", False, True),
        (" dan ", False, False),
        (f"{res_team['oracle_hybrid_test']*100:.2f}%", True, False),
        (" pada ", False, False),
        ("hybrid pool", False, True),
        (". Rekapitulasi lengkap seluruh hasil evaluasi disajikan pada Tabel 4.5 dan Gambar 4.6–4.7.", False, False),
    ], font_size=12.0)

    tbl_headers = [
        "Model / Strategi Ensemble",
        "Test Acc (440)",
        "Test Macro F1",
        "Test AUC / Loss",
        "10F CV (5M)",
        "10F CV (6M +BERT)",
        "6M AUC / Loss",
    ]
    tbl_rows = [
        [
            "Random Forest (Saputri 2018)",
            f"{mt['RF_Paper']['accuracy']*100:.2f}%",
            f"{mt['RF_Paper']['macro_f1']*100:.2f}%",
            f"{mt['RF_Paper']['roc_auc_ovr']:.3f} / {mt['RF_Paper']['log_loss']:.3f}",
            f"{mcv5['0a_Random_Forest_Paper']['macro_f1']*100:.2f}%",
            "—", "—",
        ],
        [
            "Logistic Regression (Saputri)",
            f"{mt['LR_Paper']['accuracy']*100:.2f}%",
            f"{mt['LR_Paper']['macro_f1']*100:.2f}%",
            f"{mt['LR_Paper']['roc_auc_ovr']:.3f} / {mt['LR_Paper']['log_loss']:.3f}",
            f"{mcv5['0c_Logistic_Regression_Paper']['macro_f1']*100:.2f}%",
            "—", "—",
        ],
        [
            "Bi-LSTM (Sequence DL)",
            f"{mt['BiLSTM_Seq']['accuracy']*100:.2f}%",
            f"{mt['BiLSTM_Seq']['macro_f1']*100:.2f}%",
            f"{mt['BiLSTM_Seq']['roc_auc_ovr']:.3f} / {mt['BiLSTM_Seq']['log_loss']:.3f}",
            "—", "—", "—",
        ],
        [
            "Encoder Model (MH-Attn + Gate)",
            f"{mt['Encoder_Model']['accuracy']*100:.2f}%",
            f"{mt['Encoder_Model']['macro_f1']*100:.2f}%",
            f"{mt['Encoder_Model']['roc_auc_ovr']:.3f} / {mt['Encoder_Model']['log_loss']:.3f}",
            f"{mcv5['3_Encoder_Model']['macro_f1']*100:.2f}%",
            "—", "—",
        ],
        [
            "Simple NN (Shallow MLP)",
            f"{mt['Simple_NN']['accuracy']*100:.2f}%",
            f"{mt['Simple_NN']['macro_f1']*100:.2f}%",
            f"{mt['Simple_NN']['roc_auc_ovr']:.3f} / {mt['Simple_NN']['log_loss']:.3f}",
            f"{mcv5['1_Simple_NN']['macro_f1']*100:.2f}%",
            "—", "—",
        ],
        [
            "IndoBERTweet Base / OOF",
            f"{mt['IndoBERTweet_1_Baseline']['accuracy']*100:.2f}%",
            f"{mt['IndoBERTweet_1_Baseline']['macro_f1']*100:.2f}%",
            f"{mt['IndoBERTweet_1_Baseline']['roc_auc_ovr']:.3f} / {mt['IndoBERTweet_1_Baseline']['log_loss']:.3f}",
            "—",
            f"{mcv6['5_IndoBERTweet']['macro_f1']*100:.2f}%",
            f"{mcv6['5_IndoBERTweet']['roc_auc_ovr']:.3f} / {mcv6['5_IndoBERTweet']['log_loss']:.3f}",
        ],
        [
            "IndoBERTweet + Ortho (5-Seed)",
            f"{mt['IndoBERTweet_2_Ortho']['accuracy']*100:.2f}%",
            f"{mt['IndoBERTweet_2_Ortho']['macro_f1']*100:.2f}%",
            f"{mt['IndoBERTweet_2_Ortho']['roc_auc_ovr']:.3f} / {mt['IndoBERTweet_2_Ortho']['log_loss']:.3f}",
            "—", "—", "—",
        ],
        [
            "IndoBERTweet + Lexicon (5-Seed)",
            f"{mt['IndoBERTweet_3_Lexicon']['accuracy']*100:.2f}%",
            f"{mt['IndoBERTweet_3_Lexicon']['macro_f1']*100:.2f}%",
            f"{mt['IndoBERTweet_3_Lexicon']['roc_auc_ovr']:.3f} / {mt['IndoBERTweet_3_Lexicon']['log_loss']:.3f}",
            "—", "—", "—",
        ],
        [
            "Ensemble: IndoBERTweet 4-Cfg",
            f"{mt['Ensemble_IndoBERTweet_4Config']['accuracy']*100:.2f}%",
            f"{mt['Ensemble_IndoBERTweet_4Config']['macro_f1']*100:.2f}%",
            f"{mt['Ensemble_IndoBERTweet_4Config']['roc_auc_ovr']:.3f} / {mt['Ensemble_IndoBERTweet_4Config']['log_loss']:.3f}",
            "—", "—", "—",
        ],
        [
            "Ensemble DL: Hard Voting",
            f"{mt['Ensemble_Hard_Voting_DL']['accuracy']*100:.2f}%",
            f"{mt['Ensemble_Hard_Voting_DL']['macro_f1']*100:.2f}%",
            f"{mt['Ensemble_Hard_Voting_DL']['roc_auc_ovr']:.3f} / {mt['Ensemble_Hard_Voting_DL']['log_loss']:.3f}",
            f"{mcv5['4a_Ensemble_Hard_Voting']['macro_f1']*100:.2f}%",
            f"{mcv6['4a_Ensemble_Hard_Voting']['macro_f1']*100:.2f}%",
            f"{mcv6['4a_Ensemble_Hard_Voting']['roc_auc_ovr']:.3f} / {mcv6['4a_Ensemble_Hard_Voting']['log_loss']:.3f}",
        ],
        [
            "Ensemble DL: Equal Soft Vote",
            f"{mt['Ensemble_Soft_Voting_DL']['accuracy']*100:.2f}%",
            f"{mt['Ensemble_Soft_Voting_DL']['macro_f1']*100:.2f}%",
            f"{mt['Ensemble_Soft_Voting_DL']['roc_auc_ovr']:.3f} / {mt['Ensemble_Soft_Voting_DL']['log_loss']:.3f}",
            f"{mcv5['4c_Ensemble_Soft_Voting_All']['macro_f1']*100:.2f}%",
            f"{mcv6['4c_Ensemble_Soft_Voting_All']['macro_f1']*100:.2f}%",
            f"{mcv6['4c_Ensemble_Soft_Voting_All']['roc_auc_ovr']:.3f} / {mcv6['4c_Ensemble_Soft_Voting_All']['log_loss']:.3f}",
        ],
        [
            "Ensemble DL: Weighted Soft",
            f"{mt['Ensemble_Weighted_Soft_DL']['accuracy']*100:.2f}%",
            f"{mt['Ensemble_Weighted_Soft_DL']['macro_f1']*100:.2f}%",
            f"{mt['Ensemble_Weighted_Soft_DL']['roc_auc_ovr']:.3f} / {mt['Ensemble_Weighted_Soft_DL']['log_loss']:.3f}",
            f"{mcv5['4f_Ensemble_Weighted_Soft_Voting']['macro_f1']*100:.2f}%",
            f"{mcv6['4f_Ensemble_Weighted_Soft_Voting']['macro_f1']*100:.2f}%",
            f"{mcv6['4f_Ensemble_Weighted_Soft_Voting']['roc_auc_ovr']:.3f} / {mcv6['4f_Ensemble_Weighted_Soft_Voting']['log_loss']:.3f}",
        ],
        [
            "Proposed: Context Meta-Stacking",
            f"{mt['Ensemble_Context_Stacking_DL']['accuracy']*100:.2f}%",
            f"{mt['Ensemble_Context_Stacking_DL']['macro_f1']*100:.2f}%",
            f"{mt['Ensemble_Context_Stacking_DL']['roc_auc_ovr']:.3f} / {mt['Ensemble_Context_Stacking_DL']['log_loss']:.3f}",
            f"{mcv5['4g_Ensemble_Context_Stacking_Proposed']['macro_f1']*100:.2f}%",
            f"{mcv6['4g_Ensemble_Context_Stacking_Proposed']['macro_f1']*100:.2f}%",
            f"{mcv6['4g_Ensemble_Context_Stacking_Proposed']['roc_auc_ovr']:.3f} / {mcv6['4g_Ensemble_Context_Stacking_Proposed']['log_loss']:.3f}",
        ],
        [
            "Proposed: Caruana Stacking (10F)",
            "—", "—", "—", "—",
            f"{mcv6['4h_Ensemble_Caruana_Context_Stacking_6Model']['macro_f1']*100:.2f}%",
            f"{mcv6['4h_Ensemble_Caruana_Context_Stacking_6Model']['roc_auc_ovr']:.3f} / {mcv6['4h_Ensemble_Caruana_Context_Stacking_6Model']['log_loss']:.3f}",
        ],
    ]
    insert_table_before(
        doc, p_bab5, tbl_headers, tbl_rows,
        [4.1, 1.65, 1.75, 2.35, 1.65, 2.15, 2.65],
        highlight_rows={8, 12, 13},
        caption="Tabel 4.5 Perbandingan Lengkap Base Models, IndoBERTweet, dan Strategi Ensemble pada Test Set (n=440) & 10-Fold CV (n=4.401)",
        style_name="normal0",
        font_pt=8.4
    )

    insert_image_before(
        p_bab5,
        os.path.join(FIG_TEAM_DIR, "fig_team_ensemble_comparison.png"),
        5.85,
        "Gambar 4.6 Progresi Macro F1-Score dan Accuracy dari Baseline Klasik hingga Heterogeneous Meta-Ensemble pada Test Set (n=440)",
        style_name="normal0"
    )

    insert_image_before(
        p_bab5,
        os.path.join(FIG_CV_DIR, "fig7_ensemble_5model_vs_6model.png"),
        5.75,
        "Gambar 4.7 Pengaruh Penambahan OOF IndoBERTweet terhadap Performa Ensemble 5-Model vs 6-Model pada 10-Fold Stratified CV (n=4.401)",
        style_name="normal0"
    )

    p3 = insert_paragraph_before(p_bab5, style_name="normal0", align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line_indent_emu=360045, line_spacing=1.5)
    add_formatted_runs(p3, [
        ("Hasil pada Tabel 4.5 serta Gambar 4.6–4.7 menegaskan konsistensi keunggulan strategi ", False, False),
        ("ensemble", False, True),
        (" pada kedua protokol evaluasi. Pada pembagian uji utama (", False, False),
        ("Test Set n = 440", False, True),
        ("), konsolidasi 5 ", False, False),
        ("seed IndoBERTweet", False, True),
        (" melalui ", False, False),
        ("Soft Voting", False, True),
        (" 4 konfigurasi meraih ", False, False),
        ("80,39% Macro F1", True, False),
        (" (Accuracy ", False, False),
        ("80,23%", True, False),
        ("), sedangkan pada ", False, False),
        ("heterogeneous pool", False, True),
        (" lintas 8 arsitektur, penerapan ", False, False),
        ("Caruana Selection + Uncertainty-Gated Context Meta-Stacking", True, True),
        (" berhasil mengatasi fenomena ", False, False),
        ("weak-learner dilution", False, True),
        (" yang terjadi pada ", False, False),
        ("Equal Soft Voting", False, True),
        (" (78,61% → ", False, False),
        ("80,29% Macro F1", True, False),
        (", Accuracy ", False, False),
        ("80,23%", True, False),
        (", ", False, False),
        ("ROC-AUC 0,9552", True, False),
        (", ", False, False),
        ("Log-Loss terendah 0,5919", True, False),
        ("; uji eksak ", False, False),
        ("McNemar", False, True),
        (" p = 0,049 terhadap ", False, False),
        ("IndoBERTweet + Lexicon", False, True),
        (" dan p = 1,41 × 10^-6 terhadap ", False, False),
        ("Logistic Regression", False, True),
        (" paper). Lebih jauh lagi, pada protokol ", False, False),
        ("10-Fold Stratified CV (n = 4.401)", False, True),
        (", pengintegrasian OOF ", False, False),
        ("IndoBERTweet", False, True),
        (" dari Subbab IV.B ke dalam ", False, False),
        ("Context-Aware Meta-Stacking", False, True),
        (" mendongkrak Macro F1 dari 72,66% menjadi ", False, False),
        ("80,03%", True, False),
        (" (dan ", False, False),
        (f"{mcv6['4h_Ensemble_Caruana_Context_Stacking_6Model']['macro_f1']*100:.2f}%", True, False),
        (" melalui ", False, False),
        ("Caruana Selection", False, True),
        ("), sekaligus memangkas ", False, False),
        ("Log-Loss", False, True),
        (" sebesar ", False, False),
        ("24,2%", True, False),
        (" dari 0,7685 pada ", False, False),
        ("IndoBERTweet", False, True),
        (" tunggal menjadi ", False, False),
        ("0,5824", True, False),
        (" dengan kenaikan ", False, False),
        ("ROC-AUC", False, True),
        (" dari 0,9441 menjadi ", False, False),
        ("0,9524", True, False),
        (" — membuktikan nilai tambah nyata kalibrasi probabilitas oleh ", False, False),
        ("meta-ensemble", False, True),
        (".", False, False),
    ], font_size=12.0)

    p_cap_cls_break = insert_paragraph_before(p_bab5, style_name="normal0", align=WD_ALIGN_PARAGRAPH.LEFT, first_line_indent_emu=0, line_spacing=1.0)
    p_cap_cls_break.add_run().add_break(docx.enum.text.WD_BREAK.PAGE)

    ens_best = mt["Ensemble_Context_Stacking_DL"]
    cls_headers = [
        "Kelas Emosi (Test)",
        "Saputri (2018)",
        "Bi-LSTM (IV.A)",
        "Encoder DL",
        "IndoBERTweet (IV.B)",
        "Proposed Ensemble P / R / F1",
    ]
    saputri_f1 = {"cinta": 69.00, "takut": 59.00, "sedih": 80.00, "senang": 69.00, "marah": 70.00}
    bilstm_doc_f1 = {"cinta": 78.00, "takut": 61.00, "sedih": 54.00, "senang": 70.00, "marah": 73.00}
    ibt_ivb_f1 = {"cinta": 78.38, "takut": 80.74, "sedih": 69.66, "senang": 78.49, "marah": 81.58}
    cls_rows = []
    for c_id in ["cinta", "takut", "sedih", "senang", "marah"]:
        ec = ens_best["per_class"][c_id]
        cls_rows.append([
            f"{c_id.capitalize()} (n={ec['support']})",
            f"{saputri_f1[c_id]:.2f}%",
            f"{bilstm_doc_f1[c_id]:.2f}%",
            f"{mt['Encoder_Model']['per_class'][c_id]['f1']*100:.2f}%",
            f"{ibt_ivb_f1[c_id]:.2f}%",
            f"{ec['precision']*100:.1f}% / {ec['recall']*100:.1f}% / {ec['f1']*100:.2f}%",
        ])
    cls_rows.append([
        "Macro Average (n=440)",
        "69.40% (69.73% CV)",
        "67.20% (Acc 67.27%)",
        f"{mt['Encoder_Model']['macro_f1']*100:.2f}%",
        "77.77% (5-seed)",
        f"{ens_best['macro_precision']*100:.2f}% / {ens_best['macro_recall']*100:.2f}% / {ens_best['macro_f1']*100:.2f}%",
    ])
    insert_table_before(
        doc, p_bab5, cls_headers, cls_rows,
        [3.2, 2.2, 2.3, 2.2, 2.6, 3.8],
        highlight_rows={5},
        caption="Tabel 4.6 Evaluasi Per Kelas Emosi pada Test Set (n=440): Saputri (2018), Bi-LSTM, IndoBERTweet (Subbab IV.B), dan Proposed Ensemble",
        style_name="normal0",
        font_pt=9.0
    )

    insert_image_before(
        p_bab5,
        os.path.join(FIG_TEAM_DIR, "fig_team_ensemble_confusion_matrix.png"),
        4.45,
        "Gambar 4.8 Confusion Matrix Context-Aware Meta-Stacking Ensemble pada Test Set (n=440; Acc = 80,23%, Macro F1 = 80,29%)",
        style_name="normal0"
    )

    insert_image_before(
        p_bab5,
        os.path.join(FIG_TEAM_DIR, "fig_team_per_class_f1.png"),
        5.65,
        "Gambar 4.9 Perbandingan F1-Score Per Kelas Emosi antara Base DL, IndoBERTweet, dan Heterogeneous Meta-Ensemble (n=440)",
        style_name="normal0"
    )

    p4 = insert_paragraph_before(p_bab5, style_name="normal0", align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line_indent_emu=360045, line_spacing=1.5)
    add_formatted_runs(p4, [
        ("Berdasarkan Tabel 4.6 serta Gambar 4.8–4.9, sebanyak ", False, False),
        ("353 dari 440 sampel uji (80,23%)", True, False),
        (" berhasil diklasifikasikan secara tepat oleh ", False, False),
        ("Context-Aware Meta-Stacking Ensemble", False, True),
        (". Pada kelas minoritas ", False, False),
        ("takut (fear)", False, True),
        (", performa melonjak dari 59,00% pada Saputri et al. (2018) dan 61,00% pada ", False, False),
        ("Bi-LSTM", False, True),
        (" menjadi ", False, False),
        ("81,97% F1", True, False),
        (" (Precision 87,72%, Recall 76,92%). Kelas ", False, False),
        ("marah (anger)", False, True),
        (" mencapai ", False, False),
        ("84,55% F1", True, False),
        (" (93/110 tepat), ", False, False),
        ("senang (happy)", False, True),
        (" sebesar ", False, False),
        ("80,20% F1", True, False),
        (" (81/101 tepat), ", False, False),
        ("cinta (love)", False, True),
        (" sebesar ", False, False),
        ("80,00% F1", True, False),
        (" (52/64 tepat), serta ", False, False),
        ("sedih (sadness)", False, True),
        (" meningkat menjadi ", False, False),
        ("74,76% F1", True, False),
        (" (+20,76 poin atas ", False, False),
        ("Bi-LSTM", False, True),
        (" dan +5,10 poin atas rata-rata tunggal ", False, False),
        ("IndoBERTweet", False, True),
        (" Subbab IV.B).", False, False),
    ], font_size=12.0)

    p_sp5 = insert_paragraph_before(p_bab5, style_name="normal0", align=WD_ALIGN_PARAGRAPH.LEFT, first_line_indent_emu=0, line_spacing=1.0)
    p_sp5.paragraph_format.space_after = Pt(6)

    # =========================================================================
    # BAB V: KESIMPULAN DAN SARAN (Single opening paragraph, unified metrics)
    # =========================================================================
    kes_paras = [
        [
            ("Berdasarkan rangkaian eksperimen klasifikasi emosi teks Twitter berbahasa Indonesia pada dataset Saputri et al. (2018) / IndoNLU dalam pembagian data standar (3.521 latih, 440 validasi, dan 440 uji) serta validasi silang ", False, False),
            ("10-Fold Stratified CV", False, True),
            (" (4.401 sampel), diperoleh kesimpulan utama sebagai berikut:", False, False),
        ],
        [
            ("1. Evaluasi ", True, False),
            ("Bi-LSTM", True, True),
            (" (Subbab IV.A) berbasis ", False, False),
            ("frozen IndoBERT embeddings", False, True),
            (" meraih Accuracy 67,27% dan Macro F1 67,20% pada ", False, False),
            ("test set", False, True),
            (", dengan kekuatan pada kelas ", False, False),
            ("cinta", False, True),
            (" (78%) dan ", False, False),
            ("marah", False, True),
            (" (73%), namun masih lemah pada kelas ", False, False),
            ("sedih", False, True),
            (" (54%) dan kelas minoritas ", False, False),
            ("takut", False, True),
            (" (61%).", False, False),
        ],
        [
            ("2. ", True, False),
            ("Full fine-tuning IndoBERTweet", True, True),
            (" (Subbab IV.B) menghasilkan Macro F1 ", False, False),
            ("77,77% ± 0,92", True, False),
            (" pada ", False, False),
            ("test set", False, True),
            (" (rata-rata 5 ", False, False),
            ("seed", False, True),
            (") dan ", False, False),
            ("79,99%", True, False),
            (" (Accuracy 79,57%) pada ", False, False),
            ("10-Fold Stratified CV", False, True),
            (". Pemilihan domain korpus pralatih Twitter Indonesia terbukti berpengaruh signifikan (+4,37 poin atas ", False, False),
            ("IndoBERT", False, True),
            (" dengan p = 0,004 dan +5,93 poin atas ", False, False),
            ("XLM-R", False, True),
            (" dengan p = 0,001), sedangkan fusi fitur linguistik secara langsung dalam satu model tunggal belum melampaui varians antar-", False, False),
            ("seed", False, True),
            (" sebesar 2,90 poin (+0,00 poin pada uji 10 ", False, False),
            ("seed", False, True),
            (", p = 0,999).", False, False),
        ],
        [
            ("3. Penggabungan arsitektur ", True, False),
            ("deep learning", True, True),
            (" heterogen (Subbab IV.D) berhasil menyatukan 50 matriks ", False, False),
            (".npy IndoBERTweet", False, True),
            (" dan 4 model neural aliran fitur Saputri et al. (2018) pada kedua protokol evaluasi. Pada ", False, False),
            ("test set", False, True),
            (" (n = 440), ", False, False),
            ("Soft Voting", False, True),
            (" 4 varian ", False, False),
            ("IndoBERTweet", False, True),
            (" meraih ", False, False),
            ("80,39% Macro F1", True, False),
            (" (Accuracy 80,23%), sedangkan metode usulan ", False, False),
            ("Caruana Selection + Uncertainty-Gated Context Meta-Stacking", True, True),
            (" mengatasi ", False, False),
            ("weak-learner dilution", False, True),
            (" (78,61% → ", False, False),
            ("80,29% Macro F1", True, False),
            (", Accuracy ", False, False),
            ("80,23%", True, False),
            (", ", False, False),
            ("ROC-AUC tertinggi 0,9552", True, False),
            (", ", False, False),
            ("Log-Loss terendah 0,5919", True, False),
            (", serta mengangkat kelas ", False, False),
            ("takut", False, True),
            (" ke ", False, False),
            ("81,97% F1", True, False),
            ("). Pada ", False, False),
            ("10-Fold Stratified CV", False, True),
            (" 6 model (n = 4.401), pendekatan ini meraih ", False, False),
            ("80,03%–80,16% Macro F1", True, False),
            (" sekaligus menurunkan ", False, False),
            ("Log-Loss", False, True),
            (" sebesar 24,2% (0,7685 → 0,5824) dibanding ", False, False),
            ("IndoBERTweet", False, True),
            (" tunggal.", False, False),
        ],
        [
            ("4. Arah pengembangan selanjutnya mencakup tiga hal: (a) penyetelan ", True, False),
            ("hyperparameter", False, True),
            (" secara terpisah per ", False, False),
            ("encoder", False, True),
            (" pada eksperimen perbandingan arsitektur pralatih; (b) pemodelan emosi ", False, False),
            ("multi-label", False, True),
            (" dan deteksi sarkasme eksplisit guna menekan tumpang-tindih semantik kelas ", False, False),
            ("sedih", False, True),
            (" dan ", False, False),
            ("marah", False, True),
            ("; serta (c) eksplorasi pendekatan ", False, False),
            ("dynamic instance-level routing", False, True),
            (" untuk lebih mendekati batas atas ", False, False),
            ("Oracle Upper Bound", False, True),
            (" (89,32%–90,00%).", False, False),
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
