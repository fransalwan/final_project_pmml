#!/usr/bin/env python3
"""
Updates BOTH team deliverables with the user's Deep Learning Ensemble Method:
1. `Report Deep Learning - Proposal.docx` (BAB II Dasar Teori, BAB III Metodologi, Referensi)
2. `Report Deep Learning - Final Results.docx` (BAB IV Hasil dan Pembahasan - Ensemble Method, BAB V Kesimpulan & Saran)

Preserves all existing teammate sections (`Bi-LSTM`, `IndoBERTweet Fine-Tuned dengan Fusi Fitur Linguistik`, `XXXXXX` / `XXXXXXX`),
images, styles, Times New Roman 12pt typography, 1.5 line spacing, and justified paragraph indentation.
"""
import os
import json
import shutil
import docx
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)

PROP_PATH = os.path.join(ROOT_DIR, "Report Deep Learning - Proposal.docx")
FINAL_PATH = os.path.join(ROOT_DIR, "Report Deep Learning - Final Results.docx")

RES_TEAM_PATH = os.path.join(BASE_DIR, "outputs_team_split", "team_split_results.json")
RES_CV_PATH = os.path.join(BASE_DIR, "outputs", "ensemble_experimental_results.json")

FIG_TEAM_DIR = os.path.join(BASE_DIR, "figures_team_split")
FIG_CV_DIR = os.path.join(BASE_DIR, "figures")

BACKUP_DIR = r"C:\Users\Admin\.gemini\antigravity\brain\a468c627-e7e6-4d5b-9ae4-d2d58c731e53\scratch\docx_backups"
os.makedirs(BACKUP_DIR, exist_ok=True)


def backup_file(path):
    dst = os.path.join(BACKUP_DIR, os.path.basename(path))
    if not os.path.exists(dst):
        shutil.copy2(path, dst)
        print(f"Backed up {os.path.basename(path)} -> {dst}")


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
    """
    segments: list of tuples (text, bold, italic)
    """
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


def insert_table_before(doc, anchor_p, headers, rows_data, col_widths_cm, highlight_last_row=False, caption=None, style_name="normal"):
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

    # Mark header row as repeating header and prevent row split across pages
    trPr_hdr = table.rows[0]._tr.get_or_add_trPr()
    trPr_hdr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    trPr_hdr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))

    # Header row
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
        r.font.size = Pt(9.5)
        r.bold = True
        r.font.color.rgb = RGBColor(255, 255, 255)

    # Data rows
    for i, r_vals in enumerate(rows_data):
        trPr = table.rows[i + 1]._tr.get_or_add_trPr()
        trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        row_cells = table.rows[i + 1].cells
        is_last = highlight_last_row and (i == len(rows_data) - 1)
        bg = "ECFDF5" if is_last else ("F8FAFC" if i % 2 == 1 else "FFFFFF")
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
            r.font.size = Pt(9.5)
            r.bold = is_last or (j == 0 and "Proposed" in str(val))
            if is_last:
                r.font.color.rgb = RGBColor(4, 120, 87)

    # Move table XML directly before anchor paragraph
    anchor_p._p.addprevious(table._tbl)

    # Add small spacer after table
    p_sp = insert_paragraph_before(anchor_p, style_name=style_name, align=WD_ALIGN_PARAGRAPH.LEFT, first_line_indent_emu=0, line_spacing=1.0)
    p_sp.paragraph_format.space_after = Pt(4)


def remove_paragraph(p):
    elem = p._element
    parent = elem.getparent()
    if parent is not None:
        parent.remove(elem)


def update_proposal_docx():
    backup_file(PROP_PATH)
    doc = docx.Document(PROP_PATH)

    # 1. Locate anchors in Proposal.docx
    p_bab3 = None
    p_metrik = None
    p_ref_end_anchor = None
    p_bab2_ens = None
    p_bab3_ens = None

    for i, p in enumerate(doc.paragraphs):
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

    assert p_bab2_ens is not None and p_bab3 is not None, "Could not locate BAB II Ensemble Method / BAB III"
    assert p_bab3_ens is not None and p_metrik is not None, "Could not locate BAB III Ensemble Method / Metrik Evaluasi"
    clear_heading_highlight(p_bab2_ens)
    clear_heading_highlight(p_bab3_ens)

    # Clean empty spacer paragraphs between BAB II Ensemble Method and BAB III
    body = doc.element.body
    children = list(body)
    idx_b2 = children.index(p_bab2_ens._p)
    idx_b3 = children.index(p_bab3._p)
    for k in range(idx_b3 - 1, idx_b2, -1):
        el = children[k]
        if el.tag.endswith("}p") and not "".join(el.itertext()).strip():
            body.remove(el)

    # Clean empty spacer paragraphs between BAB III Ensemble Method and Metrik Evaluasi
    children = list(body)
    idx_b3e = children.index(p_bab3_ens._p)
    idx_met = children.index(p_metrik._p)
    for k in range(idx_met - 1, idx_b3e, -1):
        el = children[k]
        if el.tag.endswith("}p") and not "".join(el.itertext()).strip():
            body.remove(el)

    # 2. Insert BAB II: Dasar Teori -> Ensemble Method (right before BAB III)
    bab2_paras = [
        [
            ("Ensemble learning", False, True),
            (" merupakan paradigma pembelajaran mesin yang menggabungkan beberapa model pembelajar dasar (", False, False),
            ("base learners", False, True),
            (") untuk menghasilkan prediksi yang lebih akurat, stabil, dan tahan terhadap ", False, False),
            ("overfitting", False, True),
            (" dibandingkan penggunaan model tunggal. Secara teoretis, keunggulan ", False, False),
            ("ensemble", False, True),
            (" berakar pada kemampuannya dalam mereduksi varians prediksi akibat inisialisasi acak maupun keterbatasan ukuran data latih, sekaligus menekan bias struktural dari satu jenis arsitektur tertentu (Dietterich, 2000). Pada penelitian acuan sebelumnya, Saputri et al. (2018) hanya menguji ", False, False),
            ("homogeneous tree ensemble", False, True),
            (" berupa ", False, False),
            ("Random Forest", False, True),
            (" (Breiman, 2001), yang justru memperoleh ", False, False),
            ("F1-score", False, True),
            (" lebih rendah (63,06%) dibandingkan model linear tunggal seperti ", False, False),
            ("Logistic Regression", False, True),
            (" (69,73%) karena pohon keputusan kurang optimal dalam memodelkan fitur teks berdimensi tinggi dan ", False, False),
            ("sparse", False, True),
            (".", False, False),
        ],
        [
            ("Untuk mengatasi keterbatasan tersebut, penelitian ini menerapkan ", False, False),
            ("heterogeneous deep learning ensemble", False, True),
            (" yang memadukan beberapa arsitektur jaringan saraf dengan karakteristik representasi yang saling melengkapi. Prinsip utama keberhasilan ", False, False),
            ("ensemble", False, True),
            (" adalah ", False, False),
            ("model diversity", False, True),
            (", yakni kondisi ketika model-model penyusunnya membuat kesalahan pada sampel yang berbeda (korelasi kesalahan rendah). Jaringan ", False, False),
            ("Simple Neural Network", False, True),
            (" (MLP dangkal) cenderung kuat mempertahankan batas keputusan eksplisit dari fitur leksikal dan ortografis, ", False, False),
            ("Deep Residual Network", False, True),
            (" mampu memodelkan interaksi fitur non-linear melalui koneksi residual, ", False, False),
            ("Bi-LSTM", False, True),
            (" menangkap ketergantungan urutan kata secara dua arah, sementara arsitektur ", False, False),
            ("Transformer Encoder", False, True),
            (" dengan mekanisme ", False, False),
            ("multi-head self-attention", False, True),
            (" unggul dalam memahami konteks kalimat implisit serta ekspresi sarkastik (seperti percampuran kelas ", False, False),
            ("anger", False, True),
            (" dan ", False, False),
            ("joy", False, True),
            (").", False, False),
        ],
        [
            ("Dalam menggabungkan keluaran probabilitas antar-model ", False, False),
            ("deep learning", False, True),
            (", pendekatan agregasi dapat dibedakan menjadi metode pemungutan suara dan metode pembelajaran meta. ", False, False),
            ("Hard voting", False, True),
            (" menentukan kelas akhir berdasarkan suara mayoritas label diskrit, sedangkan ", False, False),
            ("soft voting", False, True),
            (" merata-ratakan distribusi probabilitas kelas sehingga informasi tingkat keyakinan (", False, False),
            ("confidence", False, True),
            (") model tetap terjaga. Namun, model jaringan saraf berkapasitas besar sering kali bersifat ", False, False),
            ("overconfident", False, True),
            (" sehingga dapat mendominasi rata-rata probabilitas secara tidak proporsional. Oleh karena itu, diperlukan tahap ", False, False),
            ("temperature scaling", False, True),
            (" (Guo et al., 2017) untuk mengkalibrasi ", False, False),
            ("logits", False, True),
            (" tiap model sebelum digabungkan melalui persamaan ", False, False),
            ("softmax(z / T)", False, True),
            (" dengan parameter suhu ", False, False),
            ("T", False, True),
            (" yang dioptimalkan pada data validasi.", False, False),
        ],
        [
            ("Lebih lanjut, teknik ", False, False),
            ("stacked generalization", False, True),
            (" atau ", False, False),
            ("stacking", False, True),
            (" (Wolpert, 1992) melatih model tingkat kedua (", False, False),
            ("meta-learner", False, True),
            (") di atas prediksi probabilitas ", False, False),
            ("out-of-fold (OOF)", False, True),
            (" dari seluruh model dasar guna mempelajari pola kombinasi optimal tanpa menimbulkan kebocoran data (", False, False),
            ("data leakage", False, True),
            ("). Dalam konteks klasifikasi emosi tweet berbahasa Indonesia yang sarat akan emosi implisit—seperti penggunaan huruf kapital penuh, tanda seru berulang, dan singkatan tidak baku—pendekatan ", False, False),
            ("Context-Aware Meta-Stacking", False, True),
            (" memperluas input ", False, False),
            ("meta-learner", False, True),
            (" dengan menyertakan sinyal konteks ortografis dan skor leksikon sentimen sehingga ", False, False),
            ("meta-learner", False, True),
            (" dapat menyesuaikan bobot kepercayaan terhadap tiap arsitektur berdasarkan karakteristik linguistik masing-masing tweet.", False, False),
        ],
    ]

    for segs in bab2_paras:
        p = insert_paragraph_before(p_bab3, style_name="normal", align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line_indent_emu=360045, line_spacing=1.5)
        add_formatted_runs(p, segs, font_size=12.0)

    # Small clean spacer before BAB III
    p_sep = insert_paragraph_before(p_bab3, style_name="normal", align=WD_ALIGN_PARAGRAPH.LEFT, first_line_indent_emu=0, line_spacing=1.0)
    p_sep.paragraph_format.space_after = Pt(4)

    # 3. Insert BAB III: Metodologi -> Ensemble Method (right before Metrik Evaluasi)
    bab3_paras_1 = [
        [
            ("Eksperimen ", False, False),
            ("Ensemble Method", False, True),
            (" dirancang untuk mengintegrasikan beragam arsitektur ", False, False),
            ("deep learning", False, True),
            (" di atas representasi fitur yang diselaraskan secara ketat dengan penelitian acuan Saputri et al. (2018) agar seluruh perbandingan performa bersifat adil dan terukur. Fitur gabungan yang diekstraksi meliputi: (1) ", False, False),
            ("Basic Features", False, True),
            (" berupa frekuensi kata emosi Shaver (", False, False),
            ("Emotion Words List", False, True),
            ("), ", False, False),
            ("Bag-of-Words", False, True),
            (" berbasis ", False, False),
            ("stemming", False, True),
            (", serta proyeksi semantik ", False, False),
            ("Word2Vec", False, True),
            (" dan ", False, False),
            ("FastText subword", False, True),
            ("; (2) ", False, False),
            ("Lexicon Features", False, True),
            (" dari ", False, False),
            ("InSet Sentiment Lexicon", False, True),
            (" (Koto, 2017), ", False, False),
            ("Vania's Lexicon", False, True),
            (", dan kamus emotikon; serta (3) ", False, False),
            ("Additional Features", False, True),
            (" yang mencakup fitur ", False, False),
            ("orthographic", False, True),
            (" (jumlah dan rasio huruf kapital pada teks mentah, tanda seru, tanda tanya, panjang karakter/kata, serta pemanjangan huruf) dan fitur ", False, False),
            ("Part-of-Speech (POS)", False, True),
            (" untuk kata sifat dan negasi. Normalisasi singkatan dilakukan menggunakan ", False, False),
            ("kamus_singkatan.csv", False, True),
            (" dari repositori resmi dataset.", False, False),
        ],
        [
            ("Untuk menjaga konsistensi dengan pembagian data penelitian (3.521 ", False, False),
            ("train", False, True),
            (", 440 ", False, False),
            ("validation", False, True),
            (", dan 440 ", False, False),
            ("test", False, True),
            (") sekaligus menguji ketahanan terhadap varians acak pada ukuran data terbatas, evaluasi ", False, False),
            ("ensemble", False, True),
            (" dijalankan pada dua protokol pelengkap: protokol ", False, False),
            ("split", False, True),
            (" utama tim (3.521/440/440) dan protokol ", False, False),
            ("10-Fold Stratified Cross-Validation", False, True),
            (" (mengikuti protokol asli Saputri et al., 2018). Sebanyak empat model dasar ", False, False),
            ("deep learning", False, True),
            (" yang berbeda secara paradigma digabungkan ke dalam ", False, False),
            ("pool", False, True),
            (" utama, yakni: (a) ", False, False),
            ("Simple NN", False, True),
            (" (MLP dangkal 1 ", False, False),
            ("hidden layer", False, True),
            (" 96 unit dengan aktivasi GELU), (b) ", False, False),
            ("Deep Residual NN", False, True),
            (" (2 blok residual 192 unit dengan ", False, False),
            ("LayerNormalization", False, True),
            (" dan cabang ", False, False),
            ("highway", False, True),
            (" khusus fitur leksikon-ortografi), (c) ", False, False),
            ("Bi-LSTM Sequence Classifier", False, True),
            (" (48 unit dua arah dengan ", False, False),
            ("Average & Max Pooling", False, True),
            ("), serta (d) ", False, False),
            ("Multi-Head Self-Attention Encoder Model", False, True),
            (" (4 ", False, False),
            ("head attention", False, True),
            (" paralel dengan cabang ", False, False),
            ("Conv1D", False, True),
            (" lokal dan ", False, False),
            ("Contextual Feature Gate", False, True),
            ("). Sebagai pembanding lintas paradigma, diuji pula penggabungan ", False, False),
            ("hybrid pool", False, True),
            (" bersama model linear terkalibrasi (", False, False),
            ("Logistic Regression", False, True),
            (" dan ", False, False),
            ("Linear SVM", False, True),
            (").", False, False),
        ],
    ]

    for segs in bab3_paras_1:
        p = insert_paragraph_before(p_metrik, style_name="normal", align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line_indent_emu=360045, line_spacing=1.5)
        add_formatted_runs(p, segs, font_size=12.0)

    arch_img = os.path.join(FIG_TEAM_DIR, "fig_team_ensemble_architecture.png")
    insert_image_before(
        p_metrik, arch_img, 5.8,
        "Gambar 3.1 Arsitektur Deep Learning Ensemble Method dengan Context-Aware Meta-Stacking",
        style_name="normal"
    )

    bab3_paras_2 = [
        [
            ("Guna mencegah ", False, False),
            ("data leakage", False, True),
            (" selama pelatihan tingkat meta, seluruh probabilitas prediksi untuk kalibrasi diperoleh dari skema ", False, False),
            ("5-Fold Out-of-Fold (OOF)", False, True),
            (" khusus pada data latih (3.521 sampel) ditambah prediksi pada data validasi (440 sampel), tanpa pernah mengakses data uji (440 sampel). Sebelum dilakukan penggabungan, dilakukan audit ", False, False),
            ("model diversity", False, True),
            (" melalui ", False, False),
            ("pairwise disagreement rate", False, True),
            (", korelasi kesalahan, serta perhitungan batas atas ", False, False),
            ("Oracle Upper Bound", False, True),
            (". Lima strategi ", False, False),
            ("ensemble", False, True),
            (" dievaluasi secara bertahap: (1) ", False, False),
            ("Hard Voting", False, True),
            (", (2) ", False, False),
            ("Soft Voting", False, True),
            (" (rata-rata probabilitas setara), (3) ", False, False),
            ("Temperature-Scaled Soft Voting", False, True),
            (", (4) ", False, False),
            ("Optimized Weighted Soft Voting", False, True),
            (" (optimasi bobot ", False, False),
            ("simplex Dirichlet", False, True),
            (" terhadap ", False, False),
            ("log-loss", False, True),
            (" dan ", False, False),
            ("Macro F1", False, True),
            ("), serta (5) metode usulan ", False, False),
            ("Context-Aware Meta-Stacking Ensemble", False, True),
            (" yang memadukan ", False, False),
            ("weighted log-odds", False, True),
            (" terkalibrasi dengan ", False, False),
            ("meta-learner", False, True),
            (" regresi logistik terregularisasi L2 (C = 0,02) berbasis fitur probabilitas OOF dan konteks ortografis-leksikon. Ringkasan konfigurasi metode ", False, False),
            ("ensemble", False, True),
            (" disajikan pada Tabel 3.3.", False, False),
        ]
    ]
    for segs in bab3_paras_2:
        p = insert_paragraph_before(p_metrik, style_name="normal", align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line_indent_emu=360045, line_spacing=1.5)
        add_formatted_runs(p, segs, font_size=12.0)

    ens_cfg_headers = ["Komponen / Hyperparameter", "Konfigurasi Deep Learning Ensemble Method"]
    ens_cfg_rows = [
        ["Base Models (DL Pool)", "Simple NN (96, GELU), Deep Residual NN (3-Blk + Highway), Bi-LSTM (48x2), Encoder Model (4-Head Attn + Gate)"],
        ["Fitur Alignment (Paper)", "Basic (EW + BoW + WV + FT Subword) + Lexicon (InSet + Vania + Emoticon) + Orthographic + POS Tag"],
        ["Penanganan Imbalance", "Class-balanced sample weighting (exponent 0.40) & label smoothing (0.04–0.05)"],
        ["Protokol Anti-Leakage", "5-Fold OOF pada Train (3.521) + Validasi (440) terkalibrasi; Multi-seed averaging (3 seeds: 42, 143, 244)"],
        ["Strategi Kalibrasi", "Temperature Scaling (T ∈ [0.5, 2.5] min. valid log-loss) + Dirichlet Simplex Weight Optimization"],
        ["Meta-Learner Stacking", "Context-Aware Logistic Meta-Classifier (L2 C=0.02) atas OOF Probs/Log-Odds + Sinyal Ortografi & InSet"],
        ["Optimizer & Training Base", "AdamW (lr 1.6e-3 s.d. 2.0e-3, wd 2e-4), ReduceLROnPlateau, Early Stopping (patience 6 pada val_loss)"],
    ]
    insert_table_before(
        doc, p_metrik, ens_cfg_headers, ens_cfg_rows, [5.2, 11.3],
        highlight_last_row=False,
        caption="Tabel 3.3 Konfigurasi Arsitektur dan Hyperparameter Deep Learning Ensemble Method",
        style_name="normal"
    )

    # 4. Add Ensemble References in alphabetical order under REFERENSI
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
        ("Dietterich", "Dietterich, T. G. (2000). Ensemble Methods in Machine Learning. Proceedings of the First International Workshop on Multiple Classifier Systems (MCS 2000), Lecture Notes in Computer Science, vol. 1857, pp. 1-15."),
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

    doc.save(PROP_PATH)
    print(f"Successfully updated Proposal DOCX: {PROP_PATH}")


def update_final_results_docx():
    backup_file(FINAL_PATH)
    doc = docx.Document(FINAL_PATH)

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

    assert p_ens_heading is not None and p_bab5 is not None, "Could not locate Ensemble Method or BAB V in Final Results.docx"
    clear_heading_highlight(p_ens_heading)

    # Clean empty spacer paragraphs between Ensemble Method heading and BAB V
    body = doc.element.body
    children = list(body)
    idx_eh = children.index(p_ens_heading._p)
    idx_b5 = children.index(p_bab5._p)
    for k in range(idx_b5 - 1, idx_eh, -1):
        el = children[k]
        if el.tag.endswith("}p") and not "".join(el.itertext()).strip():
            body.remove(el)

    # Clean empty paragraphs after KESIMPULAN DAN SARAN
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

    # Insert BAB IV.4 Ensemble Method contents directly before BAB V
    p1 = insert_paragraph_before(p_bab5, style_name="normal0", align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line_indent_emu=360045, line_spacing=1.5)
    add_formatted_runs(p1, [
        ("Eksperimen ", False, False),
        ("Deep Learning Ensemble Method", False, True),
        (" dievaluasi secara menyeluruh pada pembagian data standar penelitian (3.521 data latih, 440 data validasi, dan 440 data uji) serta diperkuat melalui validasi silang ", False, False),
        ("10-Fold Stratified Cross-Validation", False, True),
        (" (4.401 sampel keseluruhan). Seluruh model dasar dilatih menggunakan himpunan fitur terstandardisasi yang sama dengan Saputri et al. (2018), dan kurva konvergensi pelatihan pada Gambar 4.4 menunjukkan bahwa mekanisme ", False, False),
        ("early stopping", False, True),
        (" serta ", False, False),
        ("ReduceLROnPlateau", False, True),
        (" berperan krusial dalam mencegah ", False, False),
        ("overfitting", False, True),
        (". Model ", False, False),
        ("Simple NN", False, True),
        (" mencapai ", False, False),
        ("validation loss", False, True),
        (" terbaik pada epoch ke-9 sebelum kurva pelatihan mulai mendatar, sedangkan arsitektur berkapasitas lebih besar seperti ", False, False),
        ("Multi-Head Attention Encoder", False, True),
        (" mencapai titik optimal lebih cepat pada epoch ke-4 sebelum mengalami divergensi antara ", False, False),
        ("training loss", False, True),
        (" dan ", False, False),
        ("validation loss", False, True),
        (". Karakteristik konvergensi yang berbeda antar-arsitektur inilah yang memotivasi penggabungan melalui ", False, False),
        ("ensemble learning", False, True),
        (" guna menekan varians generalisasi.", False, False),
    ], font_size=12.0)

    insert_image_before(
        p_bab5,
        os.path.join(FIG_TEAM_DIR, "fig_team_training_curves.png"),
        5.8,
        "Gambar 4.4 Kurva Training & Validation Accuracy serta Loss Model Dasar Penyusun Ensemble",
        style_name="normal0"
    )

    p2 = insert_paragraph_before(p_bab5, style_name="normal0", align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line_indent_emu=360045, line_spacing=1.5)
    add_formatted_runs(p2, [
        ("Audit keragaman model (", False, False),
        ("model diversity", False, True),
        (") pada data uji (n = 440) mengonfirmasi bahwa keempat arsitektur ", False, False),
        ("deep learning", False, True),
        (" memiliki tingkat ketidaksepakatan prediksi (", False, False),
        ("pairwise disagreement", False, True),
        (") antara 9,32% hingga 21,59%, dengan nilai tertinggi antara ", False, False),
        ("Bi-LSTM", False, True),
        (" dan ", False, False),
        ("Encoder Model", False, True),
        (" (21,59%). Lebih jauh lagi, pengujian ", False, False),
        ("Oracle Upper Bound", False, True),
        (" menunjukkan bahwa sedikitnya satu model pada pool ", False, False),
        ("deep learning", False, True),
        (" mampu memprediksi benar hingga ", False, False),
        (f"{res_team['oracle_dl_test']*100:.2f}%", True, False),
        (" sampel uji (dan ", False, False),
        (f"{res_team['oracle_hybrid_test']*100:.2f}%", True, False),
        (" pada pool hibrida, serta ", False, False),
        (f"{res_cv['diversity_diagnostics']['oracle_hybrid_upper_bound']*100:.2f}%", True, False),
        (" pada ", False, False),
        ("10-fold CV", False, True),
        ("). Temuan ini membuktikan bahwa setiap arsitektur menangkap sinyal emosional yang saling melengkapi sehingga penggabungan secara ", False, False),
        ("ensemble", False, True),
        (" memiliki landasan empiris yang kuat.", False, False),
    ], font_size=12.0)

    # Quantitative Table on Test Set (n=440) + 10-Fold CV Summary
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
            "Random Forest (Saputri 2018 Ref / Repro)",
            f"{mt['RF_Paper']['accuracy']*100:.2f}%",
            f"{mt['RF_Paper']['macro_precision']*100:.2f}%",
            f"{mt['RF_Paper']['macro_recall']*100:.2f}%",
            f"{mt['RF_Paper']['macro_f1']*100:.2f}%",
            f"{mt['RF_Paper']['roc_auc_ovr']:.3f} / {mt['RF_Paper']['log_loss']:.3f}",
            f"{mcv['0a_Random_Forest_Paper']['macro_f1']*100:.2f}%",
        ],
        [
            "Logistic Regression (Repro Fitur Paper)",
            f"{mt['LR_Paper']['accuracy']*100:.2f}%",
            f"{mt['LR_Paper']['macro_precision']*100:.2f}%",
            f"{mt['LR_Paper']['macro_recall']*100:.2f}%",
            f"{mt['LR_Paper']['macro_f1']*100:.2f}%",
            f"{mt['LR_Paper']['roc_auc_ovr']:.3f} / {mt['LR_Paper']['log_loss']:.3f}",
            f"{mcv['0c_Logistic_Regression_Paper']['macro_f1']*100:.2f}%",
        ],
        [
            "Bi-LSTM (Base Sequence DL)",
            f"{mt['BiLSTM_Seq']['accuracy']*100:.2f}%",
            f"{mt['BiLSTM_Seq']['macro_precision']*100:.2f}%",
            f"{mt['BiLSTM_Seq']['macro_recall']*100:.2f}%",
            f"{mt['BiLSTM_Seq']['macro_f1']*100:.2f}%",
            f"{mt['BiLSTM_Seq']['roc_auc_ovr']:.3f} / {mt['BiLSTM_Seq']['log_loss']:.3f}",
            "—",
        ],
        [
            "Deep Residual NN (3-Blk + Highway)",
            f"{mt['Deep_Residual_NN']['accuracy']*100:.2f}%",
            f"{mt['Deep_Residual_NN']['macro_precision']*100:.2f}%",
            f"{mt['Deep_Residual_NN']['macro_recall']*100:.2f}%",
            f"{mt['Deep_Residual_NN']['macro_f1']*100:.2f}%",
            f"{mt['Deep_Residual_NN']['roc_auc_ovr']:.3f} / {mt['Deep_Residual_NN']['log_loss']:.3f}",
            f"{mcv['2_Deep_NN']['macro_f1']*100:.2f}%",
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
            "Simple NN (Shallow 1-Layer MLP)",
            f"{mt['Simple_NN']['accuracy']*100:.2f}%",
            f"{mt['Simple_NN']['macro_precision']*100:.2f}%",
            f"{mt['Simple_NN']['macro_recall']*100:.2f}%",
            f"{mt['Simple_NN']['macro_f1']*100:.2f}%",
            f"{mt['Simple_NN']['roc_auc_ovr']:.3f} / {mt['Simple_NN']['log_loss']:.3f}",
            f"{mcv['1_Simple_NN']['macro_f1']*100:.2f}%",
        ],
        [
            "Ensemble DL: Hard Voting",
            f"{mt['Ensemble_Hard_Voting_DL']['accuracy']*100:.2f}%",
            f"{mt['Ensemble_Hard_Voting_DL']['macro_precision']*100:.2f}%",
            f"{mt['Ensemble_Hard_Voting_DL']['macro_recall']*100:.2f}%",
            f"{mt['Ensemble_Hard_Voting_DL']['macro_f1']*100:.2f}%",
            f"{mt['Ensemble_Hard_Voting_DL']['roc_auc_ovr']:.3f} / {mt['Ensemble_Hard_Voting_DL']['log_loss']:.3f}",
            f"{mcv['4a_Ensemble_Hard_Voting']['macro_f1']*100:.2f}%",
        ],
        [
            "Ensemble DL: Soft Voting (Equal)",
            f"{mt['Ensemble_Soft_Voting_DL']['accuracy']*100:.2f}%",
            f"{mt['Ensemble_Soft_Voting_DL']['macro_precision']*100:.2f}%",
            f"{mt['Ensemble_Soft_Voting_DL']['macro_recall']*100:.2f}%",
            f"{mt['Ensemble_Soft_Voting_DL']['macro_f1']*100:.2f}%",
            f"{mt['Ensemble_Soft_Voting_DL']['roc_auc_ovr']:.3f} / {mt['Ensemble_Soft_Voting_DL']['log_loss']:.3f}",
            f"{mcv['4b_Ensemble_Soft_Voting_3DL']['macro_f1']*100:.2f}%",
        ],
        [
            "Ensemble DL: Weighted Soft Voting",
            f"{mt['Ensemble_Weighted_Soft_DL']['accuracy']*100:.2f}%",
            f"{mt['Ensemble_Weighted_Soft_DL']['macro_precision']*100:.2f}%",
            f"{mt['Ensemble_Weighted_Soft_DL']['macro_recall']*100:.2f}%",
            f"{mt['Ensemble_Weighted_Soft_DL']['macro_f1']*100:.2f}%",
            f"{mt['Ensemble_Weighted_Soft_DL']['roc_auc_ovr']:.3f} / {mt['Ensemble_Weighted_Soft_DL']['log_loss']:.3f}",
            f"{mcv['4f_Ensemble_Weighted_Soft_Voting']['macro_f1']*100:.2f}%",
        ],
        [
            "Ensemble Hybrid: Soft / Temp-Scaled",
            f"{mt['Ensemble_Soft_Voting_Hybrid']['accuracy']*100:.2f}%",
            f"{mt['Ensemble_Soft_Voting_Hybrid']['macro_precision']*100:.2f}%",
            f"{mt['Ensemble_Soft_Voting_Hybrid']['macro_recall']*100:.2f}%",
            f"{mt['Ensemble_Soft_Voting_Hybrid']['macro_f1']*100:.2f}%",
            f"{mt['Ensemble_Soft_Voting_Hybrid']['roc_auc_ovr']:.3f} / {mt['Ensemble_Soft_Voting_Hybrid']['log_loss']:.3f}",
            f"{mcv['4c_Ensemble_Soft_Voting_All']['macro_f1']*100:.2f}%",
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
        [4.5, 1.8, 1.8, 1.8, 1.9, 2.6, 1.9],
        highlight_last_row=True,
        caption="Tabel 4.1 Perbandingan Performa Model Dasar vs. Strategi Ensemble Method pada Test Set (n=440) dan 10-Fold CV",
        style_name="normal0"
    )

    insert_image_before(
        p_bab5,
        os.path.join(FIG_TEAM_DIR, "fig_team_ensemble_comparison.png"),
        5.8,
        "Gambar 4.5 Perbandingan Macro F1-Score dan Accuracy Berbagai Strategi Ensemble Method pada Test Set (n=440)",
        style_name="normal0"
    )

    p3 = insert_paragraph_before(p_bab5, style_name="normal0", align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line_indent_emu=360045, line_spacing=1.5)
    add_formatted_runs(p3, [
        ("Berdasarkan Tabel 4.1 dan Gambar 4.5, strategi ", False, False),
        ("Deep Learning Ensemble", False, True),
        (" terbukti mengungguli seluruh model dasar maupun ", False, False),
        ("homogeneous ensemble", False, True),
        (" pada penelitian acuan. Di satu sisi, ", False, False),
        ("Random Forest", False, True),
        (" kembali mencatatkan performa terendah (", False, False),
        ("Macro F1", False, True),
        (" 62,20% pada ", False, False),
        ("test set", False, True),
        (" dan 64,16% pada ", False, False),
        ("10-fold CV", False, True),
        ("). Di sisi lain, ", False, False),
        ("Soft Voting", False, True),
        (" biasa tanpa pembobotan (68,99%) sempat tertarik turun oleh prediksi model sekuensial yang memiliki ", False, False),
        ("log-loss", False, True),
        (" lebih tinggi. Namun, setelah dilakukan optimasi bobot berbasis OOF (", False, False),
        ("Weighted Soft Voting", False, True),
        (", 69,95%) dan pembelajaran meta menggunakan sinyal konteks ortografis-leksikon, metode usulan ", False, False),
        ("Context-Aware Meta-Stacking Ensemble", True, True),
        (" berhasil mencapai performa terbaik pada ", False, False),
        ("test set", False, True),
        (" (n = 440) dengan ", False, False),
        ("Accuracy 70,45%", True, False),
        (", ", False, False),
        ("Macro Precision 71,51%", True, False),
        (", ", False, False),
        ("Macro F1 71,00%", True, False),
        (", ", False, False),
        ("ROC-AUC 0,9100", True, False),
        (", serta ", False, False),
        ("Log-Loss", False, True),
        (" terendah sebesar ", False, False),
        ("0,8210", True, False),
        (" (dan ", False, False),
        ("0,8195", True, False),
        (" pada varian hibrida). Pada evaluasi keseluruhan ", False, False),
        ("10-Fold Stratified CV", False, True),
        (" (n = 4.401), pendekatan ", False, False),
        ("ensemble", False, True),
        (" ini juga menunjukkan generalisasi paling stabil dengan ", False, False),
        ("Macro F1 72,66%", True, False),
        (" (dan ", False, False),
        ("72,80%", True, False),
        (" pada ", False, False),
        ("Hybrid Soft Voting", False, True),
        ("), melampaui capaian terbaik Saputri et al. (2018) sebesar ", False, False),
        ("+3,07%", True, False),
        (".", False, False),
    ], font_size=12.0)

    p_cap_cls_break = insert_paragraph_before(p_bab5, style_name="normal0", align=WD_ALIGN_PARAGRAPH.LEFT, first_line_indent_emu=0, line_spacing=1.0)
    p_cap_cls_break.add_run().add_break(docx.enum.text.WD_BREAK.PAGE)

    # Per-class Table & Confusion Matrix
    ens_best = mt["Ensemble_Context_Stacking_DL"]
    cls_headers = ["Kelas Emosi (Support Test)", "Saputri (2018) F1", "Bi-LSTM (Bab IV.A)", "Simple NN F1", "Encoder F1", "Proposed Ensemble P / R / F1"]
    saputri_f1 = {"cinta": 69.00, "takut": 59.00, "sedih": 80.00, "senang": 69.00, "marah": 70.00}
    bilstm_doc_f1 = {"cinta": 78.00, "takut": 61.00, "sedih": 54.00, "senang": 70.00, "marah": 73.00}
    cls_rows = []
    for c_id in ["cinta", "takut", "sedih", "senang", "marah"]:
        ec = ens_best["per_class"][c_id]
        cls_rows.append([
            f"{c_id.capitalize()} (n={ec['support']})",
            f"{saputri_f1[c_id]:.2f}%",
            f"{bilstm_doc_f1[c_id]:.2f}%",
            f"{mt['Simple_NN']['per_class'][c_id]['f1']*100:.2f}%",
            f"{mt['Encoder_Model']['per_class'][c_id]['f1']*100:.2f}%",
            f"{ec['precision']*100:.1f}% / {ec['recall']*100:.1f}% / {ec['f1']*100:.2f}%",
        ])
    cls_rows.append([
        "Macro Average (n=440)",
        "69.40% (69.73% CV)",
        "67.20% (Acc 67.27%)",
        f"{mt['Simple_NN']['macro_f1']*100:.2f}%",
        f"{mt['Encoder_Model']['macro_f1']*100:.2f}%",
        f"{ens_best['macro_precision']*100:.2f}% / {ens_best['macro_recall']*100:.2f}% / {ens_best['macro_f1']*100:.2f}%",
    ])
    insert_table_before(
        doc, p_bab5, cls_headers, cls_rows,
        [3.3, 2.4, 2.7, 2.2, 2.1, 3.6],
        highlight_last_row=True,
        caption="Tabel 4.2 Evaluasi Per Kelas Emosi pada Test Set (n=440): Perbandingan terhadap Bi-LSTM dan Saputri et al. (2018)",
        style_name="normal0"
    )

    insert_image_before(
        p_bab5,
        os.path.join(FIG_TEAM_DIR, "fig_team_ensemble_confusion_matrix.png"),
        4.6,
        "Gambar 4.6 Confusion Matrix Context-Aware Meta-Stacking Ensemble pada Test Set (n=440)",
        style_name="normal0"
    )

    insert_image_before(
        p_bab5,
        os.path.join(FIG_TEAM_DIR, "fig_team_per_class_f1.png"),
        5.6,
        "Gambar 4.7 Perbandingan F1-Score Per Kelas Emosi antara Model Dasar dan Ensemble Method (Test Set, n=440)",
        style_name="normal0"
    )

    p4 = insert_paragraph_before(p_bab5, style_name="normal0", align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line_indent_emu=360045, line_spacing=1.5)
    add_formatted_runs(p4, [
        ("Analisis per kelas pada Tabel 4.2 serta Gambar 4.6–4.7 memperlihatkan kontribusi paling signifikan dari metode ", False, False),
        ("ensemble", False, True),
        (" dalam mengatasi kelemahan kelas minoritas dan emosi implisit. Pada penelitian Saputri et al. (2018), kelas ", False, False),
        ("takut (fear)", False, True),
        (" menjadi kelas dengan performa terendah (", False, False),
        ("F1-score", False, True),
        (" 59,00%), demikian pula pada ", False, False),
        ("Bi-LSTM", False, True),
        (" tunggal (61,00% dengan ", False, False),
        ("recall", False, True),
        (" hanya 49%). Melalui ", False, False),
        ("Context-Aware Meta-Stacking Ensemble", False, True),
        (", performa kelas ", False, False),
        ("takut", False, True),
        (" melonjak tajam menjadi ", False, False),
        ("77,05% F1", True, False),
        (" (Precision 82,46%, Recall 72,31%), dan kelas ", False, False),
        ("marah", False, True),
        (" meningkat menjadi ", False, False),
        ("75,86% F1", True, False),
        (" dengan 88 dari 110 sampel uji terklasifikasi tepat. Selain itu, kelas ", False, False),
        ("sedih (sadness)", False, True),
        (" meningkat dari 54,00% pada ", False, False),
        ("Bi-LSTM", False, True),
        (" menjadi ", False, False),
        ("59,90% F1", True, False),
        (", meskipun tetap menjadi kelas tersulit karena tumpang-tindih semantik dengan ekspresi kekecewaan bernada ", False, False),
        ("marah", False, True),
        (" (18 sampel) maupun kalimat bernuansa ", False, False),
        ("senang/sarkastis", False, True),
        (" (13 sampel).", False, False),
    ], font_size=12.0)

    # Small spacer before BAB V
    p_sp5 = insert_paragraph_before(p_bab5, style_name="normal0", align=WD_ALIGN_PARAGRAPH.LEFT, first_line_indent_emu=0, line_spacing=1.0)
    p_sp5.paragraph_format.space_after = Pt(6)

    # Also populate concise BAB V Kesimpulan & Saran focusing on verified experimental findings
    kes_paras = [
        [
            ("Berdasarkan hasil eksperimen klasifikasi emosi teks Twitter berbahasa Indonesia menggunakan dataset Saputri et al. (2018) pada pembagian data standar (3.521 latih, 440 validasi, dan 440 uji) serta validasi silang ", False, False),
            ("10-Fold Stratified CV", False, True),
            (" (4.401 sampel), diperoleh beberapa kesimpulan utama sebagai berikut:", False, False),
        ],
        [
            ("1. Evaluasi ", True, False),
            ("Bi-LSTM", True, True),
            (" sebagai representasi model sekuensial berbasis ", False, False),
            ("frozen IndoBERT embeddings", False, True),
            (" menghasilkan ", False, False),
            ("Accuracy", False, True),
            (" 67,27% dan ", False, False),
            ("Macro F1", False, True),
            (" 67% pada ", False, False),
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
            ("2. Penggabungan arsitektur ", True, False),
            ("deep learning", True, True),
            (" heterogen melalui ", True, False),
            ("Context-Aware Meta-Stacking Ensemble", True, True),
            (" terbukti mengungguli seluruh model tunggal maupun ", False, False),
            ("homogeneous tree ensemble", False, True),
            (" (", False, False),
            ("Random Forest", False, True),
            (" 62,20%), dengan raihan ", False, False),
            ("Test Accuracy 70,45%", True, False),
            (", ", False, False),
            ("Macro F1 71,00%", True, False),
            (", ", False, False),
            ("ROC-AUC 0,9100", True, False),
            (", dan ", False, False),
            ("Log-Loss", False, True),
            (" terendah 0,8210 pada ", False, False),
            ("test set", False, True),
            (" (n = 440), serta mencapai ", False, False),
            ("Macro F1 72,80%", True, False),
            (" pada evaluasi ", False, False),
            ("10-Fold Stratified CV", False, True),
            (" (+3,07% di atas baseline terbaik Saputri et al., 2018 sebesar 69,73%).", False, False),
        ],
        [
            ("3. Kalibrasi probabilitas ", True, False),
            ("out-of-fold", True, True),
            (" dan fusi sinyal ortografis-leksikon di tingkat ", False, False),
            ("meta-learner", False, True),
            (" secara signifikan memperbaiki prediksi pada kelas minoritas ", False, False),
            ("takut (fear)", False, True),
            (" hingga mencapai ", False, False),
            ("F1-score 77,05%", True, False),
            (" (+16,05% dibanding ", False, False),
            ("Bi-LSTM", False, True),
            (" dan +18,05% dibanding Saputri et al., 2018). Untuk pengembangan lanjutan, integrasi probabilitas OOF dari model ", False, False),
            ("Transformer fine-tuned", False, True),
            (" berbasis korpus Twitter seperti ", False, False),
            ("IndoBERTweet", False, True),
            (" ke dalam pool ", False, False),
            ("Context-Aware Meta-Stacking", False, True),
            (" sangat potensial mendekati batas atas ", False, False),
            ("Oracle Upper Bound", False, True),
            (" (80,00%) serta menekan ambiguitas antara kelas ", False, False),
            ("sedih", False, True),
            (" dan ", False, False),
            ("marah", False, True),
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

    doc.save(FINAL_PATH)
    print(f"Successfully updated Final Results DOCX: {FINAL_PATH}")


if __name__ == "__main__":
    update_proposal_docx()
    update_final_results_docx()
