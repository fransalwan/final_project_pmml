#!/usr/bin/env python3
"""
Builds a polished 12-slide 16:9 widescreen PowerPoint presentation (.pptx)
for the UGM Final Project (MIK226419 - Pembelajaran Mesin Mendalam Lanjut):
`Presentasi_Final_Project_Deep_Learning_Ensemble.pptx`

Updated with full local RTX 3050 IndoBERTweet (.npy) + Multi-Stream Neural Heterogeneous Ensemble results:
- Context-Aware Meta-Stacking: 80.23% Accuracy, 80.29% Macro F1, 0.9552 ROC-AUC, 0.5919 Log-Loss
- IndoBERTweet 4-Config Soft Voting: 80.23% Accuracy, 80.39% Macro F1
- Minority class `takut (fear)` F1: 81.97% (+22.97% vs Saputri et al. 2018)
- Oracle Upper Bound: 89.32% (Hetero DL) / 90.00% (Hybrid)
"""
import os
import json
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)

RES_TEAM_PATH = os.path.join(BASE_DIR, "outputs_team_split", "team_split_results.json")
RES_CV_PATH = os.path.join(BASE_DIR, "outputs", "ensemble_experimental_results.json")
RES_CV6_PATH = os.path.join(BASE_DIR, "outputs", "ensemble_results_with_indobertweet.json")
FIG_TEAM = os.path.join(BASE_DIR, "figures_team_split")
FIG_CV = os.path.join(BASE_DIR, "figures")
UGM_LOGO = r"C:\Users\Admin\.gemini\antigravity\brain\a468c627-e7e6-4d5b-9ae4-d2d58c731e53\scratch\docx_imgs\ugm_logo_transparent.png"

PPTX_OUT = os.path.join(ROOT_DIR, "Presentasi_Final_Project_Deep_Learning_Ensemble.pptx")

C_NAVY = RGBColor(15, 41, 74)
C_NAVY_DARK = RGBColor(10, 26, 48)
C_BLUE = RGBColor(29, 78, 216)
C_PURPLE = RGBColor(109, 40, 217)
C_TEAL = RGBColor(13, 148, 136)
C_EMERALD = RGBColor(4, 120, 87)
C_GOLD = RGBColor(217, 119, 6)
C_RED = RGBColor(185, 28, 28)
C_BG = RGBColor(248, 250, 252)
C_WHITE = RGBColor(255, 255, 255)
C_TEXT = RGBColor(15, 23, 42)
C_MUTED = RGBColor(71, 85, 105)
C_BORDER = RGBColor(203, 213, 225)
C_LIGHT_BLUE = RGBColor(239, 246, 255)
C_LIGHT_TEAL = RGBColor(240, 253, 250)
C_LIGHT_GOLD = RGBColor(255, 251, 235)
C_ROW_ALT = RGBColor(241, 245, 249)

FONT_MAIN = "Calibri"


def set_slide_bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, left, top, width, height, fill_color, line_color=None, line_pt=1.0, rounded=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_color
    if line_color is not None:
        sh.line.color.rgb = line_color
        sh.line.width = Pt(line_pt)
    else:
        sh.line.fill.background()
    if rounded:
        try:
            sh.adjustments[0] = 0.05
        except Exception:
            pass
    return sh


def add_textbox(slide, left, top, width, height, text="", font_size=14, bold=False, italic=False,
                color=C_TEXT, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing=1.15):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    if text:
        r = p.add_run()
        r.text = text
        r.font.name = FONT_MAIN
        r.font.size = Pt(font_size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
    return tb


def add_bullets(slide, left, top, width, height, items, font_size=12.5, color=C_TEXT, space_after=6, line_spacing=1.18):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after)
        if isinstance(item, tuple):
            b_txt, r_txt = item
            r0 = p.add_run()
            r0.text = "• "
            r0.font.name = FONT_MAIN
            r0.font.size = Pt(font_size)
            r0.font.bold = True
            r0.font.color.rgb = C_TEAL

            r1 = p.add_run()
            r1.text = b_txt
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = C_NAVY

            r2 = p.add_run()
            r2.text = r_txt
            r2.font.name = FONT_MAIN
            r2.font.size = Pt(font_size)
            r2.font.color.rgb = color
        else:
            r = p.add_run()
            r.text = "• " + item
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size)
            r.font.color.rgb = color
    return tb


def add_header_and_footer(slide, kicker, title, slide_num, total_slides=12):
    set_slide_bg(slide, C_BG)
    add_rect(slide, 0, 0, 13.333, 0.08, C_NAVY)
    add_rect(slide, 0, 0, 3.2, 0.08, C_TEAL)
    add_textbox(slide, 0.55, 0.18, 10.5, 0.28, kicker.upper(), font_size=10, bold=True, color=C_TEAL)
    add_textbox(slide, 0.55, 0.42, 12.2, 0.52, title, font_size=22.5, bold=True, color=C_NAVY)
    add_rect(slide, 0.55, 0.96, 12.23, 0.02, C_BORDER)
    add_rect(slide, 0, 7.12, 13.333, 0.38, C_WHITE, line_color=C_BORDER, line_pt=0.5)
    add_textbox(slide, 0.55, 7.18, 9.8, 0.26,
                "Final Project PMML (MIK226419) • Klasifikasi Emosi Twitter Bahasa Indonesia • Heterogeneous Deep Learning Ensemble",
                font_size=9, color=C_MUTED)
    add_textbox(slide, 11.4, 7.18, 1.4, 0.26, f"{slide_num} / {total_slides}",
                font_size=9.5, bold=True, color=C_NAVY, align=PP_ALIGN.RIGHT)


def add_notes(slide, notes_text):
    slide.notes_slide.notes_text_frame.text = notes_text


def style_table_cell(cell, text, font_size=10, bold=False, color=C_TEXT, fill_color=None, align=PP_ALIGN.CENTER):
    if fill_color is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill_color
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.06)
    cell.margin_right = Inches(0.06)
    cell.margin_top = Inches(0.02)
    cell.margin_bottom = Inches(0.02)
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = str(text)
    r.font.name = FONT_MAIN
    r.font.size = Pt(font_size)
    r.font.bold = bold
    r.font.color.rgb = color


def add_kpi_card(slide, left, top, width, height, value, label, sublabel, accent_color=C_TEAL):
    add_rect(slide, left, top, width, height, C_WHITE, line_color=C_BORDER, line_pt=1.0, rounded=True)
    add_rect(slide, left, top, 0.08, height, accent_color)
    add_textbox(slide, left + 0.18, top + 0.06, width - 0.25, 0.44, value,
                font_size=22.5, bold=True, color=accent_color)
    add_textbox(slide, left + 0.18, top + 0.50, width - 0.25, 0.26, label,
                font_size=10.8, bold=True, color=C_NAVY)
    add_textbox(slide, left + 0.18, top + 0.74, width - 0.25, 0.24, sublabel,
                font_size=9.2, color=C_MUTED)


def build_presentation():
    with open(RES_TEAM_PATH, "r", encoding="utf-8") as f:
        res_team = json.load(f)
    with open(RES_CV_PATH, "r", encoding="utf-8") as f:
        res_cv = json.load(f)
    with open(RES_CV6_PATH, "r", encoding="utf-8") as f:
        res_cv6 = json.load(f)

    mt = res_team["models_test"]
    mcv = res_cv["models"]
    mcv6 = res_cv6["models"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # SLIDE 1: COVER
    s1 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s1, C_NAVY)
    add_rect(s1, 9.2, 0, 4.133, 7.5, C_NAVY_DARK)
    add_rect(s1, 9.12, 0, 0.08, 7.5, C_TEAL)
    add_rect(s1, 0, 7.36, 13.333, 0.14, C_GOLD)

    add_rect(s1, 0.75, 0.68, 6.2, 0.40, RGBColor(21, 58, 102), line_color=C_TEAL, line_pt=1.0, rounded=True)
    add_textbox(s1, 0.85, 0.74, 6.0, 0.30,
                "FINAL PROJECT  •  PEMBELAJARAN MESIN MENDALAM LANJUT (MIK226419)",
                font_size=10.5, bold=True, color=RGBColor(94, 234, 212))

    add_textbox(s1, 0.75, 1.35, 8.0, 1.85,
                "Model Deep Learning untuk\nKlasifikasi Emosi Teks Bahasa\nIndonesia di Twitter",
                font_size=34, bold=True, color=C_WHITE, line_spacing=1.12)

    add_rect(s1, 0.75, 3.45, 7.85, 0.74, RGBColor(17, 62, 82), line_color=C_TEAL, line_pt=1.0, rounded=True)
    add_textbox(s1, 0.92, 3.54, 7.55, 0.56,
                "Fokus Eksperimen: Heterogeneous Deep Learning Ensemble\n(IndoBERTweet Fusion .npy + Multi-Stream Neural Meta-Stacking)",
                font_size=13.8, bold=True, color=RGBColor(153, 246, 228), line_spacing=1.2)

    add_textbox(s1, 0.75, 4.48, 7.8, 0.32, "TIM PENYUSUN", font_size=10.5, bold=True, color=RGBColor(251, 191, 36))
    members = [
        ("Frans Alwan Purba", "25/563545/PPA/07116"),
        ("Rafel Romero Hirawanto", "25/573260/PPA/07216"),
        ("Sidikara Hakim", "25/573720/PPA/07221"),
        ("Muhammad Fikry Rizal", "25/573936/PPA/07229"),
    ]
    y_m = 4.84
    for m_name, m_nim in members:
        add_textbox(s1, 0.75, y_m, 4.3, 0.30, m_name, font_size=13, bold=True, color=C_WHITE)
        add_textbox(s1, 5.05, y_m, 3.3, 0.30, m_nim, font_size=12.5, color=RGBColor(203, 213, 225))
        y_m += 0.34

    if os.path.exists(UGM_LOGO):
        s1.shapes.add_picture(UGM_LOGO, Inches(10.22), Inches(1.15), width=Inches(2.1))
    add_textbox(s1, 9.5, 3.65, 3.55, 0.35, "DOSEN PENGAMPU",
                font_size=10, bold=True, color=RGBColor(251, 191, 36), align=PP_ALIGN.CENTER)
    add_textbox(s1, 9.45, 3.98, 3.65, 0.55, "Yunita Sari, S.Kom., M.Sc., Ph.D.",
                font_size=13.5, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
    add_rect(s1, 10.1, 4.68, 2.35, 0.02, C_TEAL)
    add_textbox(s1, 9.45, 4.90, 3.65, 1.55,
                "Magister Kecerdasan Artifisial\nDepartemen Ilmu Komputer dan Elektronika\nFakultas MIPA\nUniversitas Gadjah Mada\n2026",
                font_size=11.5, color=RGBColor(203, 213, 225), align=PP_ALIGN.CENTER, line_spacing=1.3)

    add_notes(s1,
        "Selamat siang Ibu Yunita dan rekan-rekan. Kami mempresentasikan hasil Final Project PMML mengenai Klasifikasi Emosi Twitter "
        "Bahasa Indonesia menggunakan Heterogeneous Deep Learning Ensemble yang menggabungkan matriks .npy IndoBERTweet Fusion dengan 4 model neural."
    )

    # SLIDE 2: LATAR BELAKANG & RQ
    s2 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s2, "01 • Pendahuluan", "Latar Belakang, Tantangan Data & Rumusan Masalah", 2)
    add_textbox(s2, 0.55, 1.12, 6.0, 0.35, "Tantangan Utama Klasifikasi Emosi Twitter Indonesia",
                font_size=14, bold=True, color=C_NAVY)

    cards_s2 = [
        (1.55, C_BLUE, "1. Emosi Implisit, Bahasa Gaul & Derau Seed",
         "Tweet pendek dipenuhi singkatan dan sinyal ortografi (ALL CAPS, '!!!'). Bahkan pada Transformer tunggal, derau antar-seed mencapai ~2,90 poin F1."),
        (3.25, C_GOLD, "2. Ketimpangan Kelas Minoritas",
         "Pada dataset Saputri et al. (2018), kelas takut (fear) dan cinta (love) jauh lebih sedikit dibanding marah/senang. Di paper acuan, F1 kelas fear hanya 59%."),
        (4.95, C_RED, "3. Kegagalan Tree Ensemble & Risiko Dilution",
         "Random Forest di paper hanya meraih 63,06% F1 (< LR 69,73%), sementara equal voting lintas kapasitas berisiko terkena weak-learner dilution."),
    ]
    for y_c, acc_c, t_c, b_c in cards_s2:
        add_rect(s2, 0.55, y_c, 6.1, 1.50, C_WHITE, line_color=C_BORDER, line_pt=1.0, rounded=True)
        add_rect(s2, 0.55, y_c, 0.10, 1.50, acc_c)
        add_textbox(s2, 0.78, y_c + 0.12, 5.72, 0.32, t_c, font_size=13, bold=True, color=C_NAVY)
        add_textbox(s2, 0.78, y_c + 0.46, 5.72, 0.96, b_c, font_size=11.3, color=C_MUTED, line_spacing=1.22)

    add_rect(s2, 6.95, 1.15, 5.83, 5.30, C_WHITE, line_color=C_BORDER, line_pt=1.0, rounded=True)
    add_rect(s2, 6.95, 1.15, 5.83, 0.48, C_NAVY)
    add_textbox(s2, 7.15, 1.24, 5.4, 0.32, "Rumusan Masalah Penelitian (RQ1 – RQ4)",
                font_size=13.5, bold=True, color=C_WHITE)

    rqs = [
        ("RQ1", "Bagaimana kinerja masing-masing model deep learning (Non-BERT & IndoBERTweet) pada klasifikasi emosi Twitter Indonesia?", False),
        ("RQ2", "Model / strategi manakah yang menghasilkan performa terbaik berdasarkan Accuracy, Precision, Recall, F1, & Kalibrasi?", False),
        ("RQ3", "Apakah Ensemble Learning (Soft Voting, Caruana Selection, & Meta-Stacking) mampu melampaui model individual?", True),
        ("RQ4", "Seberapa besar peningkatan teknik deep learning & ensemble ini dibandingkan penelitian acuan Saputri et al. (2018)?", False),
    ]
    y_rq = 1.82
    for rq_id, rq_txt, is_focus in rqs:
        box_bg = C_LIGHT_TEAL if is_focus else C_BG
        box_ec = C_TEAL if is_focus else C_BORDER
        add_rect(s2, 7.18, y_rq, 5.38, 1.02, box_bg, line_color=box_ec, line_pt=1.4 if is_focus else 0.8, rounded=True)
        badge_c = C_EMERALD if is_focus else C_NAVY
        add_rect(s2, 7.30, y_rq + 0.16, 0.68, 0.32, badge_c, rounded=True)
        add_textbox(s2, 7.30, y_rq + 0.18, 0.68, 0.28, rq_id, font_size=10.5, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
        add_textbox(s2, 8.10, y_rq + 0.10, 4.35, 0.84, rq_txt,
                    font_size=11.2, bold=is_focus, color=C_EMERALD if is_focus else C_TEXT, line_spacing=1.18)
        y_rq += 1.14

    add_notes(s2, "Tantangan utama meliputi emosi implisit, derau antar-seed ~2,9 poin pada Transformer tunggal, ketimpangan kelas fear, dan risiko dilusi saat menggabungkan model lintas kapasitas.")

    # SLIDE 3: DATASET & PENYELARASAN FITUR
    s3 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s3, "02 • Dataset & Fitur", "Dataset Indonesian Twitter Emotion & Penyelarasan Baris 100%", 3)
    add_kpi_card(s3, 0.55, 1.12, 2.88, 1.05, "4.401", "Total Tweet Valid", "Saputri et al. (IALP 2018) • Kappa 0,917", C_NAVY)
    add_kpi_card(s3, 3.63, 1.12, 2.88, 1.05, "5 Kelas", "Emosi Dasar Shaver", "Marah, Senang, Sedih, Takut, Cinta", C_BLUE)
    add_kpi_card(s3, 6.71, 1.12, 2.88, 1.05, "3521 / 440 / 440", "Split IndoNLU & Tim", "Terverifikasi 100% Identik Baris-demi-Baris", C_TEAL)
    add_kpi_card(s3, 9.79, 1.12, 2.98, 1.05, "50 File .npy", "Matriks Probabilitas", "4 Konfig IndoBERTweet × 5 Seed (RTX 3050)", C_PURPLE)

    add_textbox(s3, 0.55, 2.34, 6.0, 0.32, "Distribusi Kelas pada Split Resmi (IndoNLU / Dataset.xlsx)",
                font_size=13.5, bold=True, color=C_NAVY)
    tbl_s3_shape = s3.shapes.add_table(7, 5, Inches(0.55), Inches(2.72), Inches(6.05), Inches(3.85))
    tbl_s3 = tbl_s3_shape.table
    for j, cw in enumerate([1.85, 1.05, 0.95, 0.95, 1.25]):
        tbl_s3.columns[j].width = Inches(cw)
    for j, h in enumerate(["Kelas Emosi", "Train", "Valid", "Test", "Total (%)"]):
        style_table_cell(tbl_s3.cell(0, j), h, font_size=11, bold=True, color=C_WHITE, fill_color=C_NAVY)

    rows_s3 = [
        ["Marah (anger)", "881", "110", "110", "1.101 (25,0%)"],
        ["Senang (happy)", "814", "102", "101", "1.017 (23,1%)"],
        ["Sedih (sadness)", "798", "99", "100", "997 (22,7%)"],
        ["Takut (fear) *", "519", "65", "65", "649 (14,7%)"],
        ["Cinta (love) *", "509", "64", "64", "637 (14,5%)"],
        ["TOTAL", "3.521", "440", "440", "4.401 (100%)"],
    ]
    for i, rvals in enumerate(rows_s3):
        is_tot = (i == 5)
        is_min = (i in (3, 4))
        bg = C_LIGHT_TEAL if is_tot else (C_LIGHT_GOLD if is_min else (C_WHITE if i % 2 == 0 else C_ROW_ALT))
        for j, val in enumerate(rvals):
            style_table_cell(tbl_s3.cell(i + 1, j), val, font_size=10.8, bold=(is_tot or j == 0),
                             color=C_EMERALD if is_tot else C_TEXT, fill_color=bg,
                             align=PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER)

    add_textbox(s3, 0.55, 6.62, 6.05, 0.30,
                "* Indeks kelas .npy diselaraskan otomatis: [anger, fear, happy, love, sadness] <-> [cinta, takut, sedih, senang, marah].",
                font_size=9.2, italic=True, color=C_MUTED)

    add_rect(s3, 6.85, 2.34, 5.93, 4.30, C_WHITE, line_color=C_BORDER, line_pt=1.0, rounded=True)
    add_rect(s3, 6.85, 2.34, 5.93, 0.45, C_TEAL)
    add_textbox(s3, 7.05, 2.41, 5.5, 0.32, "Dual-Track Feature Alignment (Setara Saputri 2018)",
                font_size=13, bold=True, color=C_WHITE)
    add_bullets(s3, 7.05, 2.88, 5.55, 3.68, [
        ("Teks Mentah (Utuh Kapital): ", "Penting karena tokenizer IndoBERTweet bersifat uncased—sinyal ALL-CAPS, '!', '?' diekstrak sebelum lowercasing."),
        ("Basic Features: ", "Shaver Emotion Words (EW), Bag-of-Words bigram, Word2Vec & FastText Subword (char 3–5 gram)."),
        ("Lexicon Features: ", "InSet Lexicon resmi Koto 2017 (9.071 kata unik), Vania's Lexicon, dan kamus emotikon."),
        ("POS & Slang Normalization: ", "Frekuensi kata sifat & negasi + normalisasi kamus_singkatan.csv resmi."),
        ("Zero Test Leakage: ", "Kalibrasi suhu, Caruana selection, & 5-Fold Meta-CV murni di Validasi (440); Test (440) buta total."),
    ], font_size=11.1, space_after=6, line_spacing=1.18)

    add_notes(s3, "Seluruh baris Train/Valid/Test telah diverifikasi 100% identik antara Dataset.xlsx dan IndoNLU, dengan 50 file .npy diekspor dari GPU RTX 3050 lokal.")

    # SLIDE 4: DASAR TEORI
    s4 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s4, "03 • Dasar Teori", "Mengatasi Weak-Learner Dilution pada Heterogeneous Ensemble", 4)

    add_rect(s4, 0.55, 1.15, 5.90, 2.15, RGBColor(254, 242, 242), line_color=RGBColor(248, 113, 113), line_pt=1.2, rounded=True)
    add_textbox(s4, 0.78, 1.28, 5.45, 0.34, "Jebakan Equal Soft Voting Lintas Kapasitas",
                font_size=13, bold=True, color=C_RED)
    add_bullets(s4, 0.78, 1.68, 5.45, 1.50, [
        ("Weak-Learner Dilution: ", "Merata-ratakan 4 model non-BERT (~70% F1) dengan 4 varian IndoBERTweet (~80% F1) secara 50:50 menarik F1 turun ke 78,61%."),
        ("Zero-Probability Veto: ", "Pada geometric log-odds, prediksi ekstrem salah satu model lemah (p=0,001) dapat memveto konsensus Transformer."),
    ], font_size=11.2, space_after=6)

    add_rect(s4, 6.88, 1.15, 5.90, 2.15, C_LIGHT_TEAL, line_color=C_TEAL, line_pt=1.4, rounded=True)
    add_textbox(s4, 7.10, 1.28, 5.45, 0.34, "Solusi Kami: Caruana Selection + Uncertainty-Gated Stacking",
                font_size=13, bold=True, color=C_EMERALD)
    add_bullets(s4, 7.10, 1.68, 5.45, 1.50, [
        ("Linear Calibrated Simplex: ", "Seleksi bertahap Caruana et al. (2004) mengalokasikan ~70,7% bobot ke IndoBERTweet dan ~29,3% ke sinyal komplementer."),
        ("Uncertainty Gate (Margin < 0,40): ", "Koreksi konteks leksikon/ortografi hanya aktif saat Transformer ragu -> naik ke 80,29% F1 & AUC 0,9552!"),
    ], font_size=11.2, space_after=6)

    pillars = [
        (0.55, C_NAVY, "Pilar 1: Multi-Seed & Fusion Diversity", "Dietterich (2000) & Koto (2021)",
         "Konsolidasi 5 seed menekan varians ~2,90 poin pada IndoBERTweet (2_ortho naik dari 78,62% ke 80,18%), sementara ketidaksepakatan 25–31% dengan model Saputri membuka Oracle 89,32%."),
        (4.76, C_BLUE, "Pilar 2: Temperature + Caruana", "Guo (2017) & Caruana (2004)",
         "Kalibrasi suhu T_m (1,20–1,35 pada IndoBERTweet; 0,80–1,05 pada non-BERT) dilanjutkan Forward Ensemble Selection berbasis Macro-F1 & Brier Score pada Validasi (n=440)."),
        (8.97, C_EMERALD, "Pilar 3: Context-Aware Gating", "Wolpert (1992) + Uncertainty Gate",
         "Meta-learner regresi logistik (5-Fold CV di Validasi) memanfaatkan entropy, margin, kata emosi Shaver, InSet, dan ALL-CAPS khusus pada tweet berambiguitas tinggi."),
    ]
    for x_p, col_p, title_p, cite_p, desc_p in pillars:
        add_rect(s4, x_p, 3.60, 3.81, 3.22, C_WHITE, line_color=C_BORDER, line_pt=1.0, rounded=True)
        add_rect(s4, x_p, 3.60, 3.81, 0.10, col_p)
        add_textbox(s4, x_p + 0.18, 3.82, 3.45, 0.34, title_p, font_size=13.0, bold=True, color=col_p)
        add_textbox(s4, x_p + 0.18, 4.16, 3.45, 0.26, cite_p, font_size=10, italic=True, color=C_MUTED)
        add_textbox(s4, x_p + 0.18, 4.48, 3.45, 2.20, desc_p, font_size=11.0, color=C_TEXT, line_spacing=1.23)

    add_notes(s4, "Slide ini menjelaskan temuan teoretis terpenting kita: mengapa Equal Soft Voting turun ke 78,61% dan bagaimana Caruana Selection + Uncertainty-Gated Meta-Stacking memulihkannya ke 80,29% F1.")

    # SLIDE 5: ARSITEKTUR USULAN
    s5 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s5, "04 • Arsitektur Sistem", "Arsitektur Heterogeneous Deep Learning Ensemble (.npy Integration)", 5)
    add_rect(s5, 0.55, 1.12, 12.23, 4.65, C_WHITE, line_color=C_BORDER, line_pt=1.0, rounded=True)
    arch_p = os.path.join(FIG_TEAM, "fig_team_ensemble_architecture.png")
    if os.path.exists(arch_p):
        s5.shapes.add_picture(arch_p, Inches(1.50), Inches(1.18), width=Inches(10.30))

    stages = [
        (0.55, C_NAVY, "Tahap 1: Dual-Track Input", "Teks mentah (kapital utuh) + Fitur Saputri (EW, BoW, FT/WV, InSet, POS)."),
        (3.67, C_PURPLE, "Tahap 2: 8 Model DL Pool", "4 Konfig IndoBERTweet (5-seed .npy RTX 3050) + 4 Neural Stream (3-seed)."),
        (6.79, C_GOLD, "Tahap 3: Kalibrasi & Caruana", "Temperature Scaling + Caruana Linear Selection murni di Validasi (n=440)."),
        (9.91, C_EMERALD, "Tahap 4: Context Stacking", "Uncertainty Gate (margin < 0,40) -> 80,29% F1 (Stacking) & 80,39% (4-Cfg)."),
    ]
    for x_s, col_s, t_s, b_s in stages:
        add_rect(s5, x_s, 5.90, 2.87, 1.05, C_WHITE, line_color=col_s, line_pt=1.1, rounded=True)
        add_textbox(s5, x_s + 0.12, 5.96, 2.65, 0.28, t_s, font_size=10.6, bold=True, color=col_s)
        add_textbox(s5, x_s + 0.12, 6.24, 2.65, 0.65, b_s, font_size=9.4, color=C_MUTED, line_spacing=1.15)

    add_notes(s5, "Diagram arsitektur memperlihatkan aliran dari Dual-Track Input menuju Pool A (4 IndoBERTweet .npy) dan Pool B (4 Neural Saputri), dikalibrasi oleh Caruana Selection lalu difinalisasi Context Meta-Stacking.")

    # SLIDE 6: KONFIGURASI POOL MODEL & STRATEGI ENSEMBLE
    s6 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s6, "05 • Metodologi & Konfigurasi", "Komposisi 8 Base Deep Learning Models & Strategi Ensemble", 6)

    add_textbox(s6, 0.55, 1.12, 6.3, 0.32, "A. Delapan Model Dasar Penyusun Pool (.npy 440×5)",
                font_size=13.5, bold=True, color=C_NAVY)
    t_b_shape = s6.shapes.add_table(6, 3, Inches(0.55), Inches(1.50), Inches(6.35), Inches(4.35))
    t_b = t_b_shape.table
    for j, w in enumerate([1.85, 2.45, 2.05]):
        t_b.columns[j].width = Inches(w)
    for j, h in enumerate(["Keluarga / Model", "Arsitektur & Fitur", "Bobot Caruana (T)"]):
        style_table_cell(t_b.cell(0, j), h, font_size=10.2, bold=True, color=C_WHITE, fill_color=C_NAVY)

    b_rows = [
        ["IndoBERTweet Base", "Transformer 110M murni (5-seed FP16)", "0,234 (T = 1,20)"],
        ["IndoBERTweet + Ortho", "[CLS] 768 + Cabang 7 Fitur Ortografi", "0,366 (T = 1,35)"],
        ["IndoBERTweet + Lex/Focal", "+ 4 Fitur InSet & Focal Loss (γ=2,0)", "0,107 (T = 1,00–1,20)"],
        ["Simple NN & ResNet", "MLP (96, GELU) & 3-Blk Highway Saputri", "0,148 (T = 0,95–1,10)"],
        ["Bi-LSTM & Encoder", "Bi-LSTM (48×2) & 4-Head Attn + Gate", "0,145 (T = 0,80–1,05)"],
    ]
    for i, rv in enumerate(b_rows):
        bg = C_WHITE if i % 2 == 0 else C_ROW_ALT
        for j, val in enumerate(rv):
            style_table_cell(t_b.cell(i + 1, j), val, font_size=9.8, bold=(j == 0), color=C_NAVY if j == 0 else C_TEXT,
                             fill_color=bg, align=PP_ALIGN.LEFT if j < 2 else PP_ALIGN.CENTER)

    add_rect(s6, 0.55, 5.96, 6.35, 0.96, C_LIGHT_BLUE, line_color=C_BLUE, line_pt=0.9, rounded=True)
    add_textbox(s6, 0.72, 6.02, 6.0, 0.25, "Eksekusi GPU Lokal (Zero Cloud Dependency):", font_size=10.8, bold=True, color=C_BLUE)
    add_textbox(s6, 0.72, 6.28, 6.0, 0.56,
                "Seluruh 20 run IndoBERTweet dieksekusi lokal di NVIDIA RTX 3050 (FP16 AMP, lr=2e-5, max_len=64, batch=32, early stopping val macro-F1), menghasilkan 50 file .npy terverifikasi.",
                font_size=9.8, color=C_TEXT, line_spacing=1.18)

    add_textbox(s6, 7.15, 1.12, 5.6, 0.32, "B. Strategi Agregasi Ensemble yang Diuji",
                font_size=13.5, bold=True, color=C_NAVY)
    ens_strats = [
        ("1. Hard & Equal Soft Voting", "Suara mayoritas (78,99%) & rata-rata setara 8 model (78,61% — terdampak dilusi).", False),
        ("2. Temperature-Scaled Voting", "Kalibrasi suhu T_m meminimalkan valid log-loss (78,93% F1).", False),
        ("3. IndoBERTweet 4-Config Vote", "Rata-rata probabilitas 4 varian fusi IndoBERTweet -> 80,39% Macro F1.", True),
        ("4. Caruana Weighted Calibrated", "Forward selection pada ruang probabilitas linear terkalibrasi -> 80,24% F1.", False),
        ("5. Context-Aware Meta-Stacking (Proposed)", "5-Fold Valid CV Meta-Learner + Uncertainty Gate (margin < 0,40) -> 80,29% Macro F1, AUC tertinggi 0,9552, LogLoss 0,5919.", True),
    ]
    y_e = 1.50
    for e_t, e_d, is_hi in ens_strats:
        h_box = 1.18 if "Context-Aware" in e_t else 0.96
        add_rect(s6, 7.15, y_e, 5.63, h_box, C_LIGHT_TEAL if is_hi else C_WHITE,
                 line_color=C_EMERALD if is_hi else C_BORDER, line_pt=1.4 if is_hi else 0.9, rounded=True)
        add_textbox(s6, 7.32, y_e + 0.07, 5.30, 0.28, e_t,
                    font_size=11.4, bold=True, color=C_EMERALD if is_hi else C_NAVY)
        add_textbox(s6, 7.32, y_e + 0.35, 5.30, h_box - 0.40, e_d,
                    font_size=10.2, color=C_TEXT, line_spacing=1.16)
        y_e += h_box + 0.10

    add_notes(s6, "Tabel kiri merinci bobot Caruana yang dipelajari otomatis di data validasi: ~70,7% pada keluarga IndoBERTweet dan ~29,3% pada model neural komplementer.")

    # SLIDE 7: KURVA KONVERGENSI & AUDIT DIVERSITY
    s7 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s7, "06 • Diagnostik & Keragaman", "Perbedaan Rezim Konvergensi & Lonjakan Oracle Upper Bound", 7)

    add_rect(s7, 0.55, 1.12, 7.55, 5.75, C_WHITE, line_color=C_BORDER, line_pt=1.0, rounded=True)
    tc_path = os.path.join(FIG_TEAM, "fig_team_training_curves.png")
    if os.path.exists(tc_path):
        s7.shapes.add_picture(tc_path, Inches(0.68), Inches(1.20), width=Inches(7.30))
    add_textbox(s7, 0.70, 6.42, 7.25, 0.38,
                "IndoBERTweet + Ortho mencapai val_F1 terbaik di epoch 3 (T=1,35); Simple NN konvergen gradual hingga epoch 12 (T=0,95).",
                font_size=9.5, italic=True, color=C_MUTED, align=PP_ALIGN.CENTER)

    add_kpi_card(s7, 8.32, 1.12, 4.46, 1.12, "25,0% – 30,9%", "Cross-Paradigm Disagreement",
                 "Antara IndoBERTweet vs Neural Saputri (3,2–3,4% internal BERT)", C_PURPLE)
    add_kpi_card(s7, 8.32, 2.38, 4.46, 1.12, "89,32% / 90,00%", "Oracle Upper Bound (Test n=440)",
                 "Naik dari 78,64% (Non-BERT) ke 89,32% (Hetero DL) & 90,0% (Hybrid)", C_EMERALD)

    add_rect(s7, 8.32, 3.66, 4.46, 3.21, C_WHITE, line_color=C_BORDER, line_pt=1.0, rounded=True)
    add_rect(s7, 8.32, 3.66, 4.46, 0.42, C_NAVY)
    add_textbox(s7, 8.48, 3.72, 4.15, 0.30, "Mengapa Kalibrasi Suhu Krusial?", font_size=12, bold=True, color=C_WHITE)
    add_bullets(s7, 8.48, 4.18, 4.15, 2.60, [
        ("Overconfidence BERT: ", "Setelah epoch 3, train_acc IndoBERTweet mendekati 98% sehingga logit perlu dilunakkan (T = 1,20–1,35)."),
        ("Stabilitas Multi-Seed: ", "Rata-rata 5 seed mendongkrak 2_ortho dari 78,62% ± 0,66% menjadi 80,18% Macro F1."),
        ("Komplementaritas Tinggi: ", "89,32% sampel uji berhasil dijawab benar oleh minimal satu model di pool heterogen."),
    ], font_size=10.8, space_after=7, line_spacing=1.18)

    add_notes(s7, "Grafik kiri memperlihatkan kontras rezim konvergensi antara Transformer pralatih (epoch 3) dan aliran fitur Saputri (epoch 12), sementara Oracle Upper Bound menembus 89,32%.")

    # SLIDE 8: HASIL UTAMA TEST SET (n=440)
    s8 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s8, "07 • Hasil Eksperimen Utama", "Progresi Performa: Klasik → Non-BERT DL → IndoBERTweet → Ensemble", 8)

    add_kpi_card(s8, 0.55, 1.08, 3.92, 0.98, "80,23% Acc | 80,29% F1", "Context-Aware Meta-Stacking (Test)",
                 "ROC-AUC tertinggi 0,9552 • Log-Loss terendah 0,5919", C_EMERALD)
    add_kpi_card(s8, 4.70, 1.08, 3.92, 0.98, "80,39% (Test) | 80,16% (10F)", "Kedua Protokol Tembus >80% F1",
                 "Test 4-Cfg: 80,39% • 10F 6M: 80,03%–80,16% (LogLoss 0,5824)", C_PURPLE)
    add_kpi_card(s8, 8.85, 1.08, 3.92, 0.98, "p = 0,049 & 1,4e-6", "Signifikansi Statistik McNemar",
                 "Unggul signifikan vs IndoBERTweet Lex (p<0,05) & LR Paper", C_GOLD)

    add_rect(s8, 0.55, 2.20, 6.35, 4.72, C_WHITE, line_color=C_BORDER, line_pt=1.0, rounded=True)
    comp_p = os.path.join(FIG_TEAM, "fig_team_ensemble_comparison.png")
    if os.path.exists(comp_p):
        s8.shapes.add_picture(comp_p, Inches(0.63), Inches(2.50), width=Inches(6.18))
    add_textbox(s8, 0.70, 6.38, 6.05, 0.42,
                "Garis merah: Saputri et al. 2018 (69,73%) • Garis ungu: Benchmark IndoNLU Koto et al. 2021 (76,00%).",
                font_size=9.2, italic=True, color=C_MUTED, align=PP_ALIGN.CENTER)

    t8_shape = s8.shapes.add_table(12, 5, Inches(7.05), Inches(2.20), Inches(5.73), Inches(4.72))
    t8 = t8_shape.table
    for j, w in enumerate([2.35, 0.82, 0.84, 0.86, 0.86]):
        t8.columns[j].width = Inches(w)
    for j, h in enumerate(["Model / Strategi", "Acc", "Macro F1", "AUC", "LogLoss"]):
        style_table_cell(t8.cell(0, j), h, font_size=9.2, bold=True, color=C_WHITE, fill_color=C_NAVY)

    def fp(v):
        return f"{v*100:.2f}%".replace(".", ",")

    def fn(v, d=3):
        return f"{v:.{d}f}".replace(".", ",")

    rows_s8 = [
        ["Random Forest (Saputri)", fp(mt['RF_Paper']['accuracy']), fp(mt['RF_Paper']['macro_f1']), fn(mt['RF_Paper']['roc_auc_ovr']), fn(mt['RF_Paper']['log_loss'])],
        ["Logistic Reg. (Paper)", fp(mt['LR_Paper']['accuracy']), fp(mt['LR_Paper']['macro_f1']), fn(mt['LR_Paper']['roc_auc_ovr']), fn(mt['LR_Paper']['log_loss'])],
        ["Bi-LSTM / Encoder DL", fp(mt['Encoder_Model']['accuracy']), fp(mt['Encoder_Model']['macro_f1']), fn(mt['Encoder_Model']['roc_auc_ovr']), fn(mt['Encoder_Model']['log_loss'])],
        ["Simple NN (Fitur Paper)", fp(mt['Simple_NN']['accuracy']), fp(mt['Simple_NN']['macro_f1']), fn(mt['Simple_NN']['roc_auc_ovr']), fn(mt['Simple_NN']['log_loss'])],
        ["Ensemble DL (Tanpa BERT)", fp(mt['Ensemble_NonPT_DL_Stacking']['accuracy']), fp(mt['Ensemble_NonPT_DL_Stacking']['macro_f1']), fn(mt['Ensemble_NonPT_DL_Stacking']['roc_auc_ovr']), fn(mt['Ensemble_NonPT_DL_Stacking']['log_loss'])],
        ["IndoBERTweet 1_Baseline", fp(mt['IndoBERTweet_1_Baseline']['accuracy']), fp(mt['IndoBERTweet_1_Baseline']['macro_f1']), fn(mt['IndoBERTweet_1_Baseline']['roc_auc_ovr']), fn(mt['IndoBERTweet_1_Baseline']['log_loss'])],
        ["IndoBERTweet 2_Ortho", fp(mt['IndoBERTweet_2_Ortho']['accuracy']), fp(mt['IndoBERTweet_2_Ortho']['macro_f1']), fn(mt['IndoBERTweet_2_Ortho']['roc_auc_ovr']), fn(mt['IndoBERTweet_2_Ortho']['log_loss'])],
        ["IndoBERTweet 3_Lexicon", fp(mt['IndoBERTweet_3_Lexicon']['accuracy']), fp(mt['IndoBERTweet_3_Lexicon']['macro_f1']), fn(mt['IndoBERTweet_3_Lexicon']['roc_auc_ovr']), fn(mt['IndoBERTweet_3_Lexicon']['log_loss'])],
        ["IndoBERTweet 4-Cfg Vote", fp(mt['Ensemble_IndoBERTweet_4Config']['accuracy']), fp(mt['Ensemble_IndoBERTweet_4Config']['macro_f1']), fn(mt['Ensemble_IndoBERTweet_4Config']['roc_auc_ovr']), fn(mt['Ensemble_IndoBERTweet_4Config']['log_loss'])],
        ["Hetero Equal Soft Vote", fp(mt['Ensemble_Soft_Voting_DL']['accuracy']), fp(mt['Ensemble_Soft_Voting_DL']['macro_f1']), fn(mt['Ensemble_Soft_Voting_DL']['roc_auc_ovr']), fn(mt['Ensemble_Soft_Voting_DL']['log_loss'])],
        ["Context Meta-Stacking", fp(mt['Ensemble_Context_Stacking_DL']['accuracy']), fp(mt['Ensemble_Context_Stacking_DL']['macro_f1']), fn(mt['Ensemble_Context_Stacking_DL']['roc_auc_ovr']), fn(mt['Ensemble_Context_Stacking_DL']['log_loss'])],
    ]
    for i, rv in enumerate(rows_s8):
        is_best = i in (8, 10)
        bg = C_LIGHT_TEAL if is_best else (C_WHITE if i % 2 == 0 else C_ROW_ALT)
        for j, val in enumerate(rv):
            style_table_cell(t8.cell(i + 1, j), val, font_size=8.8, bold=(is_best or j == 0),
                             color=C_EMERALD if is_best else C_TEXT, fill_color=bg,
                             align=PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER)

    add_notes(s8, "Hasil kuantitatif utama pada Test Set n=440: Context-Aware Meta-Stacking mencapai 80,29% Macro F1 dengan AUC 0,9552 dan LogLoss 0,5919, sedangkan Soft Voting 4 varian IndoBERTweet mencapai 80,39% Macro F1.")

    # SLIDE 9: ANALISIS PER KELAS & CONFUSION MATRIX
    s9 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s9, "08 • Analisis Per Kelas", "Confusion Matrix & Lompatan Kelas Minoritas Takut (+22,97 Poin F1)", 9)

    add_rect(s9, 0.55, 1.12, 5.25, 5.80, C_WHITE, line_color=C_BORDER, line_pt=1.0, rounded=True)
    cm_p = os.path.join(FIG_TEAM, "fig_team_ensemble_confusion_matrix.png")
    if os.path.exists(cm_p):
        s9.shapes.add_picture(cm_p, Inches(0.75), Inches(1.22), width=Inches(4.85))
    add_textbox(s9, 0.70, 6.28, 4.95, 0.52,
                "353 dari 440 tweet uji terklasifikasi tepat (Acc 80,23%).\nMarah: 93/110 • Senang: 81/101 • Sedih: 77/100 • Cinta: 52/64 • Takut: 50/65.",
                font_size=9.6, italic=True, color=C_MUTED, align=PP_ALIGN.CENTER)

    add_rect(s9, 6.02, 1.12, 6.76, 3.45, C_WHITE, line_color=C_BORDER, line_pt=1.0, rounded=True)
    pc_p = os.path.join(FIG_TEAM, "fig_team_per_class_f1.png")
    if os.path.exists(pc_p):
        s9.shapes.add_picture(pc_p, Inches(6.14), Inches(1.20), width=Inches(6.52))

    gains = [
        (6.02, C_EMERALD, "Takut (Fear, n=65)", "81,97% F1", "+22,97% vs Saputri (59%)\nPrecision 87,7% • Recall 76,9%"),
        (8.34, C_BLUE, "Marah & Cinta", "84,55% & 80,0%", "Marah +14,55% vs Paper\nCinta +11,00% vs Paper (69%)"),
        (10.66, C_GOLD, "Sedih (Sadness, n=100)", "74,76% F1", "+20,76% vs Bi-LSTM (54%)\n+3,33% vs IndoBERTweet Lex"),
    ]
    for x_g, col_g, t_g, v_g, s_g in gains:
        add_rect(s9, x_g, 4.74, 2.12, 2.18, C_WHITE, line_color=col_g, line_pt=1.2, rounded=True)
        add_rect(s9, x_g, 4.74, 2.12, 0.36, col_g)
        add_textbox(s9, x_g + 0.06, 4.78, 2.00, 0.28, t_g, font_size=9.6, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
        add_textbox(s9, x_g + 0.06, 5.22, 2.00, 0.45, v_g, font_size=17.5, bold=True, color=col_g, align=PP_ALIGN.CENTER)
        add_textbox(s9, x_g + 0.08, 5.75, 1.96, 1.05, s_g, font_size=9.4, color=C_MUTED, align=PP_ALIGN.CENTER, line_spacing=1.22)

    add_notes(s9, "Seluruh 5 kelas emosi kini melampaui 74,7% F1, dengan kelas minoritas takut (fear) melonjak 22,97 poin menjadi 81,97% F1.")

    # SLIDE 10: VALIDASI 10-FOLD CV 5-MODEL VS 6-MODEL (+INDOBERTWEET)
    s10 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s10, "09 • Integrasi 10-Fold CV", "Integrasi oof_IndoBERTweet.npy (6 Model) pada 10-Fold Stratified CV (n=4.401)", 10)

    add_rect(s10, 0.55, 1.12, 6.02, 3.82, C_WHITE, line_color=C_BORDER, line_pt=1.0, rounded=True)
    ab_p = os.path.join(FIG_CV, "fig7_ensemble_5model_vs_6model.png")
    if os.path.exists(ab_p):
        s10.shapes.add_picture(ab_p, Inches(0.65), Inches(1.48), width=Inches(5.82))
    add_textbox(s10, 0.70, 1.18, 5.72, 0.28, "A. Perbandingan Strategi Ensemble: 5-Model vs 6-Model (10-Fold CV)",
                font_size=10.2, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER)

    add_rect(s10, 6.76, 1.12, 6.02, 3.82, C_WHITE, line_color=C_BORDER, line_pt=1.0, rounded=True)
    w_p = os.path.join(FIG_CV, "fig9_learned_weights_6model.png")
    if os.path.exists(w_p):
        s10.shapes.add_picture(w_p, Inches(6.86), Inches(1.58), width=Inches(5.82))
    add_textbox(s10, 6.91, 1.18, 5.72, 0.28, "B. Alokasi Bobot Weighted Soft Voting Pool 6 Model (10-Fold CV)",
                font_size=10.2, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER)

    add_rect(s10, 0.55, 5.12, 12.23, 1.80, C_WHITE, line_color=C_TEAL, line_pt=1.1, rounded=True)
    add_rect(s10, 0.55, 5.12, 0.10, 1.80, C_TEAL)
    add_textbox(s10, 0.80, 5.22, 11.8, 0.30, "Dampak Penggabungan Pool 6 Model (+oof_IndoBERTweet.npy) pada 10-Fold CV:",
                font_size=12.3, bold=True, color=C_NAVY)
    add_bullets(s10, 0.80, 5.56, 11.8, 1.30, [
        ("Lonjakan F1 72,66% → 80,03%–80,16%: ", "Penambahan OOF IndoBERTweet melesatkan Context Meta-Stacking menjadi 80,03% (79,62% Acc) & Caruana Selection mencapai 80,16% F1 (bobot BERT 67,1%)."),
        ("Pangkas Log-Loss -24,2% (0,7685 → 0,5824) & +ROC-AUC: ", "Meski IndoBERTweet tunggal meraih 79,99% F1, Log-Loss-nya tinggi (0,7685); Ensemble menekan Log-Loss ke 0,5824 dan menaikkan ROC-AUC 0,9441 → 0,9524."),
    ], font_size=11.0, space_after=5, line_spacing=1.18)

    add_notes(s10, "Pada 10-Fold Stratified CV 6 model (+oof_IndoBERTweet.npy), Context Meta-Stacking melonjak dari 72,66% ke 80,03% (Caruana 80,16%) sekaligus memangkas Log-Loss 24,2% dari 0,7685 menjadi 0,5824 dan menaikkan ROC-AUC dari 0,9441 menjadi 0,9524.")

    # SLIDE 11: STUDI KASUS KUALITATIF
    s11 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s11, "10 • Analisis Kualitatif", "Studi Kasus Nyata: Tweet Emosi Implisit yang Diselamatkan Ensemble", 11)

    t11_shape = s11.shapes.add_table(5, 6, Inches(0.55), Inches(1.15), Inches(12.23), Inches(4.10))
    t11 = t11_shape.table
    for j, w in enumerate([5.73, 1.15, 1.15, 1.15, 1.25, 1.80]):
        t11.columns[j].width = Inches(w)
    for j, h in enumerate(["Potongan Tweet Asli (Indonesian Twitter)", "Label Asli", "LR / DeepNN", "Simple NN", "Encoder", "Ensemble (Ours)"]):
        style_table_cell(t11.cell(0, j), h, font_size=10.2, bold=True, color=C_WHITE, fill_color=C_NAVY)

    case_rows = [
        [
            "\"Ganti presiden? Siapa takut...hanya siapa calonnya? Apa si doi yg onoh? Ih gak syudih\"",
            "anger", "fear / fear", "anger", "anger", "anger (Diselamatkan)"
        ],
        [
            "\"Gue emang cuek sih, bgt bgt malah tp kl ada yg buat risih atau gak nyaman ya hati2 aja lah pokoknya..\"",
            "anger", "fear / fear", "fear", "fear", "anger (Meta-Gate)"
        ],
        [
            "\"Rencana gak pulang mau garap project, ternyata gak tersentuh sama sekali.. Tau gini mah pulang weh.. hm, hikmah ramadhan...\"",
            "sadness", "joy / joy", "sadness", "sadness", "sadness (Kontekstual)"
        ],
        [
            "\"PLN emg php surat edaran maintain sampe jam 1 tapi skg udh jam 2.40 listrik belum hidup jg. Kalau telat dikit langsung denda...\"",
            "anger", "anger / fear", "anger", "fear", "anger (Konsensus)"
        ],
    ]
    for i, rv in enumerate(case_rows):
        bg = C_WHITE if i % 2 == 0 else C_ROW_ALT
        for j, val in enumerate(rv):
            is_ens = (j == 5)
            is_true = (j == 1)
            style_table_cell(t11.cell(i + 1, j), val, font_size=10.0, bold=(is_ens or is_true),
                             color=C_EMERALD if is_ens else (C_NAVY if is_true else C_TEXT),
                             fill_color=C_LIGHT_TEAL if is_ens else bg,
                             align=PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER)

    add_rect(s11, 0.55, 5.45, 5.95, 1.48, C_LIGHT_TEAL, line_color=C_TEAL, line_pt=1.0, rounded=True)
    add_textbox(s11, 0.72, 5.54, 5.6, 0.28, "Mekanisme Penyelamatan oleh Ensemble",
                font_size=11.5, bold=True, color=C_EMERALD)
    add_textbox(s11, 0.72, 5.84, 5.6, 1.00,
                "Kata kunci literal seperti 'takut' atau 'hikmah ramadhan' sering mengecoh model linear/dangkal pada kalimat retoris dan sarkastik. Representasi kontekstual IndoBERTweet + sinyal ortografi di Meta-Gate berhasil membedakan sindiran marah dan penyesalan sedih.",
                font_size=10.0, color=C_TEXT, line_spacing=1.18)

    add_rect(s11, 6.83, 5.45, 5.95, 1.48, C_LIGHT_GOLD, line_color=C_GOLD, line_pt=1.0, rounded=True)
    add_textbox(s11, 7.00, 5.54, 5.6, 0.28, "Analisis Error Tersisa pada Confusion Matrix",
                font_size=11.5, bold=True, color=C_GOLD)
    add_textbox(s11, 7.00, 5.84, 5.6, 1.00,
                "Kesalahan tersisa paling banyak berada di perbatasan sedih ↔ marah (11 sampel sedih diprediksi marah; 9 sampel marah diprediksi sedih) pada keluhan publik yang mencampurkan kekecewaan dan kemarahan secara bersamaan.",
                font_size=10.0, color=C_TEXT, line_spacing=1.18)

    add_notes(s11, "Studi kasus nyata menunjukkan bagaimana Ensemble mengatasi jebakan kata kunci literal ('siapa takut' -> anger, bukan fear).")

    # SLIDE 12: KESIMPULAN & SARAN
    s12 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s12, "11 • Kesimpulan & Saran", "Kesimpulan Utama (Jawaban RQ1–RQ4) & Arah Pengembangan", 12)

    rq_cards = [
        (0.55, 1.15, C_NAVY, "Jawaban RQ1 — Kinerja Model Individual",
         "Model DL non-pralatih meraih 67,42%–71,66% F1; fine-tuning IndoBERTweet melompat ke 77,77% (single) / 78,53%–80,18% (5-seed .npy) di Test & 79,99% F1 pada 10-Fold CV."),
        (6.82, 1.15, C_EMERALD, "Jawaban RQ2 — Performa & Kalibrasi Terbaik",
         "Test (n=440): 4-Cfg BERT Vote 80,39% F1 & Context Meta-Stacking 80,29% F1 (AUC 0,9552, Loss 0,5919). 10-Fold CV (n=4.401): 80,03%–80,16% F1 (Log-Loss terendah 0,5824)."),
        (0.55, 3.12, C_BLUE, "Jawaban RQ3 — Dampak Ensemble Learning",
         "YA. Ensemble menekan varians antar-seed (~2,9 poin), mengatasi weak-learner dilution (78,61% -> 80,29%), memangkas Log-Loss 24,2% di 10F CV (0,7685 -> 0,5824), & signifikan (p < 0,05)."),
        (6.82, 3.12, C_GOLD, "Jawaban RQ4 — Perbandingan vs Saputri et al. (2018)",
         "Unggul +10,56% s.d. +10,66% di atas Logistic Regression paper (69,73%, p = 1,41e-6), +17,3% di atas Random Forest (63,06%), dan mengangkat kelas takut dari 59% ke 81,97% F1."),
    ]
    for x_r, y_r, col_r, t_r, b_r in rq_cards:
        add_rect(s12, x_r, y_r, 5.96, 1.78, C_WHITE, line_color=col_r, line_pt=1.2, rounded=True)
        add_rect(s12, x_r, y_r, 5.96, 0.38, col_r)
        add_textbox(s12, x_r + 0.16, y_r + 0.05, 5.64, 0.30, t_r, font_size=11.8, bold=True, color=C_WHITE)
        add_textbox(s12, x_r + 0.16, y_r + 0.46, 5.64, 1.24, b_r, font_size=11.0, color=C_TEXT, line_spacing=1.21)

    add_rect(s12, 0.55, 5.10, 8.65, 1.82, C_LIGHT_BLUE, line_color=C_BLUE, line_pt=1.0, rounded=True)
    add_textbox(s12, 0.75, 5.20, 8.25, 0.30, "Saran Pengembangan Lanjutan", font_size=12.5, bold=True, color=C_NAVY)
    add_bullets(s12, 0.75, 5.52, 8.25, 1.32, [
        ("Pemodelan Multi-Label & Emosi Campuran: ", "Menangani tumpang-tindih alami kelas sedih dan marah pada keluhan publik guna mendekati Oracle 89,32%–90,00%."),
        ("Contrastive Sarcasm Pretraining: ", "Menambahkan deteksi kontras polaritas eksplisit untuk memisahkan pujian tulus vs sindiran sarkastik."),
    ], font_size=10.8, space_after=5, line_spacing=1.18)

    add_rect(s12, 9.42, 5.10, 3.36, 1.82, C_NAVY, rounded=True)
    add_textbox(s12, 9.55, 5.45, 3.10, 0.52, "Terima Kasih",
                font_size=24, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
    add_textbox(s12, 9.55, 6.02, 3.10, 0.60, "Diskusi & Sesi Tanya Jawab\nMIK226419 • FMIPA UGM 2026",
                font_size=10.5, color=RGBColor(153, 246, 228), align=PP_ALIGN.CENTER, line_spacing=1.25)

    add_notes(s12, "Keempat rumusan masalah terjawab tuntas dengan capaian menembus 80,29%–80,39% Macro F1 dan peningkatan +22,97 poin pada kelas minoritas fear. Terima kasih.")

    prs.save(PPTX_OUT)
    print(f"Presentation saved successfully to: {PPTX_OUT}")


if __name__ == "__main__":
    build_presentation()
