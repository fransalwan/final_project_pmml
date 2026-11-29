#!/usr/bin/env python3
"""
Builds a polished 12-slide 16:9 widescreen PowerPoint presentation (.pptx)
for the UGM Final Project (MIK226419 - Pembelajaran Mesin Mendalam Lanjut):
`Presentasi_Final_Project_Deep_Learning_Ensemble.pptx`

Includes:
- Official UGM crest logo on cover slide
- All verified numbers from `team_split_results.json` (Train=3521, Valid=440, Test=440)
  and `ensemble_experimental_results.json` (10-Fold Stratified CV, n=4401)
- Embedded 300 DPI figures (architecture diagram, training curves, model comparison,
  confusion matrix, per-class F1, diversity heatmaps, leave-one-out ablation)
- Verified qualitative Indonesian tweet case studies
- Speaker notes on every slide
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
FIG_TEAM = os.path.join(BASE_DIR, "figures_team_split")
FIG_CV = os.path.join(BASE_DIR, "figures")
UGM_LOGO = r"C:\Users\Admin\.gemini\antigravity\brain\a468c627-e7e6-4d5b-9ae4-d2d58c731e53\scratch\docx_imgs\ugm_logo_transparent.png"

PPTX_OUT = os.path.join(ROOT_DIR, "Presentasi_Final_Project_Deep_Learning_Ensemble.pptx")

# Palette
C_NAVY = RGBColor(15, 41, 74)        # #0F294A
C_NAVY_DARK = RGBColor(10, 26, 48)   # #0A1A30
C_BLUE = RGBColor(29, 78, 216)       # #1D4ED8
C_TEAL = RGBColor(13, 148, 136)      # #0D9488
C_EMERALD = RGBColor(4, 120, 87)     # #047857
C_GOLD = RGBColor(217, 119, 6)       # #D97706
C_RED = RGBColor(185, 28, 28)        # #B91C1C
C_BG = RGBColor(248, 250, 252)       # #F8FAFC
C_WHITE = RGBColor(255, 255, 255)
C_TEXT = RGBColor(15, 23, 42)        # #0F172A
C_MUTED = RGBColor(71, 85, 105)      # #475569
C_BORDER = RGBColor(203, 213, 225)   # #CBD5E1
C_LIGHT_BLUE = RGBColor(239, 246, 255)
C_LIGHT_TEAL = RGBColor(240, 253, 250)
C_LIGHT_GOLD = RGBColor(255, 251, 235)
C_ROW_ALT = RGBColor(241, 245, 249)

FONT_MAIN = "Calibri"


def set_slide_bg(slide, color):
    bg = slide.background
    fill = bg.fill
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
    """
    items: list of tuples (bold_prefix, rest_text) or plain strings
    """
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
    # Top navy accent stripe
    add_rect(slide, 0, 0, 13.333, 0.08, C_NAVY)
    add_rect(slide, 0, 0, 3.2, 0.08, C_TEAL)

    # Kicker
    add_textbox(slide, 0.55, 0.18, 10.5, 0.28, kicker.upper(),
                font_size=10, bold=True, color=C_TEAL)
    # Main slide title
    add_textbox(slide, 0.55, 0.42, 12.2, 0.52, title,
                font_size=23, bold=True, color=C_NAVY)
    # Divider line
    add_rect(slide, 0.55, 0.96, 12.23, 0.02, C_BORDER)

    # Footer bar
    add_rect(slide, 0, 7.12, 13.333, 0.38, C_WHITE, line_color=C_BORDER, line_pt=0.5)
    add_textbox(slide, 0.55, 7.18, 9.5, 0.26,
                "Final Project PMML (MIK226419) • Klasifikasi Emosi Teks Twitter Bahasa Indonesia • Deep Learning Ensemble Method",
                font_size=9, color=C_MUTED)
    add_textbox(slide, 11.4, 7.18, 1.4, 0.26, f"{slide_num} / {total_slides}",
                font_size=9.5, bold=True, color=C_NAVY, align=PP_ALIGN.RIGHT)


def add_notes(slide, notes_text):
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = notes_text


def style_table_cell(cell, text, font_size=10, bold=False, color=C_TEXT, fill_color=None, align=PP_ALIGN.CENTER):
    if fill_color is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill_color
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.06)
    cell.margin_right = Inches(0.06)
    cell.margin_top = Inches(0.03)
    cell.margin_bottom = Inches(0.03)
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
    add_textbox(slide, left + 0.18, top + 0.08, width - 0.25, 0.45, value,
                font_size=24, bold=True, color=accent_color)
    add_textbox(slide, left + 0.18, top + 0.52, width - 0.25, 0.26, label,
                font_size=11, bold=True, color=C_NAVY)
    add_textbox(slide, left + 0.18, top + 0.76, width - 0.25, 0.26, sublabel,
                font_size=9.5, color=C_MUTED)


def build_presentation():
    with open(RES_TEAM_PATH, "r", encoding="utf-8") as f:
        res_team = json.load(f)
    with open(RES_CV_PATH, "r", encoding="utf-8") as f:
        res_cv = json.load(f)

    mt = res_team["models_test"]
    mcv = res_cv["models"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: COVER SLIDE
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s1, C_NAVY)
    # Decorative geometric panels on right
    add_rect(s1, 9.2, 0, 4.133, 7.5, C_NAVY_DARK)
    add_rect(s1, 9.12, 0, 0.08, 7.5, C_TEAL)
    add_rect(s1, 0, 7.36, 13.333, 0.14, C_GOLD)

    # Top badge
    add_rect(s1, 0.75, 0.68, 6.2, 0.40, RGBColor(21, 58, 102), line_color=C_TEAL, line_pt=1.0, rounded=True)
    add_textbox(s1, 0.85, 0.74, 6.0, 0.30,
                "FINAL PROJECT  •  PEMBELAJARAN MESIN MENDALAM LANJUT (MIK226419)",
                font_size=10.5, bold=True, color=RGBColor(94, 234, 212))

    # Main Title
    add_textbox(s1, 0.75, 1.35, 8.0, 1.85,
                "Model Deep Learning untuk\nKlasifikasi Emosi Teks Bahasa\nIndonesia di Twitter",
                font_size=34, bold=True, color=C_WHITE, line_spacing=1.12)

    # Subtitle Focus
    add_rect(s1, 0.75, 3.45, 7.8, 0.72, RGBColor(17, 62, 82), line_color=C_TEAL, line_pt=1.0, rounded=True)
    add_textbox(s1, 0.92, 3.55, 7.5, 0.55,
                "Fokus Eksperimen: Deep Learning Ensemble Method\n(Heterogeneous Neural Pool & Context-Aware Meta-Stacking)",
                font_size=14, bold=True, color=RGBColor(153, 246, 228), line_spacing=1.2)

    # Team members box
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

    # Lecturer & affiliation on right dark panel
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
        "Selamat siang Ibu Yunita dan rekan-rekan. Hari ini saya akan mempresentasikan hasil Final Project mata kuliah "
        "Pembelajaran Mesin Mendalam Lanjut mengenai Klasifikasi Emosi Teks Bahasa Indonesia di Twitter, khususnya pada "
        "bagian eksperimen Deep Learning Ensemble Method dengan pendekatan Context-Aware Meta-Stacking."
    )

    # =========================================================================
    # SLIDE 2: LATAR BELAKANG & RUMUSAN MASALAH
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s2, "01 • Pendahuluan", "Latar Belakang, Tantangan Data & Rumusan Masalah", 2)

    # Left column: 3 Challenge Cards
    add_textbox(s2, 0.55, 1.12, 6.0, 0.35, "Tantangan Utama Klasifikasi Emosi Twitter Indonesia",
                font_size=14, bold=True, color=C_NAVY)

    cards_s2 = [
        (1.55, C_BLUE, "1. Emosi Implisit & Bahasa Informal",
         "Tweet pendek dipenuhi singkatan, slang, dan emosi yang tidak dinyatakan lewat kata kunci eksplisit—melainkan lewat HURUF KAPITAL, tanda seru (!!!), dan konteks sarkasme."),
        (3.25, C_GOLD, "2. Ketimpangan Kelas Minoritas",
         "Pada dataset Saputri et al. (2018), kelas takut (fear) dan cinta (love) jauh lebih sedikit dibanding marah/senang. Pada paper acuan, F1 kelas fear hanya 59% (recall 53%)."),
        (4.95, C_RED, "3. Kegagalan Tree Ensemble di Paper Acuan",
         "Satu-satunya metode ensemble pada Saputri et al. (2018) adalah Random Forest (63,06% F1), yang justru kalah dari Logistic Regression tunggal (69,73%) akibat fitur teks berdimensi tinggi."),
    ]
    for y_c, acc_c, t_c, b_c in cards_s2:
        add_rect(s2, 0.55, y_c, 6.1, 1.50, C_WHITE, line_color=C_BORDER, line_pt=1.0, rounded=True)
        add_rect(s2, 0.55, y_c, 0.10, 1.50, acc_c)
        add_textbox(s2, 0.78, y_c + 0.12, 5.72, 0.32, t_c, font_size=13, bold=True, color=C_NAVY)
        add_textbox(s2, 0.78, y_c + 0.46, 5.72, 0.96, b_c, font_size=11.5, color=C_MUTED, line_spacing=1.22)

    # Right column: Rumusan Masalah (RQ1-RQ4)
    add_rect(s2, 6.95, 1.15, 5.83, 5.30, C_WHITE, line_color=C_BORDER, line_pt=1.0, rounded=True)
    add_rect(s2, 6.95, 1.15, 5.83, 0.48, C_NAVY)
    add_textbox(s2, 7.15, 1.24, 5.4, 0.32, "Rumusan Masalah Penelitian (RQ1 – RQ4)",
                font_size=13.5, bold=True, color=C_WHITE)

    rqs = [
        ("RQ1", "Bagaimana kinerja masing-masing model deep learning dalam klasifikasi emosi teks Twitter berbahasa Indonesia?", False),
        ("RQ2", "Model deep learning manakah yang menghasilkan performa terbaik berdasarkan Accuracy, Precision, Recall, dan F1-Score?", False),
        ("RQ3", "Apakah penerapan Ensemble Learning dapat meningkatkan performa klasifikasi emosi dibandingkan model deep learning individual?", True),
        ("RQ4", "Bagaimana perbandingan performa teknik deep learning & ensemble ini terhadap hasil penelitian terdahulu (Saputri et al., 2018)?", False),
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
                    font_size=11.3, bold=is_focus, color=C_EMERALD if is_focus else C_TEXT, line_spacing=1.18)
        y_rq += 1.14

    add_notes(s2,
        "Ada tiga tantangan utama pada klasifikasi emosi Twitter Indonesia: emosi yang sering implisit lewat kapital dan tanda seru, "
        "ketimpangan kelas minoritas seperti fear (hanya 59% F1 di paper acuan), serta kegagalan Random Forest di paper Saputri et al. (2018) "
        "yang hanya mencapai 63,06%. Bagian kami secara langsung menjawab RQ3 dan RQ4 melalui Heterogeneous Deep Learning Ensemble."
    )

    # =========================================================================
    # SLIDE 3: DATASET & PENYELARASAN FITUR SAPUTRI ET AL. (2018)
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s3, "02 • Dataset & Fitur", "Dataset Indonesian Twitter Emotion & Penyelarasan Fitur Paper", 3)

    # Top KPI row
    add_kpi_card(s3, 0.55, 1.12, 2.88, 1.05, "4.401", "Total Tweet Valid", "Saputri et al. (IALP 2018) • Kappa 0,917", C_NAVY)
    add_kpi_card(s3, 3.63, 1.12, 2.88, 1.05, "5 Kelas", "Emosi Dasar Shaver", "Marah, Senang, Sedih, Takut, Cinta", C_BLUE)
    add_kpi_card(s3, 6.71, 1.12, 2.88, 1.05, "3521 / 440 / 440", "Split Utama Tim", "Train (80%) / Valid (10%) / Test (10%)", C_TEAL)
    add_kpi_card(s3, 9.79, 1.12, 2.98, 1.05, "10-Fold CV", "Validasi Ketahanan", "Setara protokol asli Saputri et al.", C_GOLD)

    # Left: Dataset Breakdown Table
    add_textbox(s3, 0.55, 2.34, 6.0, 0.32, "Distribusi Kelas pada Dataset.xlsx (Split Resmi Tim)",
                font_size=13.5, bold=True, color=C_NAVY)
    tbl_s3_shape = s3.shapes.add_table(7, 5, Inches(0.55), Inches(2.72), Inches(6.05), Inches(3.85))
    tbl_s3 = tbl_s3_shape.table
    col_ws = [1.85, 1.05, 0.95, 0.95, 1.25]
    for j, cw in enumerate(col_ws):
        tbl_s3.columns[j].width = Inches(cw)

    hdrs_s3 = ["Kelas Emosi", "Train", "Valid", "Test", "Total (%)"]
    for j, h in enumerate(hdrs_s3):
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
            style_table_cell(
                tbl_s3.cell(i + 1, j), val, font_size=10.8,
                bold=(is_tot or j == 0),
                color=C_EMERALD if is_tot else C_TEXT,
                fill_color=bg,
                align=PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            )

    add_textbox(s3, 0.55, 6.62, 6.05, 0.30,
                "* Kelas minoritas (fear & love) ditangani dengan class-balanced weighting & label smoothing.",
                font_size=9.5, italic=True, color=C_MUTED)

    # Right: Dual-Track Feature Alignment Box
    add_rect(s3, 6.85, 2.34, 5.93, 4.30, C_WHITE, line_color=C_BORDER, line_pt=1.0, rounded=True)
    add_rect(s3, 6.85, 2.34, 5.93, 0.45, C_TEAL)
    add_textbox(s3, 7.05, 2.41, 5.5, 0.32, "Penyelarasan Fitur Identik Paper (Saputri et al., 2018)",
                font_size=13, bold=True, color=C_WHITE)

    add_bullets(s3, 7.05, 2.88, 5.55, 3.68, [
        ("Dual-Track Preprocessing: ", "Teks asli tanpa tag [USERNAME]/[URL] dipertahankan untuk fitur ortografi, sedangkan teks ternormalisasi memakai kamus_singkatan.csv + stemming."),
        ("Basic Features: ", "Emotion Words List (Shaver — 5 kelas), Bag-of-Words (bigram TF-IDF), proyeksi semantik Word2Vec & FastText Subword (char 3–5 gram)."),
        ("Lexicon Features: ", "InSet Sentiment Lexicon resmi Koto 2017 (3.609 positif & 6.609 negatif), Vania's Lexicon, serta kamus emotikon."),
        ("Additional Features: ", "Fitur Ortografis (huruf kapital, ALL-CAPS, '!', '?', pemanjangan huruf, panjang teks) & POS Tag (kata sifat + negasi)."),
        ("Anti-Data Leakage: ", "Seluruh vectorizer, SVD, scaler, dan bobot kelas di-fit ketat hanya pada data latih; meta-learner dilatih melalui 5-Fold OOF."),
    ], font_size=11.3, space_after=7, line_spacing=1.18)

    add_notes(s3,
        "Dataset terdiri dari 4.401 tweet valid berbahasa Indonesia dengan 5 kelas emosi dasar Shaver. "
        "Seluruh fitur disamakan persis dengan Tabel I Saputri et al. (2018), termasuk InSet Lexicon resmi, kamus_singkatan.csv, "
        "serta fitur ortografis dari teks mentah sebelum lowercasing agar perbandingan antar-model benar-benar apple-to-apple."
    )

    # =========================================================================
    # SLIDE 4: DASAR TEORI — MENGAPA HETEROGENEOUS DEEP LEARNING ENSEMBLE?
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s4, "03 • Dasar Teori", "Mengapa Heterogeneous Deep Learning Ensemble?", 4)

    # Top comparison strip: Homogeneous vs Heterogeneous
    add_rect(s4, 0.55, 1.15, 5.90, 2.15, RGBColor(254, 242, 242), line_color=RGBColor(248, 113, 113), line_pt=1.2, rounded=True)
    add_textbox(s4, 0.78, 1.28, 5.45, 0.34, "Homogeneous Tree Ensemble (Random Forest — Paper Acuan)",
                font_size=13, bold=True, color=C_RED)
    add_bullets(s4, 0.78, 1.68, 5.45, 1.50, [
        ("Satu Paradigma Lemah: ", "Seluruh estimator berupa pohon keputusan (Breiman, 2001) yang lemah pada fitur teks sparse berdimensi tinggi."),
        ("Hasil di Paper & Reproduksi: ", "Macro F1 turun ke 63,06% (paper) dan 62,20% (test set), kalah jauh dari Logistic Regression tunggal (69,73%)."),
    ], font_size=11.5, space_after=6)

    add_rect(s4, 6.88, 1.15, 5.90, 2.15, C_LIGHT_TEAL, line_color=C_TEAL, line_pt=1.4, rounded=True)
    add_textbox(s4, 7.10, 1.28, 5.45, 0.34, "Heterogeneous Deep Learning Ensemble (Pendekatan Kami)",
                font_size=13, bold=True, color=C_EMERALD)
    add_bullets(s4, 7.10, 1.68, 5.45, 1.50, [
        ("4 Paradigma Neural Beragam: ", "Memadukan Simple NN (leksikal langsung), Deep Residual NN (interaksi non-linear), Bi-LSTM (sekuens), dan Transformer Encoder (self-attention)."),
        ("Saling Melengkapi: ", "Menekan varians prediksi pada data kecil (3.521 train) serta meningkatkan recall kelas minoritas fear & love."),
    ], font_size=11.5, space_after=6)

    # Bottom 3 theoretical pillar cards
    pillars = [
        (0.55, C_NAVY, "Pilar 1: Model Diversity", "Dietterich (2000)",
         "Syarat utama ensemble melampaui model tunggal adalah korelasi kesalahan yang rendah antar-model dasar. Arsitektur berbeda membuat kesalahan di sampel berbeda—misal Encoder kuat di sarkasme, Simple NN kuat di batas leksikal eksplisit."),
        (4.76, C_BLUE, "Pilar 2: Temperature Scaling", "Guo et al. (2017)",
         "Jaringan saraf berkapasitas besar cenderung overconfident. Kalibrasi logit softmax(z / T) dengan suhu T yang dioptimalkan pada data validasi (minimasi log-loss) mencegah satu model mendominasi soft voting."),
        (8.97, C_EMERALD, "Pilar 3: Context-Aware Stacking", "Wolpert (1992) + Ekstensi",
         "Meta-learner dilatih di atas probabilitas 5-Fold Out-of-Fold (OOF) tanpa data leakage, diperkaya sinyal ortografi (kapital, '!') dan InSet agar meta-learner tahu kapan lebih memercayai tiap arsitektur."),
    ]
    for x_p, col_p, title_p, cite_p, desc_p in pillars:
        add_rect(s4, x_p, 3.60, 3.81, 3.22, C_WHITE, line_color=C_BORDER, line_pt=1.0, rounded=True)
        add_rect(s4, x_p, 3.60, 3.81, 0.10, col_p)
        add_textbox(s4, x_p + 0.18, 3.82, 3.45, 0.34, title_p, font_size=13.5, bold=True, color=col_p)
        add_textbox(s4, x_p + 0.18, 4.16, 3.45, 0.26, cite_p, font_size=10, italic=True, color=C_MUTED)
        add_textbox(s4, x_p + 0.18, 4.48, 3.45, 2.20, desc_p, font_size=11.3, color=C_TEXT, line_spacing=1.24)

    add_notes(s4,
        "Slide ini menjelaskan alasan ilmiah di balik desain kita. Random Forest di paper acuan gagal karena seluruh pohonnya berasal dari paradigma "
        "yang sama. Kita menerapkan tiga pilar teori: keragaman model lintas arsitektur (Dietterich, 2000), kalibrasi suhu (Guo et al., 2017), "
        "dan Context-Aware Meta-Stacking berbasis OOF (Wolpert, 1992)."
    )

    # =========================================================================
    # SLIDE 5: ARSITEKTUR USULAN DEEP LEARNING ENSEMBLE METHOD
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s5, "04 • Arsitektur Usulan", "Arsitektur Deep Learning Ensemble Method (Context-Aware Meta-Stacking)", 5)

    # Center white frame for architecture diagram
    add_rect(s5, 0.55, 1.12, 12.23, 4.65, C_WHITE, line_color=C_BORDER, line_pt=1.0, rounded=True)
    arch_p = os.path.join(FIG_TEAM, "fig_team_ensemble_architecture.png")
    if os.path.exists(arch_p):
        s5.shapes.add_picture(arch_p, Inches(1.62), Inches(1.22), width=Inches(10.05))

    # 4 Bottom stage summary pills
    stages = [
        (0.55, C_NAVY, "Tahap 1: Fitur Setara Paper", "Basic (EW+BoW+WV+FT), Lexicon (InSet+Vania+Emot), Ort + POS + Token Seq."),
        (3.67, C_BLUE, "Tahap 2: 4 Base DL Models", "Dilatih paralel dengan AdamW, Early Stopping & 3-seed averaging (42, 143, 244)."),
        (6.79, C_GOLD, "Tahap 3: OOF & Kalibrasi", "5-Fold OOF di Train (3.521) + Valid (440) tanpa menyentuh Test (440)."),
        (9.91, C_EMERALD, "Tahap 4: Meta-Stacking", "Gabungan Weighted Log-Odds + Logistic Meta-Classifier (L2 C=0,02) + Sinyal Konteks."),
    ]
    for x_s, col_s, t_s, b_s in stages:
        add_rect(s5, x_s, 5.90, 2.87, 1.05, C_WHITE, line_color=col_s, line_pt=1.1, rounded=True)
        add_textbox(s5, x_s + 0.12, 5.96, 2.65, 0.28, t_s, font_size=10.8, bold=True, color=col_s)
        add_textbox(s5, x_s + 0.12, 6.24, 2.65, 0.65, b_s, font_size=9.5, color=C_MUTED, line_spacing=1.15)

    add_notes(s5,
        "Ini adalah alur arsitektur lengkap sistem kita. Dimulai dari input teks dan fitur setara Saputri et al. (2018), diproses oleh empat model "
        "deep learning berbeda secara paralel. Probabilitas Out-of-Fold dari 5-Fold Train dan Validasi dikalibrasi lalu digabung di tahap Meta-Learner "
        "Context-Aware Stacking bersama sinyal ortografi dan InSet untuk menghasilkan prediksi akhir 5 kelas emosi."
    )

    # =========================================================================
    # SLIDE 6: KONFIGURASI BASE MODELS & 5 STRATEGI ENSEMBLE
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s6, "05 • Metodologi & Konfigurasi", "Konfigurasi 4 Base Deep Learning Models & 5 Strategi Ensemble", 6)

    # Left panel: Base DL Models Table
    add_textbox(s6, 0.55, 1.12, 6.3, 0.32, "A. Arsitektur 4 Base Deep Learning Models",
                font_size=13.5, bold=True, color=C_NAVY)
    t_b_shape = s6.shapes.add_table(5, 3, Inches(0.55), Inches(1.50), Inches(6.35), Inches(4.20))
    t_b = t_b_shape.table
    for j, w in enumerate([1.65, 2.55, 2.15]):
        t_b.columns[j].width = Inches(w)

    for j, h in enumerate(["Base Model", "Arsitektur Inti", "Kekuatan Spesifik"]):
        style_table_cell(t_b.cell(0, j), h, font_size=10.5, bold=True, color=C_WHITE, fill_color=C_NAVY)

    b_rows = [
        ["1. Simple NN", "Shallow 1-Layer MLP (96, GELU) + Dropout 0,35", "Batas leksikal tajam & tahan overfitting pada data kecil"],
        ["2. Deep Residual NN", "2 Residual Blocks (192, LayerNorm) + Highway Fitur", "Interaksi fitur non-linear & fokus kelas minoritas (weighted)"],
        ["3. Bi-LSTM Seq", "Bidirectional LSTM (48×2) + Avg/Max Pooling", "Ketergantungan urutan kata dua arah & frasa negasi"],
        ["4. Encoder Model", "4-Head Self-Attention + Conv1D + Contextual Gate", "Konteks global, sarkasme & fusi adaptif fitur paper"],
    ]
    for i, rv in enumerate(b_rows):
        bg = C_WHITE if i % 2 == 0 else C_ROW_ALT
        for j, val in enumerate(rv):
            style_table_cell(t_b.cell(i + 1, j), val, font_size=10.2, bold=(j == 0), color=C_NAVY if j == 0 else C_TEXT,
                             fill_color=bg, align=PP_ALIGN.LEFT)

    # Training config mini strip under left table
    add_rect(s6, 0.55, 5.86, 6.35, 1.05, C_LIGHT_BLUE, line_color=C_BLUE, line_pt=0.9, rounded=True)
    add_textbox(s6, 0.72, 5.94, 6.0, 0.26, "Protokol Training & Stabilisasi:", font_size=11, bold=True, color=C_BLUE)
    add_textbox(s6, 0.72, 6.22, 6.0, 0.62,
                "AdamW (lr 1,6e-3 s.d. 2,0e-3, wd 2e-4) • ReduceLROnPlateau • Early Stopping (patience 6) • "
                "Class-Balanced Sample Weighting (exp 0,40) • Label Smoothing (0,04–0,05) • 3-Seed Averaging.",
                font_size=10.2, color=C_TEXT, line_spacing=1.2)

    # Right panel: 5 Progressive Ensemble Strategies
    add_textbox(s6, 7.15, 1.12, 5.6, 0.32, "B. Lima Strategi Ensemble yang Dievaluasi",
                font_size=13.5, bold=True, color=C_NAVY)

    ens_strats = [
        ("1. Hard Voting", "Suara mayoritas kelas diskrit (tie-break probabilitas rata-rata).", False),
        ("2. Soft Voting (Equal)", "Rata-rata probabilitas setara antar seluruh model penyusun.", False),
        ("3. Temperature-Scaled Soft", "Kalibrasi suhu T ∈ [0,5; 2,5] meminimalkan valid log-loss.", False),
        ("4. Weighted Soft Voting", "Optimasi bobot simplex Dirichlet pada OOF + Valid log-odds.", False),
        ("5. Context-Aware Meta-Stacking (Proposed)", "Blend Weighted Log-Odds (0,72) + Logistic Meta-Learner (C=0,02) berbasis OOF Probs/Log-Odds + Sinyal Ortografi & InSet.", True),
    ]
    y_e = 1.50
    for e_t, e_d, is_hi in ens_strats:
        h_box = 1.25 if is_hi else 0.94
        add_rect(s6, 7.15, y_e, 5.63, h_box, C_LIGHT_TEAL if is_hi else C_WHITE,
                 line_color=C_EMERALD if is_hi else C_BORDER, line_pt=1.5 if is_hi else 0.9, rounded=True)
        add_textbox(s6, 7.32, y_e + 0.08, 5.30, 0.30, e_t,
                    font_size=11.8, bold=True, color=C_EMERALD if is_hi else C_NAVY)
        add_textbox(s6, 7.32, y_e + 0.38, 5.30, h_box - 0.44, e_d,
                    font_size=10.5, color=C_TEXT, line_spacing=1.18)
        y_e += h_box + 0.11

    add_notes(s6,
        "Pada bagian kiri adalah ringkasan empat arsitektur deep learning dasar kita beserta protokol pelatihan 3-seed averaging. "
        "Pada bagian kanan adalah lima strategi penggabungan ensemble dari yang paling sederhana (Hard Voting) hingga metode usulan "
        "Context-Aware Meta-Stacking yang memanfaatkan konteks ortografi dan leksikon InSet."
    )

    # =========================================================================
    # SLIDE 7: KURVA PELATIHAN & AUDIT KERAGAMAN MODEL (DIVERSITY)
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s7, "06 • Diagnostik & Keragaman Model", "Dinamika Konvergensi & Audit Model Diversity (Test Set n=440)", 7)

    # Left: Training & Validation curves
    add_rect(s7, 0.55, 1.12, 7.55, 5.75, C_WHITE, line_color=C_BORDER, line_pt=1.0, rounded=True)
    tc_path = os.path.join(FIG_TEAM, "fig_team_training_curves.png")
    if os.path.exists(tc_path):
        s7.shapes.add_picture(tc_path, Inches(0.68), Inches(1.22), width=Inches(7.30))
    add_textbox(s7, 0.70, 6.42, 7.25, 0.36,
                "Simple NN stabil hingga epoch ke-9; Multi-Head Attention Encoder mencapai val_loss terbaik lebih cepat pada epoch ke-4.",
                font_size=9.8, italic=True, color=C_MUTED, align=PP_ALIGN.CENTER)

    # Right: Diversity & Oracle Callouts
    add_kpi_card(s7, 8.32, 1.12, 4.46, 1.12, "9,3% – 21,6%", "Pairwise Disagreement Rate",
                 "Tertinggi antara Bi-LSTM vs Encoder Model (21,59%)", C_BLUE)
    add_kpi_card(s7, 8.32, 2.38, 4.46, 1.12, "77,73% / 80,00%", "Oracle Upper Bound (Test n=440)",
                 "4 Model DL (77,73%) • Pool Hibrida (80,00%) • 10-Fold CV (81,19%)", C_EMERALD)

    add_rect(s7, 8.32, 3.66, 4.46, 3.21, C_WHITE, line_color=C_BORDER, line_pt=1.0, rounded=True)
    add_rect(s7, 8.32, 3.66, 4.46, 0.42, C_NAVY)
    add_textbox(s7, 8.48, 3.72, 4.15, 0.30, "Insight Diagnostik Keragaman", font_size=12, bold=True, color=C_WHITE)
    add_bullets(s7, 8.48, 4.18, 4.15, 2.60, [
        ("Kapasitas vs Ukuran Data: ", "Pada 3.521 data latih, model besar (Encoder/Deep NN) cepat overfit jika berdiri sendiri."),
        ("Komplementer: ", "Ketidaksepakatan hingga 21,6% membuktikan tiap model membuat kesalahan di tweet yang berbeda."),
        ("Potensi Ensemble: ", "Gap antara model tunggal (~70%) dan Oracle (80%) menegaskan ruang besar bagi Meta-Stacking."),
    ], font_size=11.0, space_after=8, line_spacing=1.18)

    add_notes(s7,
        "Sebelum membandingkan skor akhir, kita memeriksa dinamika konvergensi dan keragaman model. Terlihat pada grafik kiri bahwa Simple NN "
        "stabil sampai epoch 9 sementara Encoder lebih cepat mencapai optimum di epoch 4. Audit keragaman menunjukkan ketidaksepakatan prediksi hingga 21,59% "
        "dan Oracle Upper Bound mencapai 77,73% pada 4 model DL dan 80% pada pool hibrida."
    )

    # =========================================================================
    # SLIDE 8: HASIL UTAMA — TEST SET (n=440) & 10-FOLD CV (n=4.401)
    # =========================================================================
    s8 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s8, "07 • Hasil Eksperimen Utama", "Performa Base Models vs. Ensemble Strategies (Test n=440 & 10-Fold CV)", 8)

    # Top KPI bar
    add_kpi_card(s8, 0.55, 1.08, 3.92, 0.98, "70,45% Acc | 71,00% F1", "Proposed Meta-Stacking (Test n=440)",
                 "Log-Loss terendah 0,821 • ROC-AUC 0,910 (+3,18% vs Bi-LSTM)", C_EMERALD)
    add_kpi_card(s8, 4.70, 1.08, 3.92, 0.98, "72,80% Macro F1", "Evaluasi 10-Fold Stratified CV (n=4.401)",
                 "+3,07% di atas baseline terbaik Saputri et al. (69,73%)", C_BLUE)
    add_kpi_card(s8, 8.85, 1.08, 3.92, 0.98, "+8,80% vs Random Forest", "Unggul atas Homogeneous Tree Ensemble",
                 "Random Forest: 62,20% (Test) & 64,16% (10-Fold CV)", C_GOLD)

    # Left: Chart
    add_rect(s8, 0.55, 2.20, 6.25, 4.72, C_WHITE, line_color=C_BORDER, line_pt=1.0, rounded=True)
    comp_p = os.path.join(FIG_TEAM, "fig_team_ensemble_comparison.png")
    if os.path.exists(comp_p):
        s8.shapes.add_picture(comp_p, Inches(0.65), Inches(2.55), width=Inches(6.05))
    add_textbox(s8, 0.70, 6.38, 5.95, 0.42,
                "Garis merah putus-putus menandai baseline terbaik Saputri et al. (2018) sebesar 69,73% F1.",
                font_size=9.5, italic=True, color=C_MUTED, align=PP_ALIGN.CENTER)

    # Right: Compact Results Table
    t8_shape = s8.shapes.add_table(11, 5, Inches(6.98), Inches(2.20), Inches(5.80), Inches(4.72))
    t8 = t8_shape.table
    for j, w in enumerate([2.25, 0.85, 0.85, 0.95, 0.90]):
        t8.columns[j].width = Inches(w)

    for j, h in enumerate(["Model / Ensemble", "Test Acc", "Test F1", "LogLoss", "10F CV F1"]):
        style_table_cell(t8.cell(0, j), h, font_size=9.5, bold=True, color=C_WHITE, fill_color=C_NAVY)

    def fmt_pct(v):
        return f"{v*100:.2f}%".replace(".", ",")

    def fmt_num(v):
        return f"{v:.3f}".replace(".", ",")

    rows_s8 = [
        ["Random Forest (Paper)", fmt_pct(mt['RF_Paper']['accuracy']), fmt_pct(mt['RF_Paper']['macro_f1']), fmt_num(mt['RF_Paper']['log_loss']), fmt_pct(mcv['0a_Random_Forest_Paper']['macro_f1'])],
        ["Bi-LSTM (Bab IV.A / Seq)", "67,27%", "67,20%", "—", "—"],
        ["Deep Residual NN", fmt_pct(mt['Deep_Residual_NN']['accuracy']), fmt_pct(mt['Deep_Residual_NN']['macro_f1']), fmt_num(mt['Deep_Residual_NN']['log_loss']), fmt_pct(mcv['2_Deep_NN']['macro_f1'])],
        ["Encoder Model (MH-Attn)", fmt_pct(mt['Encoder_Model']['accuracy']), fmt_pct(mt['Encoder_Model']['macro_f1']), fmt_num(mt['Encoder_Model']['log_loss']), fmt_pct(mcv['3_Encoder_Model']['macro_f1'])],
        ["Simple NN (Shallow MLP)", fmt_pct(mt['Simple_NN']['accuracy']), fmt_pct(mt['Simple_NN']['macro_f1']), fmt_num(mt['Simple_NN']['log_loss']), fmt_pct(mcv['1_Simple_NN']['macro_f1'])],
        ["Ensemble DL: Hard Vote", fmt_pct(mt['Ensemble_Hard_Voting_DL']['accuracy']), fmt_pct(mt['Ensemble_Hard_Voting_DL']['macro_f1']), fmt_num(mt['Ensemble_Hard_Voting_DL']['log_loss']), fmt_pct(mcv['4a_Ensemble_Hard_Voting']['macro_f1'])],
        ["Ensemble DL: Soft Vote", fmt_pct(mt['Ensemble_Soft_Voting_DL']['accuracy']), fmt_pct(mt['Ensemble_Soft_Voting_DL']['macro_f1']), fmt_num(mt['Ensemble_Soft_Voting_DL']['log_loss']), fmt_pct(mcv['4b_Ensemble_Soft_Voting_3DL']['macro_f1'])],
        ["Ensemble DL: Weighted", fmt_pct(mt['Ensemble_Weighted_Soft_DL']['accuracy']), fmt_pct(mt['Ensemble_Weighted_Soft_DL']['macro_f1']), fmt_num(mt['Ensemble_Weighted_Soft_DL']['log_loss']), fmt_pct(mcv['4f_Ensemble_Weighted_Soft_Voting']['macro_f1'])],
        ["Ensemble Hybrid Soft", fmt_pct(mt['Ensemble_Soft_Voting_Hybrid']['accuracy']), fmt_pct(mt['Ensemble_Soft_Voting_Hybrid']['macro_f1']), fmt_num(mt['Ensemble_Soft_Voting_Hybrid']['log_loss']), fmt_pct(mcv['4c_Ensemble_Soft_Voting_All']['macro_f1'])],
        ["Context Meta-Stacking", fmt_pct(mt['Ensemble_Context_Stacking_DL']['accuracy']), fmt_pct(mt['Ensemble_Context_Stacking_DL']['macro_f1']), fmt_num(mt['Ensemble_Context_Stacking_DL']['log_loss']), fmt_pct(mcv['4g_Ensemble_Context_Stacking_Proposed']['macro_f1'])],
    ]
    for i, rv in enumerate(rows_s8):
        is_best = (i == 9)
        is_hyb = (i == 8)
        bg = C_LIGHT_TEAL if is_best else (C_LIGHT_BLUE if is_hyb else (C_WHITE if i % 2 == 0 else C_ROW_ALT))
        for j, val in enumerate(rv):
            style_table_cell(
                t8.cell(i + 1, j), val, font_size=9.2,
                bold=(is_best or j == 0),
                color=C_EMERALD if is_best else C_TEXT,
                fill_color=bg,
                align=PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            )

    add_notes(s8,
        "Hasil utama menunjukkan peningkatan konsisten: pada test set 440 sampel, Context-Aware Meta-Stacking mencapai akurasi tertinggi 70,45%, "
        "Macro F1 71,00%, ROC-AUC 0,910, dan Log-Loss terendah 0,821. Pada 10-Fold Stratified CV seluruh dataset, Ensemble mencapai 72,80% Macro F1 "
        "(+3,07% di atas baseline Saputri et al. 2018 sebesar 69,73%)."
    )

    # =========================================================================
    # SLIDE 9: EVALUASI PER KELAS EMOSI & CONFUSION MATRIX (n=440)
    # =========================================================================
    s9 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s9, "08 • Analisis Per Kelas", "Confusion Matrix & Peningkatan Kelas Minoritas (Test Set n=440)", 9)

    # Left: Confusion Matrix
    add_rect(s9, 0.55, 1.12, 5.25, 5.80, C_WHITE, line_color=C_BORDER, line_pt=1.0, rounded=True)
    cm_p = os.path.join(FIG_TEAM, "fig_team_ensemble_confusion_matrix.png")
    if os.path.exists(cm_p):
        s9.shapes.add_picture(cm_p, Inches(0.75), Inches(1.25), width=Inches(4.85))
    add_textbox(s9, 0.70, 6.28, 4.95, 0.52,
                "310 dari 440 sampel uji diklasifikasikan tepat (Acc 70,45%).\nKelas marah: 88/110 tepat; takut: 47/65 tepat (Precision 82,5%).",
                font_size=10, italic=True, color=C_MUTED, align=PP_ALIGN.CENTER)

    # Right top: Per-class F1 Bar chart
    add_rect(s9, 6.02, 1.12, 6.76, 3.45, C_WHITE, line_color=C_BORDER, line_pt=1.0, rounded=True)
    pc_p = os.path.join(FIG_TEAM, "fig_team_per_class_f1.png")
    if os.path.exists(pc_p):
        s9.shapes.add_picture(pc_p, Inches(6.14), Inches(1.22), width=Inches(6.52))

    # Right bottom: 3 Class Gain Callouts
    gains = [
        (6.02, C_EMERALD, "Takut (Fear, n=65)", "77,05% F1", "+16,05% vs Bi-LSTM (61%)\n+18,05% vs Saputri (59%)"),
        (8.34, C_BLUE, "Marah (Anger, n=110)", "75,86% F1", "Recall 80,0% (88/110)\n+5,86% vs Saputri (70%)"),
        (10.66, C_GOLD, "Sedih (Sadness, n=100)", "59,90% F1", "+5,90% vs Bi-LSTM (54%)\nMasih tertukar ke marah (18)"),
    ]
    for x_g, col_g, t_g, v_g, s_g in gains:
        add_rect(s9, x_g, 4.74, 2.12, 2.18, C_WHITE, line_color=col_g, line_pt=1.2, rounded=True)
        add_rect(s9, x_g, 4.74, 2.12, 0.36, col_g)
        add_textbox(s9, x_g + 0.06, 4.78, 2.00, 0.28, t_g, font_size=9.8, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
        add_textbox(s9, x_g + 0.06, 5.22, 2.00, 0.45, v_g, font_size=19, bold=True, color=col_g, align=PP_ALIGN.CENTER)
        add_textbox(s9, x_g + 0.08, 5.75, 1.96, 1.05, s_g, font_size=9.5, color=C_MUTED, align=PP_ALIGN.CENTER, line_spacing=1.22)

    add_notes(s9,
        "Dampak paling menonjol dari metode ensemble terlihat pada evaluasi per kelas. Kelas minoritas takut (fear) yang di paper Saputri hanya 59% F1 "
        "dan di Bi-LSTM hanya 61% F1 melonjak tajam menjadi 77,05% F1 dengan precision 82,5%. Kelas marah mencapai 75,86% F1 dan sedih naik ke 59,90% F1."
    )

    # =========================================================================
    # SLIDE 10: VALIDASI 10-FOLD CV & STUDI ABLASI LEAVE-ONE-OUT
    # =========================================================================
    s10 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s10, "09 • Studi Ablasi & Ketahanan", "Validasi 10-Fold Stratified CV: Studi Ablasi Subset & Keragaman Error", 10)

    # Top row: 2 side-by-side figures from 10-Fold CV
    add_rect(s10, 0.55, 1.12, 6.02, 3.82, C_WHITE, line_color=C_BORDER, line_pt=1.0, rounded=True)
    ab_p = os.path.join(FIG_CV, "fig5_ensemble_subset_ablation_and_weights.png")
    if os.path.exists(ab_p):
        s10.shapes.add_picture(ab_p, Inches(0.65), Inches(1.48), width=Inches(5.82))
    add_textbox(s10, 0.70, 1.18, 5.72, 0.28, "A. Ablasi Leave-One-Out & Bobot Optimal Ensemble (10-Fold CV)",
                font_size=10.5, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER)

    add_rect(s10, 6.76, 1.12, 6.02, 3.82, C_WHITE, line_color=C_BORDER, line_pt=1.0, rounded=True)
    div_p = os.path.join(FIG_CV, "fig2_model_diversity_and_correlation.png")
    if os.path.exists(div_p):
        s10.shapes.add_picture(div_p, Inches(6.86), Inches(1.48), width=Inches(5.82))
    add_textbox(s10, 6.91, 1.18, 5.72, 0.28, "B. Heatmap Disagreement & Korelasi Error (n=4.401)",
                font_size=10.5, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER)

    # Bottom takeaway strip
    add_rect(s10, 0.55, 5.12, 12.23, 1.80, C_WHITE, line_color=C_TEAL, line_pt=1.1, rounded=True)
    add_rect(s10, 0.55, 5.12, 0.10, 1.80, C_TEAL)
    add_textbox(s10, 0.80, 5.22, 11.8, 0.30, "Temuan Kunci dari Studi Ablasi 10-Fold Cross-Validation:",
                font_size=12.5, bold=True, color=C_NAVY)
    add_bullets(s10, 0.80, 5.56, 11.8, 1.30, [
        ("Kontribusi Marginal Positif: ", "Menghapus salah satu komponen (Simple NN, Deep NN, maupun Encoder Model) dari pool ensemble selalu menurunkan Macro F1—membuktikan ketiga keluarga arsitektur saling melengkapi."),
        ("Korelasi Error Rendah (< 0,72 antar paradigma): ", "Meski Deep NN dan Encoder memiliki F1 tunggal lebih rendah dari Simple NN di data kecil, keduanya memperbaiki recall kasus implisit sehingga bobot optimal mengalokasikan kontribusi ke seluruh paradigma."),
    ], font_size=11.3, space_after=5, line_spacing=1.18)

    add_notes(s10,
        "Untuk memastikan hasil tidak kebetulan karena split 440 data uji, kita melakukan studi ablasi Leave-One-Out di 10-Fold Cross-Validation. "
        "Menghapus model mana pun menurunkan performa ensemble, dan heatmap sebelah kanan menunjukkan rendahnya korelasi kesalahan lintas paradigma."
    )

    # =========================================================================
    # SLIDE 11: ANALISIS KESALAHAN & STUDI KASUS KUALITATIF
    # =========================================================================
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
            "anger", "fear / fear", "anger", "anger", "anger (69,5%)"
        ],
        [
            "\"Gue emang cuek sih, bgt bgt malah tp kl ada yg buat risih atau gak nyaman ya hati2 aja lah pokoknya..\"",
            "anger", "fear / fear", "fear", "fear", "anger (42,7%)"
        ],
        [
            "\"Rencana gak pulang mau garap project, ternyata gak tersentuh sama sekali.. Tau gini mah pulang weh.. hm, hikmah ramadhan...\"",
            "sadness", "joy / joy", "sadness", "sadness", "sadness (44,2%)"
        ],
        [
            "\"PLN emg php surat edaran maintain sampe jam 1 tapi skg udh jam 2.40 listrik belum hidup jg. Kalau telat dikit langsung denda...\"",
            "anger", "anger / fear", "anger", "fear", "anger (42,2%)"
        ],
    ]
    for i, rv in enumerate(case_rows):
        bg = C_WHITE if i % 2 == 0 else C_ROW_ALT
        for j, val in enumerate(rv):
            is_ens = (j == 5)
            is_true = (j == 1)
            style_table_cell(
                t11.cell(i + 1, j), val, font_size=10.0,
                bold=(is_ens or is_true),
                color=C_EMERALD if is_ens else (C_NAVY if is_true else C_TEXT),
                fill_color=C_LIGHT_TEAL if is_ens else bg,
                align=PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            )

    # Bottom dual insight boxes
    add_rect(s11, 0.55, 5.45, 5.95, 1.48, C_LIGHT_TEAL, line_color=C_TEAL, line_pt=1.0, rounded=True)
    add_textbox(s11, 0.72, 5.54, 5.6, 0.28, "Mengapa Ensemble Berhasil Menyelamatkan Kasus Ini?",
                font_size=11.5, bold=True, color=C_EMERALD)
    add_textbox(s11, 0.72, 5.84, 5.6, 1.00,
                "Pada tweet #1 (\"Siapa takut...\"), kata eksplisit 'takut' menipu LR & Deep NN menjadi fear, namun Ensemble menggabungkan konteks retoris Encoder + Simple NN untuk memprediksi anger (69,5%). Pada tweet #2, meski semua model tunggal top-1 memilih fear, kombinasi log-odds kelas kedua + sinyal ortografi menyelamatkan prediksi anger.",
                font_size=10.0, color=C_TEXT, line_spacing=1.18)

    add_rect(s11, 6.83, 5.45, 5.95, 1.48, C_LIGHT_GOLD, line_color=C_GOLD, line_pt=1.0, rounded=True)
    add_textbox(s11, 7.00, 5.54, 5.6, 0.28, "Error Tersisa & Ruang Perbaikan ke Depan",
                font_size=11.5, bold=True, color=C_GOLD)
    add_textbox(s11, 7.00, 5.84, 5.6, 1.00,
                "Tantangan utama tersisa pada kelas sedih (18 sampel tertukar ke marah karena ungkapan kekecewaan bernada keras; 13 ke senang akibat sarkasme). Memasukkan probabilitas OOF dari fine-tuned IndoBERTweet berpotensi mendekati batas atas Oracle (80,0%).",
                font_size=10.0, color=C_TEXT, line_spacing=1.18)

    add_notes(s11,
        "Slide ini menampilkan empat tweet asli dari dataset kita. Perhatikan contoh pertama: 'Ganti presiden? Siapa takut...'. "
        "Model berbasis kata kunci langsung terkecoh kata 'takut' dan memprediksi fear, tetapi Ensemble berhasil menangkap nada retorisnya sebagai anger. "
        "Pada contoh kedua, bahkan keempat model tunggal sama-sama salah, namun penggabungan probabilitas log-odds di Meta-Stacking berhasil menyelamatkannya."
    )

    # =========================================================================
    # SLIDE 12: KESIMPULAN (JAWABAN RQ1-RQ4) & SARAN
    # =========================================================================
    s12 = prs.slides.add_slide(blank_layout)
    add_header_and_footer(s12, "11 • Kesimpulan & Saran", "Kesimpulan Utama (Jawaban RQ1–RQ4) & Arah Pengembangan", 12)

    # 2x2 Grid answering RQ1-RQ4
    rq_cards = [
        (0.55, 1.15, C_NAVY, "Jawaban RQ1 — Kinerja Model Individual",
         "Pada Test Set (n=440), model tunggal meraih Macro F1: Bi-LSTM Bab IV.A (67,20%, Acc 67,27%), Deep Residual NN (67,87%), Multi-Head Attention Encoder (69,31%), dan Simple NN (70,99%, Acc 70,23%)."),
        (6.82, 1.15, C_EMERALD, "Jawaban RQ2 — Model Terbaik",
         "Context-Aware Meta-Stacking Ensemble (DL Pool) meraih performa terbaik di seluruh metrik utama Test Set: Accuracy 70,45%, Macro Precision 71,51%, Macro F1 71,00%, ROC-AUC 0,910, & Log-Loss terendah 0,821."),
        (0.55, 3.12, C_BLUE, "Jawaban RQ3 — Dampak Ensemble Learning",
         "YA. Penggabungan 4 arsitektur heterogen dengan OOF & konteks ortografis-leksikon meningkatkan kalibrasi, mengangkat kelas minoritas takut (fear) ke 77,05% F1 (+16,05% vs Bi-LSTM), dan mencapai 72,80% F1 di 10-Fold CV."),
        (6.82, 3.12, C_GOLD, "Jawaban RQ4 — Perbandingan vs Saputri et al. (2018)",
         "Melampaui baseline terbaik Logistic Regression Saputri et al. (69,73% CV) sebesar +3,07% (menjadi 72,80% CV), serta mengungguli Random Forest paper (63,06%) sebesar +9,74% Macro F1 dan mengangkat fear dari 59% ke 77,05%."),
    ]
    for x_r, y_r, col_r, t_r, b_r in rq_cards:
        add_rect(s12, x_r, y_r, 5.96, 1.78, C_WHITE, line_color=col_r, line_pt=1.2, rounded=True)
        add_rect(s12, x_r, y_r, 5.96, 0.38, col_r)
        add_textbox(s12, x_r + 0.16, y_r + 0.05, 5.64, 0.30, t_r, font_size=12, bold=True, color=C_WHITE)
        add_textbox(s12, x_r + 0.16, y_r + 0.48, 5.64, 1.22, b_r, font_size=11.3, color=C_TEXT, line_spacing=1.22)

    # Bottom Recommendations & Closing Banner
    add_rect(s12, 0.55, 5.10, 8.65, 1.82, C_LIGHT_BLUE, line_color=C_BLUE, line_pt=1.0, rounded=True)
    add_textbox(s12, 0.75, 5.20, 8.25, 0.30, "Saran Pengembangan Lanjutan", font_size=12.5, bold=True, color=C_NAVY)
    add_bullets(s12, 0.75, 5.52, 8.25, 1.32, [
        ("Integrasi Pretrained Transformer Twitter: ", "Memasukkan OOF dari fine-tuned IndoBERTweet ke dalam Context-Aware Meta-Stacking untuk mendekati Oracle 80%."),
        ("Penanganan Sarkasme & Multi-Label: ", "Pemodelan emosi multi-label (4% tweet di paper) dan fitur kontras sentimen untuk memisahkan sedih vs marah."),
    ], font_size=10.8, space_after=5, line_spacing=1.18)

    add_rect(s12, 9.42, 5.10, 3.36, 1.82, C_NAVY, rounded=True)
    add_textbox(s12, 9.55, 5.45, 3.10, 0.52, "Terima Kasih",
                font_size=24, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
    add_textbox(s12, 9.55, 6.02, 3.10, 0.60, "Diskusi & Sesi Tanya Jawab\nMIK226419 • FMIPA UGM 2026",
                font_size=10.5, color=RGBColor(153, 246, 228), align=PP_ALIGN.CENTER, line_spacing=1.25)

    add_notes(s12,
        "Sebagai penutup, keempat rumusan masalah berhasil terjawab secara kuantitatif: Context-Aware Meta-Stacking Ensemble "
        "mencapai performa terbaik baik pada split uji 440 sampel (70,45% Acc, 71,00% Macro F1, LogLoss 0,821) maupun 10-Fold CV (72,80% Macro F1), "
        "serta melampaui paper Saputri et al. (2018) secara signifikan terutama pada kelas minoritas fear. Terima kasih, saya buka sesi tanya jawab."
    )

    prs.save(PPTX_OUT)
    print(f"Presentation saved successfully to: {PPTX_OUT}")


if __name__ == "__main__":
    build_presentation()
