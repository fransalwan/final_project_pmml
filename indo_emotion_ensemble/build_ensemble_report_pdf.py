#!/usr/bin/env python3
"""
Generates the comprehensive PDF Report for the User's Ensemble Model Experiment:
`Laporan_Eksperimen_Ensemble_Indonesian_Twitter_Emotion.pdf`
"""
import os
import json
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER, TA_LEFT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image as RLImage,
    Table, TableStyle, PageBreak, KeepTogether, HRFlowable
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RES_PATH = os.path.join(BASE_DIR, "outputs", "ensemble_experimental_results.json")
FIG_DIR = os.path.join(BASE_DIR, "figures")
PDF_OUT = os.path.join(os.path.dirname(BASE_DIR), "Laporan_Eksperimen_Ensemble_Indonesian_Twitter_Emotion.pdf")


def add_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawString(1.7 * cm, 1.0 * cm, "Final Project PMML — Bagian Eksperimen Ensemble Model (Indonesian Twitter Emotion Dataset)")
    canvas.drawRightString(A4[0] - 1.7 * cm, 1.0 * cm, f"Halaman {doc.page}")
    canvas.restoreState()


def build_report():
    with open(RES_PATH, "r", encoding="utf-8") as f:
        res = json.load(f)

    doc = SimpleDocTemplate(
        PDF_OUT,
        pagesize=A4,
        leftMargin=1.7 * cm,
        rightMargin=1.7 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.7 * cm,
    )
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "TitleDoc", parent=styles["Heading1"],
        fontName="Helvetica-Bold", fontSize=15, leading=19,
        textColor=colors.HexColor("#0f172a"), spaceAfter=4
    )
    sub_style = ParagraphStyle(
        "SubDoc", parent=styles["Normal"],
        fontName="Helvetica", fontSize=9.8, leading=13.5,
        textColor=colors.HexColor("#475569"), spaceAfter=8
    )
    h2_style = ParagraphStyle(
        "H2Doc", parent=styles["Heading2"],
        fontName="Helvetica-Bold", fontSize=11.8, leading=15.5,
        textColor=colors.HexColor("#1e3a8a"), spaceBefore=10, spaceAfter=5
    )
    h3_style = ParagraphStyle(
        "H3Doc", parent=styles["Heading3"],
        fontName="Helvetica-Bold", fontSize=10, leading=13.5,
        textColor=colors.HexColor("#0f766e"), spaceBefore=7, spaceAfter=3
    )
    body_style = ParagraphStyle(
        "BodyDoc", parent=styles["Normal"],
        fontName="Helvetica", fontSize=9.2, leading=13.5,
        alignment=TA_JUSTIFY, textColor=colors.HexColor("#1e293b"), spaceAfter=5
    )
    th_style = ParagraphStyle(
        "TH", parent=styles["Normal"],
        fontName="Helvetica-Bold", fontSize=8.0, leading=10.5,
        textColor=colors.white, alignment=TA_CENTER
    )
    td_style = ParagraphStyle(
        "TD", parent=styles["Normal"],
        fontName="Helvetica", fontSize=8.0, leading=10.5,
        textColor=colors.HexColor("#1e293b"), alignment=TA_CENTER
    )
    td_left = ParagraphStyle(
        "TDL", parent=styles["Normal"],
        fontName="Helvetica", fontSize=8.0, leading=10.5,
        textColor=colors.HexColor("#1e293b"), alignment=TA_LEFT
    )
    td_bold = ParagraphStyle(
        "TDB", parent=styles["Normal"],
        fontName="Helvetica-Bold", fontSize=8.0, leading=10.5,
        textColor=colors.HexColor("#0f172a"), alignment=TA_LEFT
    )
    td_bold_c = ParagraphStyle(
        "TDBC", parent=styles["Normal"],
        fontName="Helvetica-Bold", fontSize=8.0, leading=10.5,
        textColor=colors.HexColor("#047857"), alignment=TA_CENTER
    )

    m = res["models"]
    best_ens = m["4g_Ensemble_Context_Stacking_Proposed"]
    w_ens = m["4f_Ensemble_Weighted_Soft_Voting"]
    s_nn = m["1_Simple_NN"]
    d_nn = m["2_Deep_NN"]
    e_nn = m["3_Encoder_Model"]
    lr_p = m["0c_Logistic_Regression_Paper"]
    rf_p = m["0a_Random_Forest_Paper"]

    story = []

    # HEADER
    story.append(Paragraph(
        "LAPORAN EKSPERIMEN ENSEMBLE MODEL: KLASIFIKASI EMOSI TWITTER BAHASA INDONESIA",
        title_style
    ))
    story.append(Paragraph(
        "Menggabungkan <b>Simple NN</b>, <b>Deep Residual NN</b>, dan <b>Multi-Head Attention Encoder</b> "
        "dengan Fitur Setara Paper <i>Saputri et al. (IALP 2018)</i> pada 10-Fold Stratified Cross-Validation",
        sub_style
    ))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#1e40af"), spaceAfter=8))

    # EXECUTIVE SUMMARY CALLOUT
    exec_box = Table([[Paragraph(
        f"<b>Ringkasan Hasil Utama:</b> Pada dataset <i>Indonesian Twitter Emotion</i> (4.401 tweet, 5 kelas emosi), "
        f"metode <i>homogeneous tree ensemble</i> di paper asli (<b>Random Forest</b>) gagal bersaing (Macro F1: <b>63.06%</b> di paper; "
        f"<b>{rf_p['macro_f1']*100:.2f}%</b> pada reproduksi kami) dibanding <b>Logistic Regression</b> (<b>69.73%</b> di paper; "
        f"<b>{lr_p['macro_f1']*100:.2f}%</b> pada reproduksi kami). Melalui arsitektur progresif berbasis fitur paper yang sama "
        f"(<i>Basic + Lexicon + POS + Orthographic</i>), model tunggal <b>Simple NN</b> meraih <b>{s_nn['macro_f1']*100:.2f}%</b>, "
        f"<b>Deep NN</b> meraih <b>{d_nn['macro_f1']*100:.2f}%</b>, dan <b>Encoder Model</b> meraih <b>{e_nn['macro_f1']*100:.2f}%</b>. "
        f"Pada bagian <b>Eksperimen Ensemble Model</b>, penggabungan beragam arsitektur melalui <b>Context-Aware Meta-Stacking Ensemble</b> "
        f"berhasil mencapai <b>Macro F1 = {best_ens['macro_f1']*100:.2f}%</b> (Accuracy <b>{best_ens['accuracy']*100:.2f}%</b>), "
        f"melampaui baseline terbaik paper asli sebesar <b>+{(best_ens['macro_f1'] - 0.6973)*100:.2f}%</b> dan mengangkat F1 kelas "
        f"minoritas <i>fear</i> dari <b>59.00%</b> menjadi <b>{best_ens['per_class']['fear']['f1']*100:.2f}%</b>.",
        body_style
    )]], colWidths=[17.6 * cm])
    exec_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#ecfdf5")),
        ("BOX", (0, 0), (-1, -1), 0.9, colors.HexColor("#10b981")),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(exec_box)
    story.append(Spacer(1, 8))

    # SECTION 1: PENYELARASAN FITUR & REPLIKASI TABEL I PAPER
    story.append(Paragraph("1. Penyelarasan Fitur &amp; Replikasi Tabel I Paper Acuan (Saputri et al., 2018)", h2_style))
    story.append(Paragraph(
        "Agar perbandingan antara model klasik, model Deep Learning tunggal, dan model Ensemble bersifat <i>apple-to-apple</i>, "
        "seluruh kelompok fitur diekstraksi mengikuti spesifikasi <b>Saputri et al. (2018)</b>: "
        "(1) <b>Basic Features</b> (<i>Shaver Indonesian Emotion Words List [EW]</i>, <i>Bag-of-Words [BoW]</i>, serta representasi "
        "<i>Word2Vec [WV]</i> dan <i>FastText Subword [FT]</i>), (2) <b>Lexicon Features</b> (<i>Vania's Lexicon</i>, "
        "<i>InSet Sentiment Lexicon</i> [3.609 positif &amp; 6.609 negatif], dan <i>Emoticon List</i>), serta "
        "(3) <b>Additional Features</b> (<i>Orthographic</i>: huruf kapital, tanda seru '!', tanda tanya '?', panjang teks pada tweet "
        "asli tanpa tag placeholder; dan <i>POS Tag</i>: frekuensi kata sifat &amp; kata negasi).",
        body_style
    ))

    fig6_path = os.path.join(FIG_DIR, "fig6_table1_feature_replication.png")
    if os.path.exists(fig6_path):
        story.append(RLImage(fig6_path, width=17.2 * cm, height=7.0 * cm))
        story.append(Spacer(1, 6))

    # SECTION 2: METODOLOGI ENSEMBLE & AUDIT KERAGAMAN MODEL
    story.append(Paragraph("2. Metodologi Eksperimen Ensemble &amp; Audit Keragaman Model (Model Diversity)", h2_style))
    story.append(Paragraph(
        "Seluruh model dievaluasi dengan <b>10-Fold Stratified Cross-Validation (seed=42)</b> yang identik. Setiap model dasar "
        "menghasilkan matriks probabilitas <i>Out-of-Fold (OOF)</i> berukuran (4.401 &times; 5). Sebelum penggabungan, dilakukan "
        "audit keragaman prediksi (<i>Pairwise Disagreement</i>) dan korelasi kesalahan (<i>Error Correlation</i>). "
        f"Hasil audit menunjukkan bahwa batas atas teoretis (<b>Oracle Upper Bound</b>) mencapai "
        f"<b>{res['diversity_diagnostics']['oracle_dl_upper_bound']*100:.2f}%</b> pada pool 3 model DL dan "
        f"<b>{res['diversity_diagnostics']['oracle_hybrid_upper_bound']*100:.2f}%</b> pada pool hibrida, membuktikan tingginya sifat "
        "saling melengkapi (komplementer) antar-model.",
        body_style
    ))

    fig2_path = os.path.join(FIG_DIR, "fig2_model_diversity_and_correlation.png")
    if os.path.exists(fig2_path):
        story.append(RLImage(fig2_path, width=17.2 * cm, height=6.8 * cm))
        story.append(Spacer(1, 6))

    story.append(PageBreak())

    # SECTION 3: TABEL HASIL UTAMA PROGRESI MODEL & STRATEGI ENSEMBLE
    story.append(Paragraph("3. Hasil Eksperimen Utama: Single Models vs. 6 Strategi Ensemble", h2_style))

    fig1_path = os.path.join(FIG_DIR, "fig1_overall_model_progression.png")
    if os.path.exists(fig1_path):
        story.append(RLImage(fig1_path, width=17.4 * cm, height=7.8 * cm))
        story.append(Spacer(1, 6))

    main_rows = [
        [
            Paragraph("Kategori / Nama Model", th_style),
            Paragraph("Macro Precision", th_style),
            Paragraph("Macro Recall", th_style),
            Paragraph("Macro F1-Score", th_style),
            Paragraph("Accuracy", th_style),
            Paragraph("Selisih vs Paper Best", th_style),
        ]
    ]
    display_models = [
        ("Paper_Reference_Saputri2018_LR", "Paper Ref: Logistic Regression (Saputri 2018)", False),
        ("0a_Random_Forest_Paper", "Baseline Paper: Random Forest (Tree Ensemble)", False),
        ("0b_Linear_SVM_Paper", "Baseline Paper: Linear SVM", False),
        ("0c_Logistic_Regression_Paper", "Baseline Paper: Logistic Regression (Repro)", False),
        ("1_Simple_NN", "Base DL 1: Simple NN (Shallow 1-Layer MLP)", False),
        ("2_Deep_NN", "Base DL 2: Deep NN (3-Block Residual + Highway MLP)", False),
        ("3_Encoder_Model", "Base DL 3: Encoder Model (MH Self-Attention + Gate)", False),
        ("4a_Ensemble_Hard_Voting", "Ensemble 1: Hard Voting (Majority Vote)", False),
        ("4b_Ensemble_Soft_Voting_3DL", "Ensemble 2: Soft Voting (3 DL Models: Simple+Deep+Enc)", False),
        ("4c_Ensemble_Soft_Voting_All", "Ensemble 3: Soft Voting (Full Hybrid Pool)", False),
        ("4d_Ensemble_Rank_Averaging", "Ensemble 4: Rank Averaging (Non-Parametric Percentile)", False),
        ("4e_Ensemble_Temp_Scaled_Voting", "Ensemble 5: Temperature-Scaled Calibrated Soft Voting", False),
        ("4f_Ensemble_Weighted_Soft_Voting", "Ensemble 6: Optimized Weighted Soft Voting (Simplex)", True),
        ("4g_Ensemble_Context_Stacking_Proposed", "Proposed: Context-Aware Meta-Stacking Ensemble", True),
    ]
    for m_key, m_name, is_hi in display_models:
        mv = m[m_key]
        diff = (mv["macro_f1"] - 0.6973) * 100
        diff_str = f"{diff:+.2f}%"
        main_rows.append([
            Paragraph(m_name, td_bold if is_hi else td_left),
            Paragraph(f"{mv['macro_precision']*100:.2f}%", td_bold_c if is_hi else td_style),
            Paragraph(f"{mv['macro_recall']*100:.2f}%", td_bold_c if is_hi else td_style),
            Paragraph(f"{mv['macro_f1']*100:.2f}%", td_bold_c if is_hi else td_style),
            Paragraph(f"{mv['accuracy']*100:.2f}%", td_bold_c if is_hi else td_style),
            Paragraph(diff_str, td_bold_c if is_hi else td_style),
        ])

    t_main = Table(main_rows, colWidths=[6.6 * cm, 2.1 * cm, 2.1 * cm, 2.3 * cm, 2.1 * cm, 2.4 * cm], repeatRows=1)
    t_main.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#ecfdf5")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t_main)
    story.append(Spacer(1, 8))

    # SECTION 4: ANALISIS PER KELAS & CONFUSION MATRIX
    story.append(Paragraph("4. Evaluasi Per Kelas Emosi &amp; Perbandingan Confusion Matrix", h2_style))
    story.append(Paragraph(
        "Di paper Saputri et al. (2018) Tabel II, kelemahan terbesar terletak pada kelas minoritas <b>fear</b> "
        "(Precision 65%, Recall 53%, F1 <b>59.00%</b>) serta tingginya kebingungan antara kelas <b>anger</b> dan <b>joy</b>. "
        "Tabel di bawah dan Gambar 3–4 membuktikan bahwa <b>Context-Aware Meta-Stacking Ensemble</b> secara konsisten "
        "meningkatkan keseimbangan Precision dan Recall di seluruh 5 kelas emosi.",
        body_style
    ))

    fig3_path = os.path.join(FIG_DIR, "fig3_per_class_f1_comparison.png")
    if os.path.exists(fig3_path):
        story.append(RLImage(fig3_path, width=17.0 * cm, height=7.4 * cm))
        story.append(Spacer(1, 6))

    fig4_path = os.path.join(FIG_DIR, "fig4_confusion_matrix_comparison.png")
    if os.path.exists(fig4_path):
        story.append(RLImage(fig4_path, width=17.0 * cm, height=6.8 * cm))
        story.append(Spacer(1, 6))

    story.append(PageBreak())

    # SECTION 5: STUDI ABLASI SUBSET MODEL & BOBOT OPTIMAL
    story.append(Paragraph("5. Studi Ablasi Kombinasi Model (Leave-One-Out) &amp; Bobot Ensemble", h2_style))
    story.append(Paragraph(
        "Untuk memverifikasi bahwa setiap komponen model memberikan kontribusi nyata di dalam Ensemble, kami melakukan "
        "eksperimen <i>Pairwise Subset</i> dan <i>Leave-One-Out Ensemble Ablation</i>. Menghapus salah satu dari "
        "<b>Simple NN</b>, <b>Deep NN</b>, atau <b>Encoder Model</b> menurunkan Macro F1 secara konsisten, membuktikan "
        "bahwa representasi dangkal (leksikal langsung), representasi residual dalam, dan representasi <i>self-attention</i> "
        "saling melengkapi.",
        body_style
    ))

    fig5_path = os.path.join(FIG_DIR, "fig5_ensemble_subset_ablation_and_weights.png")
    if os.path.exists(fig5_path):
        story.append(RLImage(fig5_path, width=17.2 * cm, height=6.6 * cm))
        story.append(Spacer(1, 8))

    # Per-class detailed table comparing Paper Table II vs Proposed Ensemble
    cls_rows = [
        [
            Paragraph("Kelas Emosi", th_style),
            Paragraph("Paper (Saputri 2018)<br/>P / R / F1", th_style),
            Paragraph("Simple NN<br/>F1-Score", th_style),
            Paragraph("Deep NN<br/>F1-Score", th_style),
            Paragraph("Encoder Model<br/>F1-Score", th_style),
            Paragraph("Proposed Ensemble<br/>P / R / F1", th_style),
            Paragraph("Gain F1 vs Paper", th_style),
        ]
    ]
    for c_disp in ["love", "joy", "anger", "sadness", "fear"]:
        p_ref = m["Paper_Reference_Saputri2018_LR"]["per_class"][c_disp]
        p_ens_c = best_ens["per_class"][c_disp]
        gain_c = (p_ens_c["f1"] - p_ref["f1"]) * 100
        cls_rows.append([
            Paragraph(f"<b>{c_disp.upper()}</b>", td_style),
            Paragraph(f"{p_ref['precision']*100:.0f}% / {p_ref['recall']*100:.0f}% / <b>{p_ref['f1']*100:.1f}%</b>", td_style),
            Paragraph(f"{s_nn['per_class'][c_disp]['f1']*100:.2f}%", td_style),
            Paragraph(f"{d_nn['per_class'][c_disp]['f1']*100:.2f}%", td_style),
            Paragraph(f"{e_nn['per_class'][c_disp]['f1']*100:.2f}%", td_style),
            Paragraph(
                f"{p_ens_c['precision']*100:.1f}% / {p_ens_c['recall']*100:.1f}% / "
                f"<b>{p_ens_c['f1']*100:.2f}%</b>", td_bold_c
            ),
            Paragraph(f"{gain_c:+.2f}%", td_bold_c),
        ])
    t_cls = Table(cls_rows, colWidths=[2.2 * cm, 3.3 * cm, 2.2 * cm, 2.2 * cm, 2.3 * cm, 3.4 * cm, 2.0 * cm], repeatRows=1)
    t_cls.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0fdfa")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t_cls)
    story.append(Spacer(1, 8))

    # SECTION 6: STUDI KASUS KUALITATIF
    story.append(Paragraph("6. Analisis Kualitatif: Contoh Tweet yang Diselamatkan oleh Ensemble", h2_style))
    case_rows = [
        [
            Paragraph("Potongan Tweet (Indonesian Twitter)", th_style),
            Paragraph("Label Asli", th_style),
            Paragraph("Simple NN", th_style),
            Paragraph("Deep NN", th_style),
            Paragraph("Encoder", th_style),
            Paragraph("Ensemble (Ours)", th_style),
        ]
    ]
    for cs in res["case_studies"][:6]:
        case_rows.append([
            Paragraph(cs["tweet"].replace("<", "&lt;").replace(">", "&gt;"), td_left),
            Paragraph(f"<b>{cs['true_emotion']}</b>", td_style),
            Paragraph(cs["SimpleNN_pred"], td_style),
            Paragraph(cs["DeepNN_pred"], td_style),
            Paragraph(cs["Encoder_pred"], td_style),
            Paragraph(f"<b>{cs['Ensemble_pred']} ({cs['Ensemble_confidence']*100:.0f}%)</b>", td_bold_c),
        ])
    t_case = Table(case_rows, colWidths=[8.6 * cm, 1.8 * cm, 1.7 * cm, 1.7 * cm, 1.7 * cm, 2.1 * cm], repeatRows=1)
    t_case.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t_case)

    doc.build(story, onFirstPage=add_footer, onLaterPages=add_footer)
    print(f"Report PDF generated at: {PDF_OUT}")


if __name__ == "__main__":
    build_report()
