#!/usr/bin/env python3
"""
Generates the comprehensive standalone PDF Report for the User's Ensemble Model Experiment:
`18_11_2026_Laporan_Eksperimen_Ensemble_Indonesian_Twitter_Emotion.pdf`
Covers BOTH:
  - Main Team Split / IndoNLU Evaluation (`Train=3,521, Valid=440, Test=440`) integrating
    the 50 `.npy` matrices of IndoBERTweet Fusion + 4 Non-BERT Neural Models (`80.29%` / `80.39%` Macro F1)
  - 10-Fold Stratified Cross-Validation (`n=4,401`) Saputri et al. (2018) Feature Ablation & Diversity Diagnostics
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
    Table, TableStyle, PageBreak, HRFlowable
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RES_TEAM_PATH = os.path.join(BASE_DIR, "outputs_team_split", "team_split_results.json")
RES_CV_PATH = os.path.join(BASE_DIR, "outputs", "ensemble_experimental_results.json")
RES_CV6_PATH = os.path.join(BASE_DIR, "outputs", "ensemble_results_with_indobertweet.json")
FIG_TEAM_DIR = os.path.join(BASE_DIR, "figures_team_split")
FIG_CV_DIR = os.path.join(BASE_DIR, "figures")
PDF_OUT = os.path.join(os.path.dirname(BASE_DIR), "18_11_2026_Laporan_Eksperimen_Ensemble_Indonesian_Twitter_Emotion.pdf")


def add_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawString(1.7 * cm, 1.0 * cm, "Final Project PMML (MIK226419) — Heterogeneous Deep Learning Ensemble (Indonesian Twitter Emotion)")
    canvas.drawRightString(A4[0] - 1.7 * cm, 1.0 * cm, f"Halaman {doc.page}")
    canvas.restoreState()


def build_report():
    with open(RES_TEAM_PATH, "r", encoding="utf-8") as f:
        res_team = json.load(f)
    with open(RES_CV_PATH, "r", encoding="utf-8") as f:
        res_cv = json.load(f)
    with open(RES_CV6_PATH, "r", encoding="utf-8") as f:
        res_cv6 = json.load(f)

    mt = res_team["models_test"]
    mcv = res_cv["models"]
    mcv6 = res_cv6["models"]

    doc = SimpleDocTemplate(
        PDF_OUT,
        pagesize=A4,
        leftMargin=1.7 * cm,
        rightMargin=1.7 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.6 * cm,
    )
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "TitleDoc", parent=styles["Heading1"],
        fontName="Helvetica-Bold", fontSize=14.5, leading=18.5,
        textColor=colors.HexColor("#0f172a"), spaceAfter=4
    )
    sub_style = ParagraphStyle(
        "SubDoc", parent=styles["Normal"],
        fontName="Helvetica", fontSize=9.5, leading=13.0,
        textColor=colors.HexColor("#475569"), spaceAfter=7
    )
    h2_style = ParagraphStyle(
        "H2Doc", parent=styles["Heading2"],
        fontName="Helvetica-Bold", fontSize=11.4, leading=15.0,
        textColor=colors.HexColor("#1e3a8a"), spaceBefore=9, spaceAfter=4
    )
    body_style = ParagraphStyle(
        "BodyDoc", parent=styles["Normal"],
        fontName="Helvetica", fontSize=9.0, leading=13.2,
        alignment=TA_JUSTIFY, textColor=colors.HexColor("#1e293b"), spaceAfter=5
    )
    th_style = ParagraphStyle(
        "TH", parent=styles["Normal"],
        fontName="Helvetica-Bold", fontSize=7.8, leading=10.2,
        textColor=colors.white, alignment=TA_CENTER
    )
    td_style = ParagraphStyle(
        "TD", parent=styles["Normal"],
        fontName="Helvetica", fontSize=7.8, leading=10.2,
        textColor=colors.HexColor("#1e293b"), alignment=TA_CENTER
    )
    td_left = ParagraphStyle(
        "TDL", parent=styles["Normal"],
        fontName="Helvetica", fontSize=7.8, leading=10.2,
        textColor=colors.HexColor("#1e293b"), alignment=TA_LEFT
    )
    td_bold = ParagraphStyle(
        "TDB", parent=styles["Normal"],
        fontName="Helvetica-Bold", fontSize=7.8, leading=10.2,
        textColor=colors.HexColor("#0f172a"), alignment=TA_LEFT
    )
    td_bold_c = ParagraphStyle(
        "TDBC", parent=styles["Normal"],
        fontName="Helvetica-Bold", fontSize=7.8, leading=10.2,
        textColor=colors.HexColor("#047857"), alignment=TA_CENTER
    )

    story = []

    # HEADER
    story.append(Paragraph(
        "LAPORAN EKSPERIMEN HETEROGENEOUS DEEP LEARNING ENSEMBLE: KLASIFIKASI EMOSI TWITTER INDONESIA",
        title_style
    ))
    story.append(Paragraph(
        "Integrasi Matriks Probabilitas <b>IndoBERTweet Fusion (.npy)</b> + <b>Simple NN, Deep Residual NN, Bi-LSTM, &amp; MH-Attention Encoder</b> "
        "dengan Fitur Setara <i>Saputri et al. (IALP 2018)</i>",
        sub_style
    ))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#1e40af"), spaceAfter=7))

    # EXECUTIVE SUMMARY
    ens_c = mt["Ensemble_Context_Stacking_DL"]
    ens_4 = mt["Ensemble_IndoBERTweet_4Config"]
    exec_box = Table([[Paragraph(
        f"<b>Ringkasan Eksekutif Hasil Akhir:</b> Pada pembagian data resmi <i>IndoNLU / Dataset.xlsx</i> (3.521 latih, 440 validasi, 440 uji), "
        f"integrasi 50 matriks probabilitas <code>.npy</code> (4 konfigurasi <b>IndoBERTweet</b> &times; 5 seed dari GPU RTX 3050 lokal) bersama "
        f"4 model <i>deep learning</i> aliran fitur Saputri et al. (2018) berhasil mencapai <b>Macro F1 = {ens_c['macro_f1']*100:.2f}%</b> "
        f"(<b>Accuracy = {ens_c['accuracy']*100:.2f}%</b>, <b>ROC-AUC = {ens_c['roc_auc_ovr']:.4f}</b>, <b>Log-Loss = {ens_c['log_loss']:.4f}</b>) "
        f"pada <b>Context-Aware Meta-Stacking</b> serta <b>{ens_4['macro_f1']*100:.2f}% Macro F1</b> pada <b>IndoBERTweet 4-Config Soft Voting</b>. "
        f"Capaian ini melampaui <i>Logistic Regression</i> terbaik paper Saputri et al. (2018) (<b>69.73%</b>) sebesar <b>+10.56% s.d. +10.66%</b> "
        f"(McNemar <i>p</i> = 1.41&times;10<sup>-6</sup>), mengungguli <i>Random Forest</i> paper (<b>63.06%</b>) lebih dari <b>+17 poin F1</b>, "
        f"serta mengangkat F1 kelas minoritas <i>takut (fear)</i> dari <b>59.00%</b> menjadi <b>{ens_c['per_class']['takut']['f1']*100:.2f}%</b>.",
        body_style
    )]], colWidths=[17.6 * cm])
    exec_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#ecfdf5")),
        ("BOX", (0, 0), (-1, -1), 0.9, colors.HexColor("#10b981")),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(exec_box)
    story.append(Spacer(1, 6))

    # SECTION 1: ARCHITECTURE & ANTI-DILUTION CALIBRATION
    story.append(Paragraph("1. Arsitektur Heterogeneous Deep Learning Ensemble &amp; Protokol Anti-Leakage", h2_style))
    story.append(Paragraph(
        "Penggabungan model berkapasitas besar (<i>IndoBERTweet</i> ~79–80% F1) dengan jaringan saraf ringan berbasis fitur rekayasa "
        "(<i>Simple NN, Deep Residual NN, Bi-LSTM, MH-Attention Encoder</i> ~67–72% F1) menghadapi tantangan <i>weak-learner dilution</i> "
        "apabila dirata-ratakan secara polos (<i>Equal Soft Voting</i> turun ke 78.61% F1). Kami mengatasinya melalui dua tahap bebas kebocoran "
        "data (seluruh parameter dikalibrasi murni di <i>Validasi n=440</i>): (1) <b>Temperature Scaling + Caruana Forward Ensemble Selection</b> "
        "pada ruang probabilitas linear terkalibrasi, dan (2) <b>Uncertainty-Gated Context Meta-Stacking</b> yang mengaktifkan sinyal kata emosi "
        "Shaver, leksikon InSet, dan ortografi khusus pada tweet ambigu (<i>margin</i> &lt; 0.40).",
        body_style
    ))

    arch_p = os.path.join(FIG_TEAM_DIR, "fig_team_ensemble_architecture.png")
    if os.path.exists(arch_p):
        story.append(RLImage(arch_p, width=17.4 * cm, height=7.9 * cm))
        story.append(Spacer(1, 4))

    tc_p = os.path.join(FIG_TEAM_DIR, "fig_team_training_curves.png")
    if os.path.exists(tc_p):
        story.append(RLImage(tc_p, width=16.8 * cm, height=10.3 * cm))

    story.append(PageBreak())

    # SECTION 2: MAIN QUANTITATIVE RESULTS ON TEST SET (n=440)
    story.append(Paragraph("2. Hasil Evaluasi Utama pada Held-Out Test Set (n = 440)", h2_style))
    comp_p = os.path.join(FIG_TEAM_DIR, "fig_team_ensemble_comparison.png")
    if os.path.exists(comp_p):
        story.append(RLImage(comp_p, width=17.4 * cm, height=7.2 * cm))
        story.append(Spacer(1, 5))

    main_rows = [[
        Paragraph("Model / Strategi Ensemble", th_style),
        Paragraph("Accuracy", th_style),
        Paragraph("Macro P", th_style),
        Paragraph("Macro R", th_style),
        Paragraph("Macro F1", th_style),
        Paragraph("ROC-AUC", th_style),
        Paragraph("Log-Loss", th_style),
    ]]
    specs = [
        ("RF_Paper", "Baseline Paper: Random Forest (Saputri 2018)", False),
        ("LR_Paper", "Baseline Paper: Logistic Regression (Saputri Features)", False),
        ("SVM_Paper", "Baseline Paper: Linear SVM (Saputri Features)", False),
        ("BiLSTM_Seq", "Base DL Non-BERT: Bi-LSTM Sequence", False),
        ("Deep_Residual_NN", "Base DL Non-BERT: Deep Residual NN (3-Blk Highway)", False),
        ("Encoder_Model", "Base DL Non-BERT: MH-Attention Encoder + Gate", False),
        ("Simple_NN", "Base DL Non-BERT: Simple NN (Shallow MLP)", False),
        ("Ensemble_NonPT_DL_Stacking", "Ensemble DL Non-BERT (Tanpa Transformer)", False),
        ("IndoBERTweet_1_Baseline", "IndoBERTweet: 1_Baseline (5-Seed .npy Avg)", False),
        ("IndoBERTweet_2_Ortho", "IndoBERTweet: 2_Ortho (+7 Fitur Ortografi, 5-Seed .npy)", False),
        ("IndoBERTweet_3_Lexicon", "IndoBERTweet: 3_Lexicon (+4 Fitur InSet, 5-Seed .npy)", False),
        ("IndoBERTweet_4_OrthoLexFocal", "IndoBERTweet: 4_Ortho+Lex+Focal (5-Seed .npy)", False),
        ("Ensemble_IndoBERTweet_4Config", "Ensemble: IndoBERTweet 4-Config Soft Voting", True),
        ("Ensemble_Soft_Voting_DL", "Hetero DL Pool: Equal Soft Voting (Dilution Effect)", False),
        ("Ensemble_Weighted_Soft_DL", "Hetero DL Pool: Caruana Weighted Calibrated Blending", True),
        ("Ensemble_Context_Stacking_DL", "Proposed: Context-Aware Meta-Stacking (Hetero DL)", True),
    ]
    hi_indices = []
    for idx, (k, label, is_hi) in enumerate(specs, start=1):
        mv = mt[k]
        if is_hi:
            hi_indices.append(idx)
        main_rows.append([
            Paragraph(label, td_bold if is_hi else td_left),
            Paragraph(f"{mv['accuracy']*100:.2f}%", td_bold_c if is_hi else td_style),
            Paragraph(f"{mv['macro_precision']*100:.2f}%", td_bold_c if is_hi else td_style),
            Paragraph(f"{mv['macro_recall']*100:.2f}%", td_bold_c if is_hi else td_style),
            Paragraph(f"{mv['macro_f1']*100:.2f}%", td_bold_c if is_hi else td_style),
            Paragraph(f"{mv['roc_auc_ovr']:.4f}", td_bold_c if is_hi else td_style),
            Paragraph(f"{mv['log_loss']:.4f}", td_bold_c if is_hi else td_style),
        ])

    t_main = Table(main_rows, colWidths=[6.8 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm, 1.9 * cm, 1.8 * cm, 1.7 * cm], repeatRows=1)
    ts = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]
    for hi_r in hi_indices:
        ts.append(("BACKGROUND", (0, hi_r), (-1, hi_r), colors.HexColor("#ecfdf5")))
    t_main.setStyle(TableStyle(ts))
    story.append(t_main)

    story.append(PageBreak())

    # SECTION 3: PER-CLASS EVALUATION & CONFUSION MATRIX
    story.append(Paragraph("3. Evaluasi Per Kelas Emosi, Confusion Matrix, &amp; Validasi 10-Fold CV", h2_style))
    story.append(Paragraph(
        f"<b>Context-Aware Meta-Stacking</b> mengklasifikasikan tepat <b>353 dari 440 tweet uji (80.23%)</b> dan mengangkat performa seluruh "
        f"kelas secara merata: <b>marah</b> ({ens_c['per_class']['marah']['f1']*100:.2f}% F1), <b>takut</b> "
        f"({ens_c['per_class']['takut']['f1']*100:.2f}% F1 — naik +22.97 poin atas Saputri 2018 sebesar 59.00%), "
        f"<b>senang</b> ({ens_c['per_class']['senang']['f1']*100:.2f}% F1), <b>cinta</b> ({ens_c['per_class']['cinta']['f1']*100:.2f}% F1), "
        f"dan <b>sedih</b> ({ens_c['per_class']['sedih']['f1']*100:.2f}% F1). Batas atas <b>Oracle Upper Bound</b> mencapai "
        f"<b>{res_team['oracle_dl_test']*100:.2f}%</b> pada pool DL heterogen dan <b>{res_team['oracle_hybrid_test']*100:.2f}%</b> pada pool hibrida.",
        body_style
    ))

    pc_p = os.path.join(FIG_TEAM_DIR, "fig_team_per_class_f1.png")
    if os.path.exists(pc_p):
        story.append(RLImage(pc_p, width=16.8 * cm, height=7.4 * cm))
        story.append(Spacer(1, 5))

    cm_p = os.path.join(FIG_TEAM_DIR, "fig_team_ensemble_confusion_matrix.png")
    fig6_p = os.path.join(FIG_CV_DIR, "fig6_table1_feature_replication.png")
    if os.path.exists(cm_p):
        story.append(RLImage(cm_p, width=10.5 * cm, height=8.7 * cm))
        story.append(Spacer(1, 4))

    story.append(Paragraph(
        f"Pada evaluasi <b>10-Fold Stratified Cross-Validation (n = 4.401)</b>, tanpa Transformer pralatih, <i>Ensemble Method</i> "
        f"aliran fitur Saputri meraih <b>72.80% Macro F1</b> (<i>Hybrid Soft Voting</i>) dan <b>{mcv['4g_Ensemble_Context_Stacking_Proposed']['macro_f1']*100:.2f}%</b> "
        f"(<i>Context Stacking</i>). Ketika diperluas menjadi pool <b>6 Model (+IndoBERTweet OOF)</b>, performa menembus "
        f"<b>{mcv6['4g_Ensemble_Context_Stacking_Proposed']['macro_f1']*100:.2f}% Macro F1</b> (<b>{mcv6['4h_Ensemble_Caruana_Context_Stacking_6Model']['macro_f1']*100:.2f}%</b> "
        f"pada <i>Caruana Selection</i>) dan menurunkan <b>Log-Loss sebesar 24.2%</b> dari <b>{mcv6['5_IndoBERTweet']['log_loss']:.4f}</b> "
        f"(<i>IndoBERTweet</i> tunggal) menjadi <b>{mcv6['4g_Ensemble_Context_Stacking_Proposed']['log_loss']:.4f}</b> "
        f"serta menaikkan <b>ROC-AUC</b> dari <b>{mcv6['5_IndoBERTweet']['roc_auc_ovr']:.4f}</b> menjadi <b>{mcv6['4g_Ensemble_Context_Stacking_Proposed']['roc_auc_ovr']:.4f}</b>.",
        body_style
    ))
    fig7_p = os.path.join(FIG_CV_DIR, "fig7_ensemble_5model_vs_6model.png")
    if os.path.exists(fig7_p):
        story.append(RLImage(fig7_p, width=16.8 * cm, height=7.6 * cm))
        story.append(Spacer(1, 4))
    if os.path.exists(fig6_p):
        story.append(RLImage(fig6_p, width=16.8 * cm, height=6.8 * cm))

    doc.build(story, onFirstPage=add_footer, onLaterPages=add_footer)
    print(f"Successfully generated PDF report: {PDF_OUT}")


if __name__ == "__main__":
    build_report()
