"""Generate editable 16:9 PowerPoint presentation (slides/presentation.pptx)
matching slides/main.tex with high-res paper figures and full speaker notes.
Run with system Python (which has python-pptx installed):
    python slides/generate_pptx.py
"""
from __future__ import annotations

from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
OUT_PATH = ROOT / "slides" / "presentation.pptx"

NAVY = RGBColor(0x1E, 0x3A, 0x5F)
ACCENT = RGBColor(0x25, 0x63, 0xEB)
MUTED = RGBColor(0x47, 0x55, 0x69)
RULE = RGBColor(0xCB, 0xD5, 0xE1)
SOFTBG = RGBColor(0xF8, 0xFA, 0xFC)
DARK = RGBColor(0x1E, 0x29, 0x3B)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def add_header(slide, title: str, page_num: int, total_pages: int) -> None:
    # Title text
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.28), Inches(12.2), Inches(0.62))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.name = "Calibri"
    r.font.size = Pt(26)
    r.font.bold = True
    r.font.color.rgb = NAVY

    # Thin divider line
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(0.95), Inches(12.23), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = RULE
    line.line.fill.background()

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.08), Inches(10.2), Inches(0.3))
    fp = ft.text_frame.paragraphs[0]
    fr = fp.add_run()
    fr.text = "Floor-Filtered Elaboration and Operational Calibration Drift (2018–2026)"
    fr.font.name = "Calibri"
    fr.font.size = Pt(11)
    fr.font.color.rgb = MUTED

    pn = slide.shapes.add_textbox(Inches(11.3), Inches(7.08), Inches(1.48), Inches(0.3))
    pp = pn.text_frame.paragraphs[0]
    pp.alignment = PP_ALIGN.RIGHT
    pr = pp.add_run()
    pr.text = f"{page_num} / {total_pages}"
    pr.font.name = "Calibri"
    pr.font.size = Pt(11)
    pr.font.color.rgb = MUTED


def add_bullets(slide, left: float, top: float, width: float, height: float, items: list[tuple[str, str]], font_size: int = 16) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(7)
        r_dot = p.add_run()
        r_dot.text = "• "
        r_dot.font.name = "Calibri"
        r_dot.font.size = Pt(font_size)
        r_dot.font.bold = True
        r_dot.font.color.rgb = ACCENT
        if lead:
            r_lead = p.add_run()
            r_lead.text = lead + " "
            r_lead.font.name = "Calibri"
            r_lead.font.size = Pt(font_size)
            r_lead.font.bold = True
            r_lead.font.color.rgb = DARK
        r_body = p.add_run()
        r_body.text = body
        r_body.font.name = "Calibri"
        r_body.font.size = Pt(font_size)
        r_body.font.color.rgb = DARK


def add_note(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def add_figure_slide(prs, page_num: int, total_pages: int, title: str, fig_png: str, bullets: list[tuple[str, str]], note: str) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, title, page_num, total_pages)
    img_path = FIG_DIR / fig_png
    if img_path.exists():
        from PIL import Image
        with Image.open(img_path) as im:
            iw, ih = im.size
        max_w, max_h = 11.9, 4.15
        scale = min(max_w / iw, max_h / ih)
        w, h = iw * scale, ih * scale
        left = (13.333 - w) / 2.0
        top = 1.08 + (max_h - h) / 2.0
        slide.shapes.add_picture(str(img_path), Inches(left), Inches(top), width=Inches(w), height=Inches(h))
    add_bullets(slide, 0.60, 5.38, 12.13, 1.62, bullets, font_size=14)
    add_note(slide, note)


def add_two_col_slide(prs, page_num: int, total_pages: int, title: str, left_head: str, left_items: list[tuple[str, str]], right_head: str, right_items: list[tuple[str, str]], note: str, right_box: bool = False) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, title, page_num, total_pages)

    # Left column heading + bullets
    lh = slide.shapes.add_textbox(Inches(0.60), Inches(1.22), Inches(5.8), Inches(0.45))
    lp = lh.text_frame.paragraphs[0]
    lr = lp.add_run()
    lr.text = left_head
    lr.font.name = "Calibri"
    lr.font.size = Pt(19)
    lr.font.bold = True
    lr.font.color.rgb = NAVY
    add_bullets(slide, 0.60, 1.78, 5.85, 5.0, left_items, font_size=16)

    # Right column (optional card background)
    if right_box:
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.75), Inches(1.18), Inches(6.0), Inches(5.45))
        card.fill.solid()
        card.fill.fore_color.rgb = SOFTBG
        card.line.color.rgb = RULE
        rh_left, rh_top, b_left, b_top, b_w = 7.05, 1.42, 7.05, 1.98, 5.45
    else:
        rh_left, rh_top, b_left, b_top, b_w = 6.80, 1.22, 6.80, 1.78, 5.90

    rh = slide.shapes.add_textbox(Inches(rh_left), Inches(rh_top), Inches(b_w), Inches(0.45))
    rp = rh.text_frame.paragraphs[0]
    rr = rp.add_run()
    rr.text = right_head
    rr.font.name = "Calibri"
    rr.font.size = Pt(19)
    rr.font.bold = True
    rr.font.color.rgb = NAVY
    add_bullets(slide, b_left, b_top, b_w, 4.7, right_items, font_size=16)
    add_note(slide, note)


def main() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    total = 16

    # Slide 1: Title
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.18))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.55), Inches(11.53), Inches(1.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "Floor-Filtered Elaboration and Operational Calibration Drift"
    r.font.name = "Calibri"
    r.font.size = Pt(36)
    r.font.bold = True
    r.font.color.rgb = NAVY

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.space_before = Pt(12)
    r2 = p2.add_run()
    r2.text = "Multi-Platform Evidence from Public STEM Q&A Communities (2018–2026)"
    r2.font.name = "Calibri"
    r2.font.size = Pt(22)
    r2.font.color.rgb = MUTED

    rule = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(4.65), Inches(3.85), Inches(4.03), Inches(0.04))
    rule.fill.solid()
    rule.fill.fore_color.rgb = ACCENT
    rule.line.fill.background()

    meta = s1.shapes.add_textbox(Inches(1.2), Inches(4.30), Inches(10.93), Inches(2.0))
    mtf = meta.text_frame
    mtf.word_wrap = True
    mp1 = mtf.paragraphs[0]
    mp1.alignment = PP_ALIGN.CENTER
    mr1 = mp1.add_run()
    mr1.text = "Anonymous Author(s)"
    mr1.font.name = "Calibri"
    mr1.font.size = Pt(20)
    mr1.font.bold = True
    mr1.font.color.rgb = DARK

    mp2 = mtf.add_paragraph()
    mp2.alignment = PP_ALIGN.CENTER
    mp2.space_before = Pt(6)
    mr2 = mp2.add_run()
    mr2.text = "Submitted for Blind Peer Review  |  Conference Oral Presentation (15 min)"
    mr2.font.name = "Calibri"
    mr2.font.size = Pt(15)
    mr2.font.color.rgb = MUTED

    mp3 = mtf.add_paragraph()
    mp3.alignment = PP_ALIGN.CENTER
    mp3.space_before = Pt(24)
    mr3 = mp3.add_run()
    mr3.text = "17 Frozen Archives (2008–2024)  •  Isolated G=18 Expansion (1.30M Posts)  •  Live API (2023–2026)"
    mr3.font.name = "Calibri"
    mr3.font.size = Pt(14)
    mr3.font.color.rgb = MUTED
    add_note(s1, "Wait for chair introduction. State title and 2018–2026 multi-platform scope. Timing: 0:20.")

    # Slide 2: Motivation
    add_two_col_slide(
        prs, 2, total,
        "Beyond Stack Overflow: What Really Shifted in STEM Q&A?",
        "The Popular Narrative & Four Questions",
        [
            ("Stack Overflow:", "dropped ~25% right after ChatGPT."),
            ("Math RCT (Bastani et al.):", "unfettered GPT +48% practice, -17% unaided exam."),
            ("Demand:", "Did public STEM Q&A collapse or filter upward?"),
            ("Supply & Methods:", "Did experts exit? What survives pre-AI placebos?"),
            ("Operations:", "Do deployed triage classifiers break under shift?"),
        ],
        "Core Preview",
        [
            ("No Wave-1 collapse:", "Volume, answer rate, and veteran retention are nulls."),
            ("Floor-filtered prose:", "Pure-prose Q25 clears G=18 exact RI (p=0.0086)."),
            ("Pre-AI falsification:", "Aging placebos & zero-OOV refute naive attribution."),
            ("Delay-aware recalibration:", "Beats periodic full retraining across 8/8 STEM sites (M4)."),
        ],
        "Contrast Stack Overflow (-25%) with public STEM Q&A and preview our four falsification-driven findings. Timing: 0:55.",
        right_box=True,
    )

    # Slide 3: Zero-Leakage Data & Design
    add_two_col_slide(
        prs, 3, total,
        "Zero-Leakage Multi-Platform Benchmark (2008–2026)",
        "Three-Layer Corpus Architecture",
        [
            ("Frozen Benchmark (G=14 + 3):", "17 Archive.org dumps locked in MANIFEST.sha256 (23 files)."),
            ("Full-History Scale:", "836,235 questions; 589,201 answers; 284k STEM + 106k indoor controls."),
            ("Isolated Phase-4 (G=18):", "+math, electronics, biology, astronomy -> 1,297,032 posts."),
            ("Stitched 2018–2026 Panel (G=14+3):", "All 17 sites via API v2.3 (1,498 main site-mos) + 1,000 recent bodies."),
        ],
        "Four Built-In Anti-Bias Guards",
        [
            ("1. Zero Look-Ahead:", "True first-ever post from site inception (never 2024 reputation)."),
            ("2. Zero Right-Censoring:", "Volume/answer panel ends 2024-02-29; 90d retention ends 2023-12-31."),
            ("3. Indoor Controls:", "10 year-round non-code sites avoid summer-peak bias."),
            ("4. Small-Cluster Rigor:", "Exact Fisher RI, Webb-6 WCB (B=4,999), strike controls."),
        ],
        "Walk through our 3-layer corpus and four anti-leakage design contracts. Timing: 1:00.",
    )

    # Slide 4: Fig 1
    add_figure_slide(
        prs, 4, total,
        "Wave 1 (2022–2024): No Differential Volume Collapse",
        "fig1_volume_trajectories.png",
        [
            ("Shared secular decline:", "Raw STEM volume fell -35% to -40%, tracking the 10 year-round indoor controls."),
            ("Unanimous Wave-1 nulls (G=14):", "Volume (p_RI=0.202), 14d Answer Rate (0.384), Novice 90d Retention (0.795), Answerer Gini (0.586), Max k-Core (p_cl=0.605)."),
        ],
        "Walk through Fig 1: raw STEM decline mirrors indoor controls; all aggregate volume/retention/network metrics are null. Timing: 0:55.",
    )

    # Slide 5: Fig 2
    add_figure_slide(
        prs, 5, total,
        "What Changed Instead: Lower-Tail Word Elaboration",
        "fig2_event_studies_2x2.png",
        [
            ("Flat pre-trends:", "Deseasonalized complexity pre-trends p=0.916; sustained post-shock ATT +0.0805."),
            ("Lower-tail peak (G=14):", "Q25 ln(1+words) +0.0957 (p_WCB=0.030, 2s p_RI=0.077); 14-site Top-100 Tag-FE +0.0852 (p_WCB=0.021; pre-AI placebos >=0.586)."),
        ],
        "Highlight Panel B flat pre-trends and lower-tail Q25 / Tag-FE elaboration under G=14 small-cluster inference. Timing: 1:00.",
    )

    # Slide 6: Fig 11
    add_figure_slide(
        prs, 6, total,
        "Breaking the N1=4 Power Ceiling (G=14 -> G=18, 1.30M Posts)",
        "fig11_v4_expanded_panel_power.png",
        [
            ("Clears Webb-6 & exact 43,758 RI:", "Mean ln W +0.0869 (p_RI=0.020), Q25 +0.0976 (p_RI=0.022), Complexity +0.1062 (p_RI=0.023); clean word-length placebos (0.35–0.77)."),
            ("Equal-site Tag-FE (exp18):", "+0.0905 (p_RI=0.0062, placebos >=0.200); holds without stats (p_RI=0.012) or math (p_RI=0.015); Volume/Ans/Ret stay null."),
        ],
        "Present Phase-4 G=18 expansion (1.30M posts) breaking N1=4 power ceiling while preserving volume/answerability/retention nulls. Timing: 1:05.",
    )

    # Slide 7: Construct Validity Table (exp19 Part A)
    s7 = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(s7, "Construct Validity: Pure-Prose Elaboration, Not Code/LaTeX Bloat", 7, total)
    rows_data = [
        ["G=18 Outcome / Subset", "Est.", "p_WCB", "p_RI"],
        ["has_code (all 1.30M)", "+0.39 pp", "0.556", "0.586"],
        ["has_latex (all 1.30M)", "-0.04 pp", "0.983", "0.981"],
        ["Pure-Prose Q25 ln W (431k)", "+0.1147", "0.0048", "0.0086"],
        ["Pure-Prose Q50 ln W", "+0.1044", "--", "0.0094"],
        ["Pure-Prose Mean ln W", "+0.0977", "0.0042", "0.0080"],
        ["Pure-Prose Q90 ln W", "+0.0708", "--", "0.0445"],
        ["Code-Free Mean (1.23M)", "+0.1016", "0.0032", "0.0064"],
        ["Site x Tag FE (+6 ctrls)", "+0.0766", "0.0034", "0.0169"],
    ]
    tbl_shape = s7.shapes.add_table(len(rows_data), 4, Inches(0.55), Inches(1.25), Inches(6.55), Inches(5.35))
    tbl = tbl_shape.table
    col_widths = [Inches(3.25), Inches(1.15), Inches(1.07), Inches(1.08)]
    for ci, w in enumerate(col_widths):
        tbl.columns[ci].width = w
    for ri, row in enumerate(rows_data):
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.text = val
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.RIGHT
            run = p.runs[0]
            run.font.name = "Calibri"
            run.font.size = Pt(14)
            if ri == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = NAVY
                run.font.bold = True
                run.font.color.rgb = WHITE
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = SOFTBG if ri in (3, 8) else WHITE
                run.font.bold = (ri == 3) or (ci in (2, 3) and ri >= 3 and val != "--")
                run.font.color.rgb = DARK

    rh = s7.shapes.add_textbox(Inches(7.40), Inches(1.25), Inches(5.35), Inches(0.45))
    rpr = rh.text_frame.paragraphs[0].add_run()
    rpr.text = "Key Takeaways (exp19 Part A)"
    rpr.font.name = "Calibri"
    rpr.font.size = Pt(19)
    rpr.font.bold = True
    rpr.font.color.rgb = NAVY
    add_bullets(
        s7, 7.40, 1.82, 5.35, 4.8,
        [
            ("Zero code/LaTeX bloat:", "Both indicators are exact nulls across 18 sites."),
            ("Stronger pure-prose floor:", "Q25 (+0.1147) > Q50 > Mean > Q90; placebos null (>=0.398)."),
            ("78.0% retained:", "Equal-site Site x Tag FE holds after 6 covariates (incl. pre-AI trending n_tags)."),
            ("Honest boundary:", "Bounded as surface prose elaboration pending human gold coding."),
        ],
        font_size=16,
    )
    add_note(s7, "Walk through exp19 construct-validity table ruling out code/LaTeX bloat on 431k pure-prose posts. Timing: 0:55.")

    # Slide 8: Fig 8
    add_figure_slide(
        prs, 8, total,
        "Falsification Catches: Separating AI Shocks from User Aging",
        "fig8_v3_mechanism_quantiles_and_mediation.png",
        [
            ("Three placebo catches:", "Pre-AI aging refutes within-user length ratchet (+0.0857 pre vs +0.0006 post); pre-AI User+YM FE shows -5.30 pp answerability drift (vs -6.36 post); G=18 sym-15m Kitagawa fails (p_RI=0.011)."),
            ("Clean sign reversal:", "Within-user homework exit flips +0.27 -> -1.38 pp (sym-15m; stats-excl -1.94 pp, p_WCB=0.009; full-window 7 HW-tagged STEM sites -1.52 pp, p_WCB=0.048)."),
        ],
        "Explain our three symmetric-15m pre-AI falsification catches and the clean homework-intent exit sign reversal. Timing: 1:05.",
    )

    # Slide 9: Fig 4
    add_figure_slide(
        prs, 9, total,
        "Discipline Divergence: Proof Fields vs. Coursework Pulses",
        "fig4_discipline_heterogeneity.png",
        [
            ("Complexity leaders:", "physics (+0.139, CT 1/10), stats (+0.132, 1/10), cs (+0.082, 3/10) vs flat chemistry (-0.008)."),
            ("Spring DDD & chemistry shift:", "Strike-free Mar–Apr drops in chemistry (-0.219) & cs (-0.134; p_cl<=0.026, p_CT & pooled null); chem ranks 0/10 CT on closures (-4.45 pp) & downvotes (+9.21 pp)."),
        ],
        "Highlight disciplinary divergence in complexity, spring pulses, and chemistry's moderation shift. Timing: 0:55.",
    )

    # Slide 10: Fig 6
    add_figure_slide(
        prs, 10, total,
        "Supply Resilience & The Frozen-TF-IDF OOV Novelty Trap",
        "fig6_v2_supply_governance_and_oov_audit.png",
        [
            ("Resilient experts (589,201 answers):", "Veteran 90d retention (+0.99 pp, p_cl=0.674, SDID 0.555), latency (p_cl=0.636), & answer downvotes (-0.02 pp, p_cl=0.964) stay flat."),
            ("OOV false-positive trap:", "Frozen pre-Dec 2022 TF-IDF fabricates +0.00585 TWFE (p_cl=0.007) -> zero-OOV HashingVectorizer flips TWFE to -0.00383 (p_cl=0.233) & Tag-FE to -0.00053 (p=0.641)."),
        ],
        "Present supply-side expert resilience and expose the frozen-TF-IDF OOV novelty artifact. Timing: 1:00.",
    )

    # Slide 11: Fig 7
    add_figure_slide(
        prs, 11, total,
        "Operational Audit: Calibration Drift Without Rank-Order Loss",
        "fig7_v2_concept_drift_and_recalibration.png",
        [
            ("Stable rank order (N=276,623, 4 models):", "answered_14d ROC-AUC never degrades vs controls (dAUC_DiD +0.001 to +0.015, all p>0.10)."),
            ("Operational ECE hazard:", "High-volume STEM base-rate drops drive +4.76 pp pooled dECE (2.76% -> 10.62%; equal-site G=14 p_RI=0.152; G=18 +4.04 pp, 2s p_RI=0.0538)."),
        ],
        "Contrast stable ROC-AUC with sharp pooled STEM ECE surge and reconcile pooled vs equal-site inference. Timing: 0:55.",
    )

    # Slide 12: Fig 9
    add_figure_slide(
        prs, 12, total,
        "Delay-Aware Online Recalibration & Learner Fairness",
        "fig9_v3_online_recalibration_and_fairness.png",
        [
            ("14-day label embargo (n=44,230):", "Quarterly 24m full retraining (M6) lags at 8.92% ECE through the 2023 strike."),
            ("Zero-retraining recovery & equity:", "Global Platt M3 (1.59%, 78 ms) & per-site EWMA M5 (2.27%, 148 ms) beat M0/M6 in 13/15 mos (p_HAC<=0.0087); M5 cuts novice ECE 11.89% -> 3.60%."),
        ],
        "Show how strictly 14d-embargoed zero-retraining M3/M5 beat static & quarterly retraining and slash first-time asker overconfidence. Timing: 1:05.",
    )

    # Slide 13: Fig 10
    add_figure_slide(
        prs, 13, total,
        "Ablations & Scaling to All 8 STEM Sites (exp14, exp19)",
        "fig10_v3b_recal_ablations_and_missing95.png",
        [
            ("4-STEM ablations:", "M4/M5 & hybrid M8 (1.43% ECE) beat monthly 6m M7 on monthly Brier (p_HAC=0.00019–0.021; ECE parity); closed_14d ECE cut up to 86.6% (TF-IDF)."),
            ("All 8 Phase-4 STEM sites (n=171,263, 1m embargo):", "M7 overfits smaller sites (7.07% macro ECE: bio 13.5%, astro 10.8%); M4 (3.15%, 8/8 sites) & M5 (3.54%, 8/8 Brier, 7/8 ECE) beat M7 on ECE, Brier, & AUC (p_HAC<0.0001)."),
        ],
        "Highlight monthly 6m retraining overfitting on smaller STEM sites vs zero-retraining M4 winning 8/8 sites. Timing: 1:00.",
    )

    # Slide 14: Fig 12 (Full 17-site 2018-2026 panel)
    add_figure_slide(
        prs, 14, total,
        "Extended 2024–2026: Full 17-Site Contraction & Late Decoupling",
        "fig12_v5_expanded_2026_panel.png",
        [
            ("All 17 sites (G=14, 1,498 site-mos):", "Platform-wide drop (-66.3% to -93.4%); Wave 2a null (p_WCB=0.751) -> 2026 decoupling (-0.4532, p_WCB=0.043, 2s p_RI=0.081; 210-combo Alg-4 SDID -0.5718, p_exact=0.014)."),
            ("Unified-WORD_RE 2025–2026 (n=1,000, 5 sites):", "STEM elaboration stays elevated (+0.1115 winsorized DiD vs 2025–26 controls)."),
        ],
        "Present full 17-site 2018–2026 contraction, Wave 2a stability, 2026 decoupling (Alg-4 SDID p_exact=0.014), and persistent elaboration. Timing: 0:50.",
    )

    # Slide 15: Limitations & Open Tooling
    add_two_col_slide(
        prs, 15, total,
        "Scope Boundaries & Ongoing Open-Science Tooling",
        "Explicit Scope Boundaries",
        [
            ("Public STEM Proxy:", "No verified student enrollment metadata (stats-excl & HW-only bounds reported)."),
            ("Prose != Verified Difficulty:", "Code/LaTeX bloat ruled out, but human-coded cognitive tier remains pending."),
            ("Pre-AI Secular Trends:", "COVID-19 volume spike, organic aging drift, & fixed N0=10 Alg-4 limit (45 draws at G=18)."),
        ],
        "Ready-to-Run Community Artifacts",
        [
            ("Frozen Benchmark:", "23 files SHA-256 locked (MANIFEST.sha256) + 26-run ledger.jsonl."),
            ("Double-Blind Gold Workbench:", "Offline HTML annotator + stratified IPW-PPI++ / Cohen's kappa CLI."),
            ("Full 17-Site 2026 API Panel:", "All 799/799 monthly counts archived with seam-continuity & Roomba bounds."),
        ],
        "State explicit scope boundaries and ship-ready open-science tooling. Timing: 0:50.",
    )

    # Slide 16: Takeaways & Q&A
    s16 = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(s16, "Takeaways & Questions", 16, total)
    card = s16.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.65), Inches(1.25), Inches(12.03), Inches(3.75))
    card.fill.solid()
    card.fill.fore_color.rgb = SOFTBG
    card.line.color.rgb = RULE

    th = s16.shapes.add_textbox(Inches(0.95), Inches(1.45), Inches(11.4), Inches(0.45))
    tr = th.text_frame.paragraphs[0].add_run()
    tr.text = "Three Core Takeaways"
    tr.font.name = "Calibri"
    tr.font.size = Pt(20)
    tr.font.bold = True
    tr.font.color.rgb = NAVY

    add_bullets(
        s16, 0.95, 2.02, 11.4, 2.8,
        [
            ("1. Floor-Filtered Prose, Not Wave-1 Collapse:", "Zero differential volume or veteran exodus, alongside robust pure-prose lower-tail elaboration (G=18 Q25 p_RI=0.0086) and homework-intent exit."),
            ("2. Falsification Guards Matter:", "Pre-AI aging placebos and zero-OOV audits prevent false within-user ratchets and artificial lexical novelty spikes."),
            ("3. Recalibrate, Don't Over-Retrain:", "Zero-retraining per-site Platt (M4, 3.15% macro ECE) beats periodic retraining across 8/8 STEM sites (vs 7.07% M7); O(1) EWMA (M5, 3.54%, 8/8 Brier, 7/8 ECE) cuts novice ECE by 69.7%."),
        ],
        font_size=16,
    )

    qa = s16.shapes.add_textbox(Inches(1.0), Inches(5.30), Inches(11.33), Inches(1.4))
    qtf = qa.text_frame
    qtf.word_wrap = True
    qp1 = qtf.paragraphs[0]
    qp1.alignment = PP_ALIGN.CENTER
    qr1 = qp1.add_run()
    qr1.text = "Thank You — Questions?"
    qr1.font.name = "Calibri"
    qr1.font.size = Pt(28)
    qr1.font.bold = True
    qr1.font.color.rgb = NAVY

    qp2 = qtf.add_paragraph()
    qp2.alignment = PP_ALIGN.CENTER
    qp2.space_before = Pt(8)
    qr2 = qp2.add_run()
    qr2.text = "Reproducibility: MANIFEST.sha256 (23/23 frozen)  •  17 Archives + G=18 (1.30M Posts)  •  26-Run Execution Ledger"
    qr2.font.name = "Calibri"
    qr2.font.size = Pt(13)
    qr2.font.color.rgb = MUTED
    add_note(s16, "Deliver three concise takeaways, cite reproducibility receipt, and open for Q&A. Timing: 0:45.")

    prs.save(str(OUT_PATH))
    print(f"[OK] Saved {OUT_PATH} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
