# Full Oral Talk Script

**Title**: *Floor-Filtered Elaboration and Operational Calibration Drift: Multi-Platform Evidence from Public STEM Q&A Communities (2018–2026)*  
**Talk Type**: Oral Presentation (`15 min`, `16 slides`, planned runtime `14:35`)  
**Style**: Generic Academic (`16:9` Widescreen, Blind-Review Safe)

---

## Slide 1: Title [0:00 – 0:20]
*[Wait for chair introduction.]*

"Thank you for the introduction. Today I will present our study on floor-filtered question elaboration and operational calibration drift across public STEM Q&A communities from 2018 through 2026."

---

## Slide 2: Beyond Stack Overflow: What Really Shifted in STEM Q&A? [0:20 – 1:15]
"When ChatGPT launched on November 30, 2022, two headline findings quickly shaped public debate. On the platform side, Stack Overflow saw roughly a 25 percent drop in posting volume within six months. On the educational side, a randomized math field experiment by Bastani and colleagues showed that unfettered GPT access lifted practice performance by 48 percent but cut subsequent unaided exam scores by 17 percent.

Yet Stack Overflow is dominated by professional software developers debugging APIs. Much less is known about public STEM Q&A ecosystems—where university students, researchers, and technical practitioners ask physics, computer science, statistics, chemistry, and math questions. We ask four concrete, falsifiable questions: Did posting volume collapse or did the question floor shift upward? Did veteran STEM experts leave? Which longitudinal patterns actually survive pre-AI placebos? And what happens operationally to deployed triage models?"

→ *Transition*: "Before showing any empirical results, let me highlight the four observational traps our data pipeline was built to eliminate."

---

## Slide 3: Zero-Leakage Multi-Platform Benchmark (2008–2026) [1:15 – 2:15]
"We construct a three-layer benchmark. Our frozen core spans 17 official Archive.org Stack Exchange dumps locked by SHA-256—23 files that were never modified after benchmark lock. Across all 17 sites, we stream-parsed 836,235 historical questions from site inception through March 2024 and 589,201 panel answers.

Four anti-bias guards are built in from day one. First, we never use 2024 reputation snapshots to identify novices; instead, we record every user's true first-ever question from site inception. Second, we enforce dual right-censoring cutoffs so 14-day answerability and 90-day novice retention have zero truncation bias. Third, we compare STEM against 10 year-round indoor non-code control sites—such as cooking, chess, music, and boardgames—avoiding outdoor hobby sites whose summer peaks run opposite to academic semesters. Fourth, in an isolated Phase-4 directory, we later add mathematics, electronics, biology, and astronomy to reach 1.30 million posts across 18 communities, alongside a 2023-to-2026 REST API extension."

→ *Transition*: "Let us start with Wave 1 aggregate volume and community health."

---

## Slide 4: Wave 1 (2022–2024): No Differential Volume Collapse [2:15 – 3:10]
"Figure 1 plots normalized monthly question volume across our primary STEM sites and 10 indoor controls. In raw terms, STEM posting clearly declined 35 to 40 percent after ChatGPT. However, the 10 indoor non-code controls experienced a very similar multi-year secular decline across 2018 to 2024.

As a result, across full-rank TWFE, exact Fisher randomization, Webb-6 wild cluster bootstrap, and corrected Algorithm-4 Synthetic DiD, aggregate volume, 14-day answer rate, 90-day novice retention, answerer Gini, and maximum k-core are all unanimous Wave-1 nulls. In short, public STEM Q&A did not experience an immediate Stack-Overflow-style differential collapse during Wave 1."

→ *Transition*: "So if aggregate volume did not differentially collapse, what actually changed?"

---

## Slide 5: What Changed Instead: Lower-Tail Word Elaboration [3:10 – 4:10]
"Look at Panel B of Figure 2, which plots pre-period deseasonalized monthly event-study estimates. Pre-trends across the 12 months before ChatGPT are flat with p equals 0.916, followed by a sustained upward step averaging +0.0805, while volume, novice posting, and Gini remain centered near zero.

Under strict small-cluster inference at G equals 14, composite structural complexity is directionally positive but borderline at exact randomization p equals 0.098. Pure word-length elaboration is sharper and peaks at the lower quartile: Q25 log-words rises +0.0957 with Webb-6 p equals 0.030, and full-rank 14-site Top-100 Tag-FE yields +0.0852 with Webb-6 p equals 0.021 and cleanly null pre-AI placebos."

→ *Transition*: "Still, with only four treated sites in our frozen benchmark, exact two-sided randomization remained at 0.077. Was that a fragile signal, or simply an N1=4 power ceiling?"

---

## Slide 6: Breaking the N1=4 Power Ceiling (G=14 -> G=18, 1.30M Posts) [4:10 – 5:15]
"To test that directly without altering our frozen benchmark, we stream-parsed four additional public STEM sites—math, electronics, biology, and astronomy—verified to 1e-6 parser parity against frozen CS, and evaluated a five-tier nested expansion against the exact same 10 locked indoor controls.

At G equals 18 and 1.30 million posts, all four equal-site monthly elaboration outcomes clear both Webb-6 and exact 43,758-permutation two-sided Fisher randomization simultaneously: mean log-words (+0.0869, p_RI = 0.020), Q25 (+0.0976, p_RI = 0.022), Q25 struct-index (+0.1030, p_RI = 0.025), and composite complexity (+0.1062, p_RI = 0.023), with clean word-length pre-AI placebos. Because math accounts for 65 percent of treated posts, post-weighted Tag-FE is sensitive to math; switching to equal-site-weighted Top-100 Tag-FE resolves that distortion completely, clearing all five tiers down to +0.0905 (p_RI = 0.0062), even excluding stats or math, while volume, answer rate, and retention remain unanimously null."

→ *Transition*: "A sharp reviewer immediately asks: is word-length growth genuine natural-language elaboration, or just pasted code blocks and LaTeX equations?"

---

## Slide 7: Construct Validity: Pure-Prose Elaboration, Not Code/LaTeX Bloat [5:15 – 6:10]
"Experiment 19 answers that construct-validity question directly across all 1.30 million posts. First, neither code-block presence (+0.39 pp, p_RI = 0.586) nor LaTeX presence (-0.04 pp, p_RI = 0.981) shifted across the 18 communities.

Second, restricting strictly to the 431,140 pure-prose questions that contain zero code blocks and zero LaTeX produces an even stronger floor-filtered gradient: Q25 rises +0.1147 (p_RI = 0.0086), exceeding median Q50 (+0.1044), mean (+0.0977), and upper-tail Q90 (+0.0708), with clean pre-AI placebos. Third, inside equal-site Site-by-Tag fixed effects, 78.0 percent of the shift persists (+0.0766, p_RI = 0.0169) after controlling for six structural and intent covariates—including tag counts, which we found were already trending upward pre-AI. We still bound this honestly as surface prose elaboration rather than human-verified cognitive difficulty."

→ *Transition*: "Just as important as what survived falsification is what our pre-AI placebos caught and refuted."

---

## Slide 8: Falsification Catches: Separating AI Shocks from User Aging [6:10 – 7:15]
"Running strictly pre-ChatGPT symmetric 15-month placebos uncovered three critical caveats that would mislead a naive study. First, raw full-window within-user length initially appeared to jump +0.0840, but the pre-AI aging placebo proved continuing STEM askers organically lengthened posts at +0.0857 before ChatGPT versus +0.0006 post-ChatGPT—refuting a within-user length ratchet.

Second, exact User+YM fixed-effect regressions on 14-day answerability already showed a -5.30 percentage point drop pre-AI versus -6.36 post-AI, so we explicitly refrain from labeling the 89 percent unexplained mediation residual as pure AI-induced difficulty. Third, expanding Kitagawa cohort turnover to G equals 18 revealed a significant pre-AI symmetric-15m placebo at p_RI equals 0.011, bounding full-window Kitagawa as cumulative secular cohort lengthening.

By contrast, within-user homework-intent exit exhibits a clean sign reversal: +0.27 pp pre-AI flipping to -1.38 pp post-AI, strengthening to -1.94 pp without stats (p_WCB = 0.009) and -1.52 pp across all seven homework-tagged STEM sites (p_WCB = 0.048)."

→ *Transition*: "Let us also look beneath pooled averages at cross-discipline heterogeneity."

---

## Slide 9: Discipline Divergence: Proof Fields vs. Coursework Pulses [7:15 – 8:10]
"Figure 4 shows striking discipline divergence across our four primary STEM sites. Physics (+0.139), statistics (+0.132), and computer science (+0.082) drove Wave-1 complexity shifts, whereas chemistry stayed flat (-0.008). Yet in a genuinely strike-free March-to-April spring coursework triple-difference, chemistry (-0.219) and CS (-0.134) saw the sharpest drops while physics stayed flat.

Our governance audit explains chemistry's outlier profile: under exact Conley-Taber randomization across all 11 communities, chemistry ranked 0 out of 10 most extreme on both off-topic closures (-4.45 pp) and question downvotes (+9.21 pp), indicating a community moderation shift from formal closing toward downvoting."

→ *Transition*: "Did these shifts drive away domain experts on the supply side?"

---

## Slide 10: Supply Resilience & The Frozen-TF-IDF OOV Novelty Trap [8:10 – 9:10]
"Auditing all 589,201 panel answers across 17 sites confirms supply-side resilience. Core veteran expert 90-day retention (+0.99 pp, p_cl = 0.674, SDID p_exact = 0.555), first-answer latency, and 14-day answer downvotes all remained completely stable during Wave 1, and explicit AI mentions in question comments spiked only during the May–August 2023 strike before returning to zero.

Panel A highlights a methodological warning for NLP researchers. When we initially measured rolling 18-month Archive Nearest-Neighbor novelty using TF-IDF frozen before December 2022, it produced an apparently significant +0.00585 STEM TWFE novelty surge. Inspecting per-site trajectories revealed the bug: new post-2022 proper nouns in hobby controls fell out of vocabulary, artificially shrinking control distances. Switching to a zero-OOV HashingVectorizer flips TWFE to -0.00383 (p_cl = 0.233) and drives topic- and length-controlled Tag-FE novelty precisely to zero (-0.00053, p = 0.641), matching our null silver-rubric Bloom PPI++ check."

→ *Transition*: "Now let us turn to our fourth pillar: operational triage modeling."

---

## Slide 11: Operational Audit: Calibration Drift Without Rank-Order Loss [9:10 – 10:05]
"Many Q&A platforms deploy automated triage models to predict which questions will go unanswered within 14 days. We built a strict chronological benchmark over 276,623 questions spanning four model families—logistic regression, structural HistGBDT, HistGBDT with Archive-NN novelty, and lexical TF-IDF.

Across every model family, rank-order discrimination—ROC-AUC—did not degrade relative to controls. However, falling base answer rates on high-volume physics (-8.3 pp) and statistics (-10.1 pp) caused static pre-AI classifiers to systematically over-predict answerability, pushing pooled STEM calibration error from 2.76 percent to 10.62 percent (+4.76 pp DiD). Reconciling pooled versus equal-site inference shows equal-site drift is +4.90 pp at G=14 (p_RI = 0.152) and +4.04 pp borderline at G=18 (two-sided p_RI = 0.0538, one-sided 0.0265)—meaning calibration drift is a concrete question-weighted operational hazard on major STEM sites."

→ *Transition*: "How should engineers remediate calibration drift when 14-day answer labels arrive with a mandatory two-week delay?"

---

## Slide 12: Delay-Aware Online Recalibration & Learner Fairness [10:05 – 11:10]
"In production, you cannot leak unmatured labels. We enforce an exact 14-day label maturation embargo across all 15 post-ChatGPT months and evaluate pairs using 15-month Newey-West HAC tests rather than anti-conservative question-level bootstraps.

Standard quarterly 24-month tree retraining (M6) still suffers 8.92 percent ECE because long historical windows lag abrupt base-rate drops. Freezing tree weights and updating a tiny 78-millisecond Platt head (M3, 1.59 percent) or an O(1) per-site EWMA prior tracker (M5, 2.27 percent) beats static and quarterly retraining in 13 of 15 months (p_HAC <= 0.0087). Equally important is learner equity: static overconfidence hits first-time askers 2.56 percentage points harder than veterans (11.89 percent vs. 9.33 percent), and per-site EWMA slashes novice overconfidence by 69.7 percent down to 3.60 percent."

→ *Transition*: "What if an engineering team instead retrains the full GBDT every single month on a short six-month window?"

---

## Slide 13: Ablations & Scaling to All 8 STEM Sites (exp14, exp19) [11:10 – 12:10]
"We tested that fair baseline—M7, monthly six-month retraining—across both our primary 4-site panel and all 8 Phase-4 STEM communities. On the primary 4 sites, zero-retraining M4 and M5 significantly beat monthly retraining on monthly Brier score (p_HAC = 0.006 to 0.021), hybrid quarterly-plus-EWMA M8 achieves the lowest pooled ECE at 1.43 percent, and per-site Platt generalizes across all four architectures and to 14-day closures (cutting ECE up to 86.6 percent).

Scaling to all 8 STEM sites (171,263 post-AI test posts under a strict 1-month embargo) reveals why short-window retraining fails in multi-community deployments: six-month retraining overfits smaller sites like biology (13.46 percent ECE) and astronomy (10.75 percent), averaging 7.07 percent macro ECE. Zero-retraining per-site Platt M4 averages 3.15 percent macro ECE and beats both quarterly and monthly retraining across all 8 of 8 STEM sites on ECE and Brier, while M4 and M5 decisively beat M7 across macro ECE, Brier, and AUC at p_HAC below 0.0001."

→ *Transition*: "Finally, what happened as reasoning and multimodal models arrived in 2024 through 2026?"

---

## Slide 14: Extended 2024–2026: Full 17-Site Contraction & Late Decoupling [12:10 – 13:00]
"Extending all 17 communities through November 2026 via Stack Exchange API v2.3—799 monthly API cells stitched onto our archive panel for 1,498 main site-months plus three companion educator communities—reveals steep platform-wide absolute contraction across every site, from -66.3 percent on matheducators and -70.6 percent on movies to -92.4 percent on CS and -93.4 percent on pets. Crucially, STEM tracked the 10 indoor controls closely through late 2025 (Wave 2a +0.0513, Webb-6 p = 0.751) before decoupling sharply in 2026: full-rank TWFE reaches -0.4532 (Webb-6 p = 0.043, two-sided RI p = 0.081) and exact 210-combo Algorithm-4 SDID reaches -0.5718 (p_exact = 0.014).

At the same time, scoring 1,000 recent 2025–2026 question bodies across five sites with the exact same WORD_RE tokenizer confirms that STEM elaboration remained persistently elevated at +0.1115 winsorized DiD."

→ *Transition*: "Let me close by stating our explicit boundaries and open-science artifacts."

---

## Slide 15: Scope Boundaries & Ongoing Open-Science Tooling [13:00 – 13:50]
"We highlight three clear limitations. First, Stack Exchange lacks verified student enrollment metadata, so we scope our claims to public STEM Q&A ecosystems and report stats-excluded and homework-only sensitivity bounds. Second, while we ruled out code and LaTeX bloat, prose length is not yet human-verified cognitive difficulty. Third, COVID-19 volume spikes, organic user aging, and fixed control counts bound certain causal tests.

To enable direct verification and continuation, we release our SHA-256 frozen benchmark, a 26-run execution ledger, an offline double-blind HTML annotation workbench with hardened IPW-PPI++ scoring, and a quota-safe API collector expanding 2024–2026 coverage toward all 17 sites."

→ *Transition*: "To wrap up, here are three takeaways to remember."

---

## Slide 16: Takeaways & Questions [13:50 – 14:35]
"First, during Wave 1, public STEM Q&A saw floor-filtered natural-language elaboration and within-user homework-intent exit—not a differential volume collapse or veteran-expert exodus. Second, pre-AI aging placebos and zero-OOV audits are essential guardrails against spurious longitudinal narratives. Third, for operational triage pipelines, lightweight delay-aware online recalibration outperforms periodic full retraining across all eight STEM communities while dramatically improving calibration fairness for first-time askers.

Thank you for your attention—I am happy to take your questions."

---

## Time Budget Summary

| Slide | Topic | Duration | Cumulative |
|:-----:|-------|:--------:|:----------:|
| 1 | Title | 0:20 | 0:20 |
| 2 | Motivation & Hook | 0:55 | 1:15 |
| 3 | Zero-Leakage Data & Design | 1:00 | 2:15 |
| 4 | Wave 1 Volume Nulls | 0:55 | 3:10 |
| 5 | Floor-Filtered Elaboration (G=14) | 1:00 | 4:10 |
| 6 | Breaking N1=4 Ceiling (G=18) | 1:05 | 5:15 |
| 7 | Construct Validity (Pure Prose) | 0:55 | 6:10 |
| 8 | Falsification Catches & Aging Placebos | 1:05 | 7:15 |
| 9 | Discipline Divergence | 0:55 | 8:10 |
| 10 | Supply Resilience & OOV Trap | 1:00 | 9:10 |
| 11 | Operational Calibration Drift | 0:55 | 10:05 |
| 12 | Delay-Aware Online Recalibration | 1:05 | 11:10 |
| 13 | Ablations & 8-STEM Generalization | 1:00 | 12:10 |
| 14 | Extended 2024–2026 Trajectory | 0:50 | 13:00 |
| 15 | Scope Boundaries & Open Tooling | 0:50 | 13:50 |
| 16 | Takeaways & Q&A | 0:45 | 14:35 |

**Total**: `14:35` (Target: `15:00`, leaving 25s pacing cushion)

---

## Anticipated Q&A

### Q1: Why wasn't `math.stackexchange.com` inside the original frozen `G=14` benchmark?
**A**: Our initial frozen benchmark was sized under a 2.9 GB Archive.org download budget covering four coursework-rich STEM sites (`cs`, `physics`, `stats`, `chemistry`), 10 indoor controls, and 3 educator companions. To test whether borderline $G=14$ randomization $p$-values ($0.077$–$0.098$) reflected an $N_1=4$ power ceiling without mutating `MANIFEST.sha256`, Phase 4 stream-parsed `math` ($777{,}050$ panel posts), `electronics`, `biology`, and `astronomy` into isolated `data/processed_v4/`. Because `math` represents $65.3\%$ of treated posts, we explicitly report all five nested tiers (`+math`, non-`math`, full $G=18$, No-`stats`) and equal-site Tag-FE (`exp18`, $p_{\text{RI}}=0.0062$) so no single site drives the result.

### Q2: Could longer posts simply be users copy-pasting verbose AI output instead of genuinely harder questions?
**A**: Great question. `exp19` rules out pasted code blocks (`has_code` $p_{\text{RI}}=0.586$) and LaTeX formula bloat (`has_latex` $p_{\text{RI}}=0.981$), and shows that pure-prose questions lacking code or LaTeX ($N=431{,}140$) have an even stronger lower-tail shift ($Q_{25} +0.1147, p_{\text{RI}}=0.0086$). However, prose length still cannot by itself separate deeper cognitive difficulty from verbose AI-assisted phrasing—which is exactly why we bound our claim to *floor-filtered prose elaboration*, report null zero-OOV novelty and null silver Bloom PPI++, and ship our offline double-blind human annotation workbench (`tools/bloom_annotation_workbench.html`) with hardened IPW-PPI++ evaluation.

### Q3: Isn't online Platt scaling / EWMA just textbook prior-shift correction? What is the engineering insight?
**A**: Yes—we explicitly state in Section 8 that we do not claim algorithmic novelty, and `exp16` shows 1-param global prior shift (`M2`) matches 2-param global Platt (`M3`, $p_{\text{HAC}}=0.992$) on pooled monthly ECE. The operational insight is threefold: (1) standard periodic retraining (`M6` quarterly 24m) fails badly under structural shocks ($8.92\%$ ECE), and aggressive short-window retraining (`M7` monthly 6m) severely overfits smaller communities (`biology` $13.5\%$, `astronomy` $10.8\%$, $7.07\%$ macro ECE), whereas zero-retraining per-site Platt (`M4`, $3.15\%$) beats both across **8/8** STEM sites ($p_{\text{HAC}}<0.0001$); (2) on high-dimensional lexical TF-IDF logits, 2-param `M4` ($1.80\%$) beats 1-param `M5` ($4.13\%$) by also recalibrating logit slope; and (3) per-site recalibration specifically resolves cross-community and novice-asker fairness gaps (`11.89% -> 3.60%`).

### Q4: Why did you demote full-window Kitagawa cohort turnover after Phase 4?
**A**: At $G=14$, full-window Kitagawa non-continuing turnover passed exact RI ($p_{\text{RI}}=0.025$) and its symmetric 15-month pre-AI placebo was non-significant ($p_{\text{RI}}=0.110$). When we ran the identical symmetric 15-month pre-AI placebo at $G=18$, however, pre-AI cohort lengthening turned statistically significant ($+0.0549$ STEM vs. $+0.0124$ controls, $p_{\text{RI}}=0.0112$) and exceeded the post-AI symmetric-15m STEM shift ($+0.0352$), with 6 of 8 STEM sites negative in Real-minus-Placebo DDD. Following strict falsification discipline, we immediately demoted full-window Kitagawa from a causal AI acceleration claim to cumulative 2018–2024 secular cohort lengthening.
