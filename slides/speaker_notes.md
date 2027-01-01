# Speaker Notes (16 Slides — 15-Minute Oral Presentation)

## Slide 1: Title [0:00 – 0:20]
"Thank you for the introduction. Today I will present our multi-platform empirical and operational audit of public STEM Q&A communities across 2018 through 2026."
- [Time: 0:20]

## Slide 2: Beyond Stack Overflow: What Really Shifted in STEM Q&A? [0:20 – 1:15]
"Everyone saw Stack Overflow drop roughly 25 percent right after ChatGPT, and controlled math RCTs showed unfettered GPT access boosts practice performance by 48 percent while cutting subsequent unaided exam scores by 17 percent. Yet Stack Overflow represents professional programmers. We ask what happened across public STEM Q&A communities—spanning university learners, researchers, and practitioners—across demand, supply, governance, and deployed triage models."
- → Transition: "Before showing any numbers, let me show the four classic observational traps our benchmark was designed to eliminate."
- [Time: 0:55]

## Slide 3: Zero-Leakage Multi-Platform Benchmark (2008–2026) [1:15 – 2:15]
"We stream-parsed 17 Archive.org Stack Exchange communities from full site inception—836,235 historical questions and 589,201 answers—locking 23 raw and evaluation files under SHA-256. Four guards are critical: we identify novices strictly from first-ever post timestamps rather than 2024 reputation snapshots; we enforce dual right-censoring cutoffs; we pair STEM with 10 year-round indoor non-code controls to avoid summer-peak outdoor bias; and in an isolated Phase-4 expansion we add math, electronics, biology, and astronomy to reach 1.30 million posts across 18 sites."
- → Transition: "Let us start with the first big surprise: Wave 1 aggregate volume."
- [Time: 1:00]

## Slide 4: Wave 1 (2022–2024): No Differential Volume Collapse [2:15 – 3:10]
"Figure 1 tracks normalized monthly volume across STEM and our 10 indoor controls. Raw STEM posting did drop 35 to 40 percent after November 2022, but the indoor hobby controls followed a nearly identical secular decline. Across TWFE, exact Fisher randomization, Webb-6 wild cluster bootstrap, and corrected Algorithm-4 SDID, aggregate volume, 14-day answer rate, 90-day novice retention, and bipartite network metrics are unanimous Wave-1 nulls."
- → Transition: "If aggregate volume did not differentially collapse, what actually changed?"
- [Time: 0:55]

## Slide 5: What Changed Instead: Lower-Tail Word Elaboration [3:10 – 4:10]
"Panel B of Figure 2 shows the deseasonalized complexity event study: pre-trends are completely flat with p equals 0.916, followed by a sustained upward step of +0.0805. At G equals 14, aggregate composite complexity is borderline under exact randomization (p_RI = 0.098), whereas pure word-length elaboration peaks in the lower quartile—Q25 rises +0.0957 with Webb-6 p equals 0.030—and holds within 10,209 Top-100 Tag-by-Site-by-Month cells with cleanly null pre-AI placebos."
- → Transition: "Was that borderline 0.077 two-sided randomization p-value a fragile effect, or simply an N1=4 small-cluster power ceiling?"
- [Time: 1:00]

## Slide 6: Breaking the N1=4 Power Ceiling (G=14 -> G=18, 1.30M Posts) [4:10 – 5:15]
"Without modifying a single byte of our frozen benchmark, we expanded the treated panel from 4 to 8 STEM sites against the exact same 10 locked controls—1.30 million posts total. At G equals 18, all four equal-site monthly elaboration outcomes clear both Webb-6 and exact 43,758-permutation Fisher randomization below 0.025. Equal-site Top-100 Tag-FE eliminates math's 65 percent post-weight dominance and clears all five tiers down to p_RI equals 0.0062 with clean pre-AI placebos, even when excluding stats or math, while volume, answer rate, and retention stay unanimously null."
- → Transition: "A natural objection is construct validity: are longer posts just pasted code or LaTeX bloat?"
- [Time: 1:05]

## Slide 7: Construct Validity: Pure-Prose Elaboration, Not Code/LaTeX Bloat [5:15 – 6:10]
"Experiment 19 tests that directly across all 1.30 million posts. Both code-block presence and LaTeX presence are exact nulls across 18 sites. Restricting strictly to the 431,140 pure-prose questions with neither code nor LaTeX yields an even sharper floor-filtered gradient: Q25 jumps +0.1147 with exact p_RI equals 0.0086, tapering monotonically to Q90 at +0.0708. After adjusting for six structural and intent covariates—including pre-AI trending tag counts—78 percent of equal-site Tag-FE elaboration persists."
- → Transition: "Now let me show why strict pre-AI falsification is essential: three things that looked significant at first glance did not survive aging placebos."
- [Time: 0:55]

## Slide 8: Falsification Catches: Separating AI Shocks from User Aging [6:10 – 7:15]
"Running symmetric 15-month pre-AI placebos caught three critical traps. First, continuing STEM users organically lengthened their posts before ChatGPT (+0.0857 pre vs. +0.0006 post), refuting a within-user length ratchet. Second, User+YM FE answerability already drifted -5.30 percentage points pre-AI versus -6.36 post-AI, so we reframe the 89 percent mediation residual conservatively rather than claiming pure AI difficulty. Third, at G=18, symmetric-15m pre-AI Kitagawa turnover fails at p_RI equals 0.011. The one within-user shift with clean sign reversal is homework-intent exit: +0.27 pp pre-AI flipping to -1.38 pp post-AI, strengthening to -1.94 pp without stats and -1.52 pp across all seven homework-tagged STEM sites."
- → Transition: "Do all STEM disciplines follow the same trajectory?"
- [Time: 1:05]

## Slide 9: Discipline Divergence: Proof Fields vs. Coursework Pulses [7:15 – 8:10]
"No—pooling disciplines masks sharp divergence. Physics, statistics, and computer science led Wave-1 complexity gains, whereas chemistry stayed flat overall while recording the steepest strike-free March-to-April spring drop at -0.219. Exact Conley-Taber governance audits explain chemistry's anomaly: it ranked 0 out of 10 most extreme on both off-topic closures (-4.45 pp) and question downvotes (+9.21 pp), reflecting a moderation shift from formal closing toward downvoting."
- → Transition: "Did longer, more elaborate queries drive away veteran domain experts?"
- [Time: 0:55]

## Slide 10: Supply Resilience & The Frozen-TF-IDF OOV Novelty Trap [8:10 – 9:10]
"Across 589,201 panel answers, the supply side stayed remarkably resilient: veteran expert 90-day retention (+0.99 pp, p_cl = 0.674, SDID p_exact = 0.555), first-answer latency, and answer downvotes all stayed flat, and AI comment mentions spiked only during the May–August 2023 moderator strike before returning to zero. Panel A also exposes an important NLP trap: frozen pre-Dec 2022 TF-IDF fabricated a +0.00585 TWFE novelty DiD purely because post-2022 proper nouns in hobby controls fell out of vocabulary. Under a zero-OOV HashingVectorizer, TWFE flips to -0.00383 and topic- and length-controlled Tag-FE novelty is precisely zero (-0.00053, p = 0.641)."
- → Transition: "Turning from community dynamics to engineering operations: what happened to deployed triage classifiers?"
- [Time: 1:00]

## Slide 11: Operational Audit: Calibration Drift Without Rank-Order Loss [9:10 – 10:05]
"Across 276,623 questions and four model families trained strictly before ChatGPT, rank-order discrimination on 14-day answerability never degraded relative to controls. Instead, base-rate declines on high-volume physics and statistics induced a +4.76 percentage point pooled calibration surge, pushing static STEM ECE from 2.76 to 10.62 percent. Reconciling pooled versus equal-site inference shows this is an operational question-weighted hazard that reaches +4.04 percentage points borderline across all 18 sites."
- → Transition: "How should platform engineers fix calibration when answer labels take 14 days to mature?"
- [Time: 0:55]

## Slide 12: Delay-Aware Online Recalibration & Learner Fairness [10:05 – 11:10]
"Enforcing an exact 14-day label maturation embargo across all 15 post-AI months, standard quarterly 24-month tree retraining still suffers 8.92 percent ECE because historical training windows lag abrupt base-rate shifts. By contrast, freezing tree weights and running 78-millisecond global Platt scaling or O(1) per-site EWMA cuts ECE to 1.59–2.27 percent, winning 13 of 15 months under Newey-West HAC tests—and slashing first-time asker overconfidence by nearly 70 percent, from 11.89 down to 3.60 percent."
- → Transition: "What if engineers retrain aggressively every single month on a short six-month window?"
- [Time: 1:05]

## Slide 13: Ablations & Scaling to All 8 STEM Sites (exp14, exp19) [11:10 – 12:10]
"Even aggressive monthly six-month retraining sacrifices training volume. On our four primary sites, zero-retraining M4 and M5 beat monthly retraining on monthly Brier score, hybrid M8 reaches 1.43 percent ECE, and gains generalize to 14-day closures. Scaling to all eight Phase-4 STEM communities makes the advantage unmistakable: six-month retraining overfits smaller sites like biology and astronomy (7.07 percent macro ECE), whereas zero-retraining per-site Platt reaches 3.15 percent macro ECE and beats both quarterly and monthly retraining on 8 out of 8 STEM sites across ECE, Brier, and AUC at p_HAC below 0.0001."
- → Transition: "Finally, let us look beyond early 2024 through November 2026."
- [Time: 1:00]

## Slide 14: Extended 2024–2026: Full 17-Site Contraction & Late Decoupling [12:10 – 13:00]
"Extending all 17 communities through November 2026 via Stack Exchange API v2.3—1,498 main site-months across 4 STEM and 10 indoor controls plus 3 educator companions—shows steep platform-wide absolute contraction from -66.3 percent on matheducators to -93.4 percent on pets, with all four STEM sites down -85.7 to -92.4 percent. STEM tracked indoor controls through late 2025 (Wave 2a p_WCB = 0.751) before decoupling in 2026: TWFE reaches -0.4532 (p_WCB = 0.043, two-sided p_RI = 0.081) and exact 210-combo Algorithm-4 SDID hits -0.5718 (p_exact = 0.014), alongside persistent 5-site 2025–2026 STEM elaboration at +0.1115 winsorized DiD."
- → Transition: "Before concluding, let me be explicit about our boundaries and open-science infrastructure."
- [Time: 0:50]

## Slide 15: Scope Boundaries & Ongoing Open-Science Tooling [13:00 – 13:50]
"Three scope boundaries stay front and center: public Stack Exchange sites are mixed learner-practitioner proxies without enrollment metadata; prose elaboration is not yet human-verified cognitive difficulty; and pre-AI secular trends require careful placebo bounds. To make follow-up work turnkey, we ship our 23-file SHA-256 frozen benchmark, a 26-run audit ledger, an offline double-blind gold annotation workbench with hardened IPW-PPI++ scoring, and a quota-respecting API collector expanding 2024–2026 coverage to all 17 sites."
- → Transition: "Let me leave you with three concise takeaways."
- [Time: 0:50]

## Slide 16: Takeaways & Questions [13:50 – 14:35]
"First, Wave 1 public STEM Q&A experienced floor-filtered prose elaboration and homework-intent exit rather than a differential volume collapse or expert exodus. Second, pre-AI aging placebos and zero-OOV audits are indispensable to prevent spurious longitudinal claims. Third, for operational triage systems, lightweight delay-aware recalibration beats periodic full retraining across all eight STEM communities while dramatically improving fairness for novice askers. Thank you—I welcome your questions."
- [Time: 0:45]
