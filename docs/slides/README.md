# EEG P300 Single-Trial Classification - Slide Presentation Deck

This folder contains the complete, ready-to-present LaTeX Beamer slide deck and speaker script for the 10-minute final project defense in course **AIT3012 Neuroscience** (Instructor: **Prof. Guy Nagels**, VUB; Teaching Assistants: **Mr. Trần Quốc Sáng**, **Mr. Nguyễn Tiến Dũng**).

---

## 1. Directory Structure

```text
docs/
├── figures/                                   # Unified figure warehouse shared by report & slides
│   ├── logo_uet.png                           # VNU-UET emblem
│   ├── logo_ai.png                            # Institute of Artificial Intelligence emblem
│   ├── UET.png                                # Report cover emblem
│   ├── v2_preprocessing_pipeline.png          # Fig 1 in report (vector TikZ on Slide 3)
│   ├── grand_average_fz_pz.png                # Fig 2 in report
│   ├── grand_average_p300_summary_topomap.png # Fig 3 in report
│   ├── grand_average_difference_waves.png     # Fig 4 in report
│   ├── baseline_roc_curves.png                # Fig 5 in report
│   ├── eegnet_roc_pr_real.png                 # Fig 6 in report
│   ├── lda_channel_controls_roc.png           # Fig 7 in report
│   ├── eegnet_controls_oof.png                # Fig 8 in report
│   ├── eegnet_controls_topomaps.png           # Fig 9 in report
│   ├── fig1_eegnet_learning_curves.png        # Fig 10 in report (Slide 13)
│   ├── fig2_validation_vs_test_and_subjects.png # Fig 11 in report (Slide 14)
│   └── fig3_level2_permutation_and_ablation.png # Fig 12 in report (Slide 15)
└── slides/
    ├── main.tex                               # Master LaTeX Beamer file (16:9, 16 slides)
    ├── main.pdf                               # Pre-compiled presentation PDF (16 slides)
    └── README.md                              # Compilation instructions & 10-minute single-speaker script
```

> **Note on figures**: Both the final report (`docs/EEG_Final_Report_EN.tex`) and the slide deck (`docs/slides/main.tex`) read directly from the single shared `docs/figures/` directory. No duplicate graphic copies are stored.

---

## 2. Compilation Instructions

### Local Compilation (pdfLaTeX)
```powershell
cd docs/slides
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

### Overleaf Compilation
1. Create a zip archive containing `docs/slides/main.tex` and `docs/figures/` (keeping the relative `../figures/` layout, or place the PNGs alongside `main.tex` in a `figures/` folder).
2. Upload to [Overleaf](https://www.overleaf.com/).
3. In Overleaf Settings, verify compiler is set to **pdfLaTeX**.
4. Click **Recompile**.

---

## 3. 10-Minute Single-Speaker Presentation Script (16 Slides)

The deck is paced for a strict 10-minute defense delivered by **a single presenter** (zero handoff overhead: **9:35 planned = 575 s**, **25 s buffer** before the 10:00 limit). Leakage and overfitting verification (Slides 11--12) sit directly inside Section 05 right after RQ1--RQ2 to validate the classification scores before transitioning to RQ3 physiological interpretability (Slides 13--14), ending cleanly at Slide 16 (*Thank you*):

| Slide | Title | Figure / Table | Duration | Cumulative Time | Key Talking Points |
|:---:|:---|:---:|:---:|:---:|:---|
| **1** | **Title slide** | Logos | **15 s** | **0:00 -- 0:15** | Project title, AIT3012 Neuroscience (Prof. Guy Nagels), and team introduction. |
| **2** | **Research context and the three core questions** | — | **30 s** | **0:15 -- 0:45** | Nencki-Symfonia visual oddball (42 subjects, 128 ch), single-trial challenge, RQ1/RQ2/RQ3, and headline preview (0.970 AUC, beats 128-ch LDA 0.949, partly interpretable). |
| **3** | **Standardized preprocessing pipeline and quality control** | Fig. 1 | **45 s** | **0:45 -- 1:30** | 8-box offline pipeline: crop + FCz + bad-channel interpolation → Picard ICA + ICLabel ($p \ge 0.8$, +3 manual blink ICs reproduced from raw data) → 0.5--40 Hz FIR → 250 Hz epochs (97.0% kept). Predeclared behavioural exclusion of 3 subjects (91.0% distractor FA) → 39 subjects, 21,878 correct binary trials (13.49% targets). |
| **4** | **Group event-related potentials and parietal effect** | Fig. 2 | **35 s** | **1:30 -- 2:05** | Equal-participant weights ($N=39$, correct trials): target Pz $6.97 \pm 2.74\,\mu\text{V}$ vs standard $1.92 \pm 1.49\,\mu\text{V}$; $\Delta = 5.05 \pm 2.28\,\mu\text{V}$, $t(38) = 13.82$, $p = 2.14 \times 10^{-16}$, $d_z = 2.21$; 39/39 $Pz > Fz$; RT ($542.1 \pm 65.5$ ms) correlates negatively with Pz ($r = -0.493$). |
| **5** | **Group scalp topography and individual variability** | Fig. 3 / Tab. 4 | **35 s** | **2:05 -- 2:40** | 300--500 ms scalp maps show parietal maxima for both target and distractor contrasts; operational checks (39/39 $Pz > Fz$, 37/39 oddball $\ge 1.5\,\mu\text{V}$, 22/39 peak in 300--500 ms vs 32/39 in 300--600 ms; all 39 compliant subjects retained). |
| **6** | **P300 framework (Polich, 2007) and difference waves** | Fig. 4 | **35 s** | **2:40 -- 3:15** | Target $-$ standard shows strong parietal P3b ($+5.05\,\mu\text{V}$); distractor $-$ standard is also parietal ($+3.54\,\mu\text{V}$ at Pz, $-1.06\,\mu\text{V}$ at Fz) rather than a canonical frontal P3a, with a relative anterior shift in 26/39 subjects. Note low target–standard error rate as a plausible Polich hypothesis (unmanipulated here). |
| **7** | **Conventional ML baseline with 402 features** | Fig. 5 / Tab. 5 | **40 s** | **3:15 -- 3:55** | 402 single-trial features across 12 channels (window stats, Laton peaks, db4 wavelets, Hjorth, Welch); strongest feature `Pz_p3b_mean` (exploratory AUC 0.836); 5-fold GroupKFold + inside-fold scaler (all 402 features kept). |
| **8** | **Compact deep learning architecture: EEGNet-8,2** | Fig. 6 / Tab. 3 | **40 s** | **3:55 -- 4:35** | Lawhern et al. (2018) depthwise-separable CNN on preprocessed $128 \times 301$ epochs (3,930 params); max-norm 1.0/0.25, dropout 0.5, class-weighted CE, 15% trial-stratified inner val, patience 15; pooled OOF ROC 0.968, AP 0.853. |
| **9** | **Research question 1: best single-trial classification** | Tab. 6 | **45 s** | **4:35 -- 5:20** | **RQ1 Answer**: EEGNet leads tested pipelines (ROC-AUC $0.970 \pm 0.013$, AP $0.865 \pm 0.045$, Bal. Acc $0.903 \pm 0.021$) on correct trials from unseen compliant subjects. Among 402-feature baselines, LDA leads AUC (0.947) and LR leads Bal. Acc (0.875); explain threshold-0.5 calibration effects under 13.5% prevalence. |
| **10** | **Research question 2: deep learning vs. machine learning** | Fig. 7 / Tab. 8 | **45 s** | **5:20 -- 6:05** | **RQ2 Answer (Yes, for tested pipelines)**: $+0.023$ ROC-AUC over 402-feature LDA (35/39 subjects higher) and $+0.021$ over matched 128-ch binned LDA ($0.949$ AUC, $+0.043$ AP), ruling out channel count alone. Frame linear-P300 capture by shrinkage LDA as a plausible explanation for the modest margin. |
| **11** | **Validating classification rigor: data-leakage diagnostics** | Fig. 12 / Tab. 13 | **40 s** | **6:05 -- 6:45** | Validate RQ1--RQ2 scores against leakage: 0 outer-fold subject overlap; per-fold isolated scaling SDs ($7.022\text{--}7.167\,\mu\text{V}$); 30-run $y_{\text{train}}$ randomisation check collapses LDA/LR to chance; `StratifiedKFold` subject overlap inflates RF (+0.062 AP) and shrinks cross-fold SD 5--6$\times$. |
| **12** | **Validating classification rigor: overfitting and generalisation** | Fig. 10 / Tab. 12 | **40 s** | **6:45 -- 7:25** | 5-fold learning trajectories: lowest-val-loss checkpoints restored prior to post-minimum rebound across 5/5 target & distractor folds; modest inner-val ($0.986$) to unseen outer-test ($0.970$) shift, with 35/39 unseen subjects $>0.95$ AUC. |
| **13** | **No-button distractor control and outer-test profiles** | Fig. 8 / Tab. 10 | **45 s** | **7:25 -- 8:10** | Transition to RQ3: 21,748 correct distractor vs standard trials (0% button presses, identical outer folds) reach ROC-AUC $0.926 \pm 0.015$, Bal. Acc $0.855$, AP $0.745$. Proves rare-stimulus decoding without a response contrast, while not quantifying target motor share. |
| **14** | **Research question 3: outer-test gradient saliency topomaps** | Fig. 9 / Tab. 11 | **40 s** | **8:10 -- 8:50** | **RQ3 Answer (Partly interpretable)**: Target outer-test saliency peaks at 504 ms (40.7% in 300--600 ms, spatial $r = 0.253$, Pz rank 43/128) with left-central C1/FCC3h/C3 sensitivity; distractors shift anteriorly (AFz/AFF2h/FC1/AF3, possible residual ocular signal) + Oz (~100 ms). Note Haufe sensitivity caveat. |
| **15** | **Summary of answers to the three research questions** | — | **35 s** | **8:50 -- 9:25** | Synthesis table answering RQ1, RQ2, and RQ3 with exact metrics, physiological rationale, and explicit scope boundaries. |
| **16** | **Conclusion / Thank you** | — | **10 s** | **9:25 -- 9:35** | Final closing thank-you (**25 s safety buffer** remaining before 10:00). |

---

## 4. Answering Committee Questions (Defense Cheat Sheet for V1--V6)

1. **V1 — Why doesn't the shuffled-label check alone prove the entire study is free from every form of leakage?**
   * *Answer*: Shuffling $y_{\text{train}}$ within each outer fold is a pipeline sanity check confirming that inside-fold scaling and classification collapse to chance (~0.50 AUC) when training label links are broken. It operates on precomputed features, so it cannot audit earlier exploratory feature-window choices. Our primary leakage protection is strict outer `GroupKFold` participant separation and training-only scaling, and we explicitly disclose exploratory 300--600 ms window development in our limitations.

2. **V2 — You fitted ICA on each complete recording, including test subjects. Are they truly unseen, and could this run online?**
   * *Answer*: Test participants are unseen by every supervised classifier and scaling fit. However, each recording underwent its own offline, label-independent cleaning (zero-phase FIR and per-recording ICA). Therefore, our results represent offline cross-participant decoding rather than a calibration-free online BCI, which would require causal filtering and an online artifact protocol.

3. **V3 — Why is the distractor ERP parietal rather than a canonical frontal P3a, and did you prove task difficulty caused this?**
   * *Answer*: In 300--500 ms, distractor-minus-standard potential is $+3.54\,\mu\text{V}$ at Pz and $-1.06\,\mu\text{V}$ at Fz, so we report an empirically parietal response with only a relative anterior shift versus targets (26/39 subjects). Under Polich (2007), lower target–standard perceptual difficulty is one plausible hypothesis, but because distractor false alarms were 9.63% and we did not manipulate difficulty experimentally, we treat this strictly as a hypothesis.

4. **V4 — Did widening the P3 feature window from 300--500 to 300--600 ms after inspecting 10 subjects introduce optimism?**
   * *Answer*: Although 300--600 ms matches published visual-oddball intervals (Dzianok et al., 2022; Laton et al., 2014), inspecting 10 cohort participants who remained in cross-validation is a data-informed design step. Keeping all 402 features avoids post-hoc subset selection, but we explicitly disclose possible minor design-level optimism in Section 5.4; confirmatory testing would freeze windows on untouched participants or select them inside training folds.

5. **V5 — Why is the deep learning advantage over LDA modest (+0.021 to +0.023 ROC-AUC), and what do the Wilcoxon p-values mean?**
   * *Answer*: Paired Wilcoxon comparisons ($35/39$ subjects higher than 402-feature LDA) are exploratory descriptions of within-cohort consistency because test subjects in a fold share fitted models and training sets overlap. Matched 128-channel binned LDA reaches 0.949 vs EEGNet's 0.970, ruling out channel count alone. A plausible explanation for the modest margin is that regularised linear projections already capture most single-trial P300 signal (Blankertz et al., 2011; Lotte et al., 2018), though representation and optimisation also differ.

6. **V6 — Does the 0.926 AUC no-button distractor model prove the target model isn't decoding button presses?**
   * *Answer*: No. It proves that a separately trained EEGNet can decode rare non-target stimuli without any button-press contrast, and the left-central sensorimotor cluster (C1, FCC3h, C3) seen in target saliency disappears. However, the target model itself likely still exploits motor-related activity near the 542 ms mean RT alongside stimulus cues. Quantifying the exact motor share would require response-locked analyses and controlled temporal/spatial interventions.
