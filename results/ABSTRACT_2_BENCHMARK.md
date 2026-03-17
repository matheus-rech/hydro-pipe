# Abstract 2

**Title:** First Benchmark for NPH Diagnostic AI: Head-to-Head Evaluation of Classical Morphometry versus Vision-Language Agents for Evans Index Measurement

**Thematic topic:** Progress and Controversies in Hydrocephalus — Artificial Intelligence

---

**Background:** Automated ventricular assessment is advancing across multiple AI paradigms. ML-based approaches achieve DSC 0.94–0.95 for ventricular volume segmentation in NPH, while benchmarks of open-source tools (3D Slicer, FreeSurfer, ITK-SNAP) show ICC > 0.9 for volumetry in healthy subjects. However, no study has benchmarked emerging vision-language model (VLM) agents against classical methods for Evans Index measurement specifically, nor assessed whether different AI paradigms exhibit complementary error profiles exploitable via cascade architectures. We present the first such benchmark.

**Methods:** We developed an open benchmarking framework with a unified output schema (Evans Index, callosal angle, DESH, diagnostic tier, confidence, uncertainty flags). Two methods were evaluated: (1) classical rule-based morphometry using adaptive thresholding, and (2) a VLM agent (GPT-4o) with measurement tool-calling, dual-modality hypothesis testing, and physiological plausibility self-correction (EI > 0.6 triggers re-measurement). Both were tested on 9 Radiopaedia iNPH cases (1,202 images) and 15 healthy brain MRI controls. Inter-method agreement was assessed using Pearson correlation, ICC(2,1), Bland-Altman analysis, and Cohen's kappa. Classification performance was reported with Wilson 95% confidence intervals.

**Results:** Classical morphometry achieved 100% sensitivity (95% CI: 70–100%; EI 0.665 ± 0.048) with 50% specificity (95% CI: 27–73%). The VLM agent achieved 80% specificity (95% CI: 38–96%; control EI 0.206 ± 0.082) with 50% sensitivity. Inter-method agreement was intentionally low (ICC = 0.19, κ = 0.0), reflecting complementary operating characteristics: Bland-Altman analysis confirmed systematic bias (0.246 ± 0.164), with classical methods consistently oversegmenting and VLM agents undersegmenting. A cascade architecture leveraging this complementarity achieved 100% sensitivity with 80% specificity. Error analysis revealed classical methods falsely elevated EI on heterogeneous T2 controls, while the VLM agent's visual validation correctly rejected these false positives.

**Conclusion:** This first NPH diagnostic AI benchmark demonstrates that classical and VLM-based approaches occupy complementary positions on the sensitivity-specificity trade-off. Rather than replacing classical methods, VLM agents function optimally as a second-stage verifier. The open framework invites community contributions of additional model adapters for comprehensive evaluation.

---

**Preferred format:** Oral Flash Presentation of e-Poster
