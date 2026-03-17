# Abstract 1

**Title:** HydroMorph: AI-Assisted Automated Evans Index Measurement Combining Classical Morphometry with Vision-Language Model Self-Correction

**Thematic topic:** Progress and Controversies in Hydrocephalus — Diagnostic Imaging / AI

---

**Background:** Evans Index (EI) measurement is the primary imaging criterion for ventriculomegaly in idiopathic Normal Pressure Hydrocephalus (iNPH). Manual measurement introduces inter-observer variability, while existing automated approaches focus on volumetric segmentation requiring dedicated software. Prior work achieved DSC of 0.95 for ventricular volume in 143 NPH patients using machine learning, and recent benchmarks compared open-source tools (3D Slicer, FreeSurfer, ITK-SNAP) for volumetry in healthy subjects. However, no automated pipeline measures EI directly from standard MRI using a self-correcting approach. We developed HydroMorph, a two-stage cascade combining classical computer vision with a vision-language model (VLM) agent that rejects implausible measurements — mimicking neuroradiologist reasoning.

**Methods:** Stage 1 employs adaptive intensity thresholding, Otsu-based brain segmentation, connected-component analysis with compactness filtering to compute EI automatically across modalities (CT, T1, T2, FLAIR). Stage 2 deploys a VLM agent (GPT-4o) that visually inspects the image, uses measurement tools to localize frontal horn and cranial width landmarks, tests dual-modality hypotheses, and rejects physiologically implausible values (EI > 0.6). The cascade uses Stage 1 for screening and Stage 2 for verification. We evaluated on 9 confirmed iNPH cases from Radiopaedia (1,202 images) and 15 healthy brain MRI controls. Inter-method agreement was assessed using Bland-Altman analysis.

**Results:** Stage 1 achieved 100% sensitivity (95% CI: 70–100%) with 50% specificity (95% CI: 27–73%; NPH EI 0.665 ± 0.048 vs control EI 0.310 ± 0.155). Stage 2 achieved 80% specificity (95% CI: 38–96%; control EI 0.206 ± 0.082) with 50% sensitivity on single images. Bland-Altman analysis revealed systematic bias (classical EI 0.246 higher than agent, limits of agreement −0.08 to 0.57), confirming complementary operating characteristics. The cascade maintained 100% sensitivity with improved specificity to 80%. Callosal angle showed 0.6° agreement with manual annotation. Processing: 7.5 ms/image (Stage 1) plus 8 seconds (Stage 2). Stage 1 runs entirely client-side in-browser.

**Conclusion:** HydroMorph is, to our knowledge, the first pipeline combining automated morphometry with VLM-based self-correction for iNPH EI assessment. The Bland-Altman-confirmed complementary bias between stages enables a cascade achieving both high sensitivity and improved specificity for point-of-care screening.

---

**Preferred format:** Oral Presentation
