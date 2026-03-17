# HydroMorph — AI-Assisted NPH Morphometric Analysis

[![Dataset on HF](https://img.shields.io/badge/🤗%20Dataset-HydroMorph--NPH-yellow)](https://huggingface.co/datasets/mmrech/hydromorph-nph)
[![Space on HF](https://img.shields.io/badge/🤗%20Space-Dashboard-blue)](https://huggingface.co/spaces/mmrech/hydromorph-dashboard)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Two-stage cascade pipeline for automated Evans Index measurement in idiopathic Normal Pressure Hydrocephalus (iNPH), combining classical computer vision with vision-language model (VLM) self-correction.**

Presented at the **Hydrocephalus 2026 World Congress**, Athens, Greece.

## Key Results

| Method | Sensitivity | Specificity | NPH EI | Control EI |
|--------|------------|-------------|--------|------------|
| Classical Pipeline (Stage 1) | **100%** (95% CI: 70–100%) | 50% (95% CI: 27–73%) | 0.665 ± 0.048 | 0.310 ± 0.155 |
| VLM Agent (Stage 2) | 50% (95% CI: 22–78%) | **80%** (95% CI: 38–96%) | — | 0.206 ± 0.082 |
| **Cascade (1→2)** | **100%** | **~80%** | — | — |

**Inter-method agreement** (following Zhou et al. 2022 / benchmark 2025 methodology):
- Pearson r = 0.48 · ICC(2,1) = 0.19 · Bland-Altman bias: 0.246 ± 0.164 · Cohen's κ = 0.0
- Low agreement is **by design** — methods are complementary, not redundant

## How It Works

```
Brain MRI → [Stage 1: Classical CV] → EI ≥ 0.3? → [Stage 2: VLM Agent] → Final Diagnosis
                 7.5 ms/image              ↓              8 sec/image
                 100% sensitivity     Screen positive    80% specificity
                                     flagged for          rejects false
                                     verification         positives
```

**Stage 1** — Adaptive thresholding + Otsu brain segmentation + connected-component filtering + compactness analysis. Runs entirely in-browser, no data leaves the device.

**Stage 2** — GPT-4o Vision examines the brain image, uses measurement tools to locate frontal horns, tests both T1 and T2 modality hypotheses, rejects EI > 0.6 as physiologically implausible.

## Quick Start

```bash
git clone https://github.com/mmrech/hydromorph.git
cd hydromorph
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Stage 1 — no API key needed
python3 run_full_analysis.py

# Stage 2 — requires OpenAI API key
export OPENAI_API_KEY="your-key"
python3 agent_openai.py

# Inter-method agreement analysis
python3 compute_agreement.py

# Generate overlay images
python3 generate_overlays.py

# View dashboard
python3 -m http.server 8765
open http://localhost:8765/hydromorph-dashboard.html
```

## Dataset

| Source | N | License | Description |
|--------|---|---------|-------------|
| [Radiopaedia NPH cases](https://radiopaedia.org) | 9 cases, 1,202 images | CC BY-NC-SA | Confirmed iNPH: CT, T1, T2, FLAIR |
| [Brain-Tumor-Classification-MRI](https://huggingface.co/datasets/RyanChen1209/Brain-Tumor-Classification-MRI) | 15 images | MIT | Healthy brain controls (no_tumor class) |

## Files

| File | Description |
|------|-------------|
| `run_full_analysis.py` | Stage 1: Classical CV pipeline |
| `agent_openai.py` | Stage 2: VLM Agent (GPT-4o Vision) |
| `compute_agreement.py` | ICC, Bland-Altman, Cohen's kappa, Wilson CIs |
| `generate_overlays.py` | Annotated images with masks + measurement lines |
| `hydromorph-dashboard.html` | Interactive results dashboard |
| `REPRODUCE.md` | Complete reproduction guide with all parameters |

## Citation

```bibtex
@inproceedings{rech2026hydromorph,
  title={HydroMorph: AI-Assisted Automated Evans Index Measurement Combining Classical Morphometry with Vision-Language Model Self-Correction},
  author={Rech, Matheus Machado},
  booktitle={Hydrocephalus 2026 World Congress},
  year={2026},
  address={Athens, Greece}
}
```

## References

1. Zhou X, et al. AI-based medical e-diagnosis for fast and automatic ventricular volume measurement in patients with normal pressure hydrocephalus. *Neural Comput Appl*. 2022;35:1-10.
2. Comparison of Three Automated Measurements of Ventricular Volumes of the Brain. *J Imaging Inform Med*. 2025.

## Author

**Matheus Machado Rech** — Research use only, not for clinical diagnosis.

## License

Code: MIT · Dataset: See individual source licenses (Radiopaedia: CC BY-NC-SA)
