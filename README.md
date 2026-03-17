# HydroMorph — AI-Assisted NPH Morphometric Analysis

[![Dataset on HF](https://img.shields.io/badge/🤗%20Dataset-HydroMorph--NPH-yellow)](https://huggingface.co/datasets/mmrech/hydromorph-nph)
[![Space on HF](https://img.shields.io/badge/🤗%20Space-Dashboard-blue)](https://huggingface.co/spaces/mmrech/hydromorph-dashboard)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Two-stage cascade pipeline for automated Evans Index measurement in idiopathic Normal Pressure Hydrocephalus (iNPH), combining classical computer vision with vision-language model (VLM) self-correction.**

Presented at the **Hydrocephalus 2026 World Congress**, Athens, Greece.

---

## 🗂️ Directory Structure

```
hydro_ci_web/
├── src/                          # Source code
│   ├── pipeline/                 # Stage 1: Classical CV processing
│   │   ├── run_full_analysis.py
│   │   └── run_morphometrics.py
│   ├── agents/                   # Stage 2: VLM agents
│   │   ├── agent_openai.py
│   │   └── agent_morphometrics.py
│   ├── utils/                    # Helper tools
│   │   ├── download_and_analyze.py
│   │   └── scrape_radiopaedia.py
│   └── analysis/                 # Statistical analysis & visualization
│       ├── compute_agreement.py
│       └── generate_overlays.py
├── web/                          # Web dashboard
│   ├── index.html
│   ├── hydromorph-dashboard.html
│   ├── app.js
│   ├── style.css
│   └── nifti-reader.js
├── dataset/                      # MRI images
│   ├── nph/                      # NPH cases (Radiopaedia)
│   └── controls/                 # Healthy controls
├── results/                      # Analysis outputs
│   ├── *.json                    # Data files
│   └── overlays/                 # Annotated images
├── docs/                         # Documentation
│   ├── README.md                 # Project overview (this file)
│   └── REPRODUCE.md              # Complete reproduction guide
└── requirements.txt              # Python dependencies
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/mmrech/hydromorph.git
cd hydromorph
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Stage 1 — Classical pipeline (no API key needed)
python3 src/pipeline/run_full_analysis.py

# Stage 2 — VLM Agent (requires OpenAI API key)
export OPENAI_API_KEY="your-key"
python3 src/agents/agent_openai.py

# Inter-method agreement analysis
python3 src/analysis/compute_agreement.py

# Generate overlay images
python3 src/analysis/generate_overlays.py

# View dashboard
python3 -m http.server 8765
open http://localhost:8765/web/hydromorph-dashboard.html
```

---

## 📊 Key Results

| Method | Sensitivity | Specificity | NPH EI | Control EI |
|--------|------------|-------------|--------|------------|
| Classical Pipeline (Stage 1) | **100%** (95% CI: 70–100%) | 50% (95% CI: 27–73%) | 0.665 ± 0.048 | 0.310 ± 0.155 |
| VLM Agent (Stage 2) | 50% (95% CI: 22–78%) | **80%** (95% CI: 38–96%) | — | 0.206 ± 0.082 |
| **Cascade (1→2)** | **100%** | **~80%** | — | — |

---

## 🔬 How It Works

```
Brain MRI → [Stage 1: Classical CV] → EI ≥ 0.3? → [Stage 2: VLM Agent] → Final Diagnosis
                 7.5 ms/image              ↓              8 sec/image
                 100% sensitivity     Screen positive    80% specificity
                                     flagged for          rejects false
                                     verification         positives
```

**Stage 1** — Adaptive thresholding + Otsu brain segmentation + connected-component filtering + compactness analysis. Runs entirely in-browser, no data leaves the device.

**Stage 2** — GPT-4o Vision examines the brain image, uses measurement tools to locate frontal horns, tests both T1 and T2 modality hypotheses, rejects EI > 0.6 as physiologically implausible.

---

## 📁 Module Descriptions

| Path | Description |
|------|-------------|
| `src/pipeline/run_full_analysis.py` | Stage 1: Classical CV pipeline for brain segmentation and Evans Index calculation |
| `src/pipeline/run_morphometrics.py` | Detailed per-slice analysis with callosal angle measurement |
| `src/agents/agent_openai.py` | Stage 2: GPT-4o Vision agent with self-correction |
| `src/agents/agent_morphometrics.py` | Alternative Claude Vision agent (Anthropic) |
| `src/analysis/compute_agreement.py` | ICC, Bland-Altman, Cohen's kappa, Wilson CIs |
| `src/analysis/generate_overlays.py` | Generate annotated images with masks + measurement lines |
| `src/utils/scrape_radiopaedia.py` | Download NPH cases from Radiopaedia |
| `src/utils/download_and_analyze.py` | Alternative downloader via HuggingFace |

---

## 📚 Documentation

- **[docs/REPRODUCE.md](docs/REPRODUCE.md)** — Complete reproduction guide with all parameters
- **[docs/README.md](docs/README.md)** — This file

---

## 📊 Dataset

| Source | N | License | Description |
|--------|---|---------|-------------|
| [Radiopaedia NPH cases](https://radiopaedia.org) | 9 cases, 1,202 images | CC BY-NC-SA | Confirmed iNPH: CT, T1, T2, FLAIR |
| [Brain-Tumor-Classification-MRI](https://huggingface.co/datasets/RyanChen1209/Brain-Tumor-Classification-MRI) | 15 images | MIT | Healthy brain controls (no_tumor class) |

---

## 🎓 Citation

```bibtex
@inproceedings{rech2026hydromorph,
  title={HydroMorph: AI-Assisted Automated Evans Index Measurement Combining Classical Morphometry with Vision-Language Model Self-Correction},
  author={Rech, Matheus Machado},
  booktitle={Hydrocephalus 2026 World Congress},
  year={2026},
  address={Athens, Greece}
}
```

---

## 📖 References

1. Zhou X, et al. AI-based medical e-diagnosis for fast and automatic ventricular volume measurement in patients with normal pressure hydrocephalus. *Neural Comput Appl*. 2022;35:1-10.
2. Comparison of Three Automated Measurements of Ventricular Volumes of the Brain. *J Imaging Inform Med*. 2025.

---

## 👤 Author

**Matheus Machado Rech** — Research use only, not for clinical diagnosis.

## 📄 License

Code: MIT · Dataset: See individual source licenses (Radiopaedia: CC BY-NC-SA)
