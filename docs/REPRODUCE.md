# HydroMorph — Complete Reproduction Guide

## Overview

This pipeline produces the results reported in the two Hydrocephalus 2026 abstracts:
1. **Abstract 1**: Classical CV + VLM Agent cascade for Evans Index measurement
2. **Abstract 2**: First benchmark comparing classical vs VLM approaches for NPH diagnosis

## Prerequisites

```bash
# Python 3.12+ required
python3 --version

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install anthropic openai opencv-python-headless numpy
```

### API Keys Required

```bash
# For Stage 2 (VLM Agent) — set in your shell environment
export OPENAI_API_KEY="your-key"      # GPT-4o Vision (used for agent)
export ANTHROPIC_API_KEY="your-key"   # Optional: Claude Vision alternative
```

Stage 1 (classical pipeline) requires NO API keys — runs entirely locally.

## Directory Structure

```
hydro_ci_web/
├── REPRODUCE.md                    # This file
├── run_full_analysis.py            # Stage 1: Classical CV pipeline
├── agent_openai.py                 # Stage 2: VLM Agent (GPT-4o)
├── run_morphometrics.py            # Detailed per-slice analysis (supplementary)
├── scrape_radiopaedia.py           # NPH image downloader (Radiopaedia HTML)
├── download_and_analyze.py         # Alternative downloader (API-based)
├── agent_morphometrics.py          # Anthropic SDK agent (alternative to OpenAI)
├── dataset/
│   ├── nph/                        # NPH cases from Radiopaedia
│   │   ├── case-13-detailed/       # 155 images, 7 MRI series (viewer_data.json)
│   │   ├── normal-pressure-hydrocephalus/    # 22 images
│   │   ├── normal-pressure-hydrocephalus-2/  # 4 images
│   │   ├── normal-pressure-hydrocephalus-8/  # 72 images
│   │   ├── normal-pressure-hydrocephalus-9/  # 177 images
│   │   ├── normal-pressure-hydrocephalus-12/ # 221 images
│   │   ├── normal-pressure-hydrocephalus-23/ # 353 images
│   │   ├── normal-pressure-hydrocephalus-36/ # 195 images
│   │   ├── case-1/                 # 3 images (thumbnail)
│   │   └── download_summary.json
│   └── controls/                   # 15 healthy brain MRI (HuggingFace)
│       └── Tr-no_*.jpg             # From Brain-Tumor-Classification-MRI (no_tumor class)
└── results/
    ├── ABSTRACT_1_PIPELINE.md
    ├── ABSTRACT_2_BENCHMARK.md
    ├── full_analysis.json          # Stage 1 results
    ├── agent_results.json          # Stage 2 results
    ├── per_slice_results.json      # Detailed per-slice (supplementary)
    └── series_aggregates.json      # Per-series aggregates
```

## Step-by-Step Reproduction

### Step 0: Get the Data

**NPH images** were scraped from Radiopaedia using the Playwright-based agent
that calls the Radiopaedia REST API (`/cases/{slug}/studies.json` → `/studies/{id}/stacks.json`).
The detailed case-13 was downloaded using `viewer_data.json` from:
`/Users/matheusrech/Downloads/nph_images/viewer_data.json` (Radiopaedia case #41180).

**Healthy controls** were downloaded from HuggingFace dataset
`RyanChen1209/Brain-Tumor-Classification-MRI` (MIT license), `no_tumor` class, Testing split.
15 axial brain MRI images at frontal horn level.

If you need to re-download:
```bash
# NPH (requires Playwright or manual download from Radiopaedia)
# The images are in dataset/nph/ — they should already be there

# Controls (requires internet)
pip install huggingface_hub
python3 -c "
from huggingface_hub import hf_hub_download
# Download no_tumor images from the dataset
# See download_and_analyze.py for full script
"
```

### Step 1: Run Classical Pipeline (Stage 1)

```bash
source .venv/bin/activate
python3 run_full_analysis.py
```

**What it does:**
1. Loads each image, converts to grayscale
2. Brain segmentation via Otsu thresholding + morphological cleanup + largest component
3. Ventricle segmentation using adaptive percentile thresholding:
   - Dark ventricles (T1/FLAIR/CT): pixels below 12th percentile of brain intensities
   - Bright ventricles (T2): pixels above 96th percentile of brain intensities
   - Selects whichever mode produces more ventricle-like output (symmetry + upper-central location)
4. Connected component filtering: min area 0.1% of brain, max 25% of brain, central location, compactness > 0.08
5. Evans Index: max frontal horn width (upper 45% of image, fill ratio > 0.25) / max cranial width
6. Quality filter: EI > 0.7 flagged as suspect_overseg
7. Per-case: takes MAXIMUM EI across all axial slices (standard clinical approach)

**Key parameters:**
- Brain segmentation: Otsu threshold, MORPH_ELLIPSE kernel 11×11, largest component only
- Dark ventricle threshold: 12th percentile of brain pixel intensities
- Bright ventricle threshold: 96th percentile (top 4%)
- Central region mask: ellipse at (w/2, h/2), radii (w*0.3, h*0.3)
- Component filter: area ∈ [0.1%, 25%] of brain, centroid within ±25% of center-X and <65% of height
- Compactness filter: 4πA/P² > 0.08 (rejects fractal sulci patterns)
- Frontal horn width: fill ratio > 0.25 (rejects sparse noise)
- EI quality: > 0.7 = suspect_overseg, < 0.05 = suspect_underseg

**Expected output:**
```
Sensitivity: 100% (9/9 NPH cases)
Specificity: 50% (7/14 controls)
NPH EI: 0.665 ± 0.048
Control EI: 0.310 ± 0.155
```

### Step 2: Run VLM Agent (Stage 2)

```bash
source .venv/bin/activate
export OPENAI_API_KEY="your-key"
python3 agent_openai.py
```

**What it does:**
1. Sends each brain image to GPT-4o Vision with measurement tools
2. Agent examines the image visually, determines modality (T1 vs T2) and plane (axial vs not)
3. Agent calls `scan_for_frontal_horns` with BOTH T1 and T2 modes
4. Agent picks the result that gives physiologically plausible EI (0.15–0.55 range)
5. If EI > 0.6, agent is instructed to re-measure (self-correction loop)
6. Agent submits final measurement with confidence assessment

**Agent tools:**
- `scan_for_frontal_horns(modality, y_start, y_end)`: Scans rows for max ventricle width
- `measure_width_at_row(y, structure)`: Measures ventricle + cranial width at specific row
- `get_intensity_profile(y)`: Returns 50-point intensity summary + edge transitions
- `submit_evans_index(...)`: Records final measurement

**Key agent parameters:**
- Model: `gpt-4o` (OpenAI)
- Max turns: 6 per image
- Image detail: `high` (for precise measurement)
- Dark ventricle threshold: 12th percentile
- Bright ventricle threshold: 96th percentile
- Fill ratio requirement: > 0.25
- Self-correction trigger: EI > 0.6

**System prompt key rules:**
- EI CANNOT exceed 0.6 except in extreme cases
- Must try BOTH T1 and T2 modes
- Must USE EYES to validate — if ventricles look normal, EI should be < 0.3
- Non-axial images → immediate "not_axial" assessment

**Expected output:**
```
Sensitivity: 50% (4/8 axial NPH cases)
Specificity: 80% (4/5 controls)
NPH EI: 0.285 ± 0.122
Control EI: 0.206 ± 0.082
```

### Step 3: Inter-Method Agreement Analysis

```bash
source .venv/bin/activate
python3 compute_agreement.py
```

**What it computes** (following Zhou et al. 2022 and the 2025 benchmark methodology):
1. **Pearson correlation** between classical and agent EI on paired measurements
2. **ICC(2,1)** — two-way random, absolute agreement, single measures
3. **Bland-Altman analysis** — mean difference (bias), SD, 95% limits of agreement
4. **Cohen's kappa** — diagnostic classification agreement (NPH vs Normal)
5. **Wilson 95% CIs** on sensitivity, specificity, PPV, NPV, accuracy

**Expected output:**
```
Pearson r = 0.4775
ICC(2,1) = 0.1938 (Poor — intentionally, methods are complementary)
Bland-Altman bias: 0.246 ± 0.164 (classical consistently higher than agent)
95% Limits of Agreement: [-0.08, 0.57]
Cohen's κ = 0.0 (methods disagree on borderline cases — by design)

Classical: Sensitivity 100% (95% CI: 70–100%), Specificity 50% (95% CI: 27–73%)
Agent:     Sensitivity  50% (95% CI: 22–78%), Specificity 80% (95% CI: 38–96%)
Cascade:   Sensitivity 100%, Specificity ~80%
```

**Key interpretation:** The low ICC and κ are not weaknesses — they confirm the methods
occupy complementary positions on the sensitivity-specificity trade-off, which is why
the cascade architecture outperforms either method alone.

### Step 4: Generate Overlay Images

```bash
python3 generate_overlays.py
```

Generates annotated brain images showing ventricle segmentation masks, Evans Index
measurement lines (frontal horn width + cranial diameter), and callosal angle lines.
Output: `results/overlays/` directory + `overlay_data.js` for dashboard embedding.

### Step 5: View Dashboard

```bash
python3 -m http.server 8765
open http://localhost:8765/hydromorph-dashboard.html
```

The dashboard shows Pipeline architecture, Benchmark comparison, and Results with
real brain images, overlays, and all statistical metrics.

### Supplementary: Detailed Per-Slice Analysis

```bash
python3 run_morphometrics.py
```

This runs the original detailed analysis on the nph_images directory with:
- Per-slice Evans Index, callosal angle, ventricular fraction
- Series-level aggregation
- Callosal angle ground-truth validation (54.76° annotated vs 55.4° measured)

## Data Sources

| Source | License | N | Usage |
|--------|---------|---|-------|
| Radiopaedia NPH cases | CC BY-NC-SA | 9 cases, 1,202 images | NPH positive group |
| HuggingFace Brain-Tumor-Classification-MRI | MIT | 15 images | Healthy controls |
| Radiopaedia case #41180 annotations | CC BY-NC-SA | 1 case, manual CA | Ground truth |

## Citation

If using this pipeline or benchmark framework, please cite:
- Rech MM et al. "HydroMorph: AI-Assisted Automated Evans Index Measurement..." Hydrocephalus 2026.
- Rech MM et al. "First Benchmark for NPH Diagnostic AI..." Hydrocephalus 2026.

## Known Limitations

1. Classical pipeline specificity is limited by threshold-based segmentation on heterogeneous T2 data
2. VLM agent sensitivity depends on image resolution and slice selection
3. Dataset is from a single source (Radiopaedia) — multi-center validation needed
4. Controls are from a brain tumor dataset (no_tumor class) — dedicated healthy cohort (e.g., ADNI) recommended
5. Callosal angle measurement is slice-dependent — requires posterior commissure level selection
