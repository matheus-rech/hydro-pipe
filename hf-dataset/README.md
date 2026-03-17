---
license: cc-by-nc-sa-4.0
task_categories:
  - image-segmentation
  - image-classification
tags:
  - medical
  - brain-mri
  - hydrocephalus
  - nph
  - evans-index
  - neurosurgery
  - radiology
size_categories:
  - 1K<n<10K
language:
  - en
pretty_name: HydroMorph NPH Brain MRI Dataset
---

# HydroMorph NPH Brain MRI Dataset

Brain MRI and CT images for Normal Pressure Hydrocephalus (NPH) Evans Index measurement research.

## Dataset Description

- **9 confirmed iNPH cases** (1,202 images) from Radiopaedia, across CT, T1, T2, FLAIR sequences
- **15 healthy brain MRI controls** from [Brain-Tumor-Classification-MRI](https://huggingface.co/datasets/RyanChen1209/Brain-Tumor-Classification-MRI) (no_tumor class, MIT license)
- **1 detailed case** (155 images, 7 MRI series) with manual callosal angle annotation (ground truth: 54.76°)

## Structure

```
dataset/
├── nph/
│   ├── case-13-detailed/          # 155 images, 7 series (FLAIR, T1, T2, T2*, Coronal T2 ×2, Sagittal)
│   ├── normal-pressure-hydrocephalus/   # 22 images
│   ├── normal-pressure-hydrocephalus-2/ # 4 images
│   ├── normal-pressure-hydrocephalus-8/ # 72 images
│   ├── normal-pressure-hydrocephalus-9/ # 177 images
│   ├── normal-pressure-hydrocephalus-12/ # 221 images
│   ├── normal-pressure-hydrocephalus-23/ # 353 images
│   ├── normal-pressure-hydrocephalus-36/ # 195 images
│   └── case-1/                     # 3 images
├── controls/
│   └── Tr-no_*.jpg                 # 15 healthy axial brain MRI
└── ground_truth/
    ├── labels.json                 # Case metadata + findings
    └── viewer_data.json            # Radiopaedia viewer data for case-13
```

## Usage

```python
from huggingface_hub import snapshot_download
snapshot_download("mmrech/hydromorph-nph", local_dir="./dataset")
```

## Associated Code

- GitHub: [mmrech/hydromorph](https://github.com/mmrech/hydromorph)
- Dashboard: [HuggingFace Space](https://huggingface.co/spaces/mmrech/hydromorph-dashboard)

## Citation

```bibtex
@inproceedings{rech2026hydromorph,
  title={HydroMorph: AI-Assisted Automated Evans Index Measurement},
  author={Rech, Matheus Machado},
  booktitle={Hydrocephalus 2026 World Congress},
  year={2026}
}
```

## License

- NPH images: CC BY-NC-SA (Radiopaedia)
- Control images: MIT (Brain-Tumor-Classification-MRI)
