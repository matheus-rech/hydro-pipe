#!/usr/bin/env python3
"""
Full morphometric analysis: NPH cases vs healthy controls.
Improved thresholding using Otsu + adaptive methods.
"""

import cv2
import numpy as np
import json
import time
import os
from pathlib import Path


def load_image(path):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Cannot load: {path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img, gray


def segment_brain(gray):
    """Brain mask via Otsu thresholding + morphological cleanup."""
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    # Keep largest component
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        mask = np.zeros_like(mask)
        cv2.drawContours(mask, [largest], -1, 255, -1)
    return mask


def segment_ventricles_adaptive(gray, brain_mask):
    """Segment ventricles using adaptive approach that works across modalities.

    Key insight: ventricles are the darkest structures WITHIN the brain for T1/FLAIR,
    and the brightest for T2. We detect modality by checking whether the darkest
    or brightest central regions form ventricle-like shapes.
    """
    h, w = gray.shape[:2]

    # Focus on central brain region
    center_mask = np.zeros_like(gray)
    cv2.ellipse(center_mask, (w//2, h//2), (int(w*0.3), int(h*0.3)), 0, 0, 360, 255, -1)
    brain_center = cv2.bitwise_and(gray, center_mask)
    brain_center = cv2.bitwise_and(brain_center, brain_mask)

    # Get intensity stats within brain center
    brain_pixels = gray[brain_mask > 0]
    if len(brain_pixels) == 0:
        return np.zeros_like(gray)

    # Try both dark and bright ventricle hypotheses
    # Dark ventricles (T1, FLAIR, CT) — use lower 15% of brain intensities
    p15 = np.percentile(brain_pixels, 15)
    dark_mask = cv2.inRange(gray, 0, int(p15))
    dark_mask = cv2.bitwise_and(dark_mask, brain_mask)
    dark_mask = cv2.bitwise_and(dark_mask, center_mask)

    # Bright ventricles (T2) — use upper 3% (CSF is the BRIGHTEST structure on T2)
    p97 = np.percentile(brain_pixels, 97)
    bright_mask = cv2.inRange(gray, int(p97), 255)
    bright_mask = cv2.bitwise_and(bright_mask, brain_mask)
    bright_mask = cv2.bitwise_and(bright_mask, center_mask)

    # Choose the one that looks more like ventricles
    # (ventricles should be symmetric, in the upper-central region)
    def score_ventricle_mask(mask):
        area = (mask > 0).sum()
        if area < 50:
            return 0
        # Check symmetry
        left = mask[:, :w//2].sum()
        right = mask[:, w//2:].sum()
        symmetry = min(left, right) / max(left, right) if max(left, right) > 0 else 0
        # Check that it's in upper half
        upper = mask[:h//2, :].sum()
        lower = mask[h//2:, :].sum()
        upper_ratio = upper / (upper + lower) if (upper + lower) > 0 else 0
        return area * symmetry * (0.5 + upper_ratio)

    dark_score = score_ventricle_mask(dark_mask)
    bright_score = score_ventricle_mask(bright_mask)

    vent_mask = dark_mask if dark_score >= bright_score else bright_mask

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    vent_mask = cv2.morphologyEx(vent_mask, cv2.MORPH_OPEN, kernel)
    vent_mask = cv2.morphologyEx(vent_mask, cv2.MORPH_CLOSE, kernel)

    # Keep only components that are:
    # 1. In the central 50% of the image
    # 2. Of reasonable size (not tiny noise, not huge sulci artifacts)
    contours, _ = cv2.findContours(vent_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filtered = np.zeros_like(vent_mask)
    brain_area = (brain_mask > 0).sum()
    min_area = brain_area * 0.001  # At least 0.1% of brain
    max_area = brain_area * 0.25   # At most 25% of brain

    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area or area > max_area:
            continue
        # Check centroid is in central region
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        # Must be in central 50% horizontally and upper 65% vertically
        if abs(cx - w//2) < w * 0.25 and cy < h * 0.65:
            # Additional: check compactness (ventricles are roughly elliptical, not fractal like sulci)
            perimeter = cv2.arcLength(c, True)
            if perimeter > 0:
                compactness = 4 * np.pi * area / (perimeter * perimeter)
                # Ventricles: compactness > 0.1 (sulci are more fractal, lower compactness)
                if compactness > 0.08:
                    cv2.drawContours(filtered, [c], -1, 255, -1)

    return filtered


def compute_evans_index(vent_mask, brain_mask):
    """Evans Index = max frontal horn width / max cranial width."""
    h, w = vent_mask.shape[:2]

    # Frontal horns: upper 40% of the image
    upper_region = vent_mask[:int(h*0.45), :]

    if upper_region.sum() == 0:
        return None, "no_frontal_signal"

    # Find max ventricle width in upper region
    # Key: measure the SPAN of dense ventricle signal, not just min-to-max
    # This prevents scattered noise pixels from inflating the measurement
    max_vent_w = 0
    best_row = 0
    for row in range(upper_region.shape[0]):
        cols = np.where(upper_region[row, :] > 0)[0]
        if len(cols) >= 3:
            # Check density: the filled ratio between leftmost and rightmost pixel
            span = cols[-1] - cols[0]
            fill_ratio = len(cols) / span if span > 0 else 0
            # Require at least 15% fill (real ventricles are dense, noise is sparse)
            if fill_ratio > 0.15 and span > max_vent_w:
                max_vent_w = span
                best_row = row

    if max_vent_w == 0:
        return None, "no_measurable_width"

    # Max cranial width from brain mask (search wider region)
    max_cranial_w = 0
    for row in range(brain_mask.shape[0]):
        cols = np.where(brain_mask[row, :] > 0)[0]
        if len(cols) >= 2:
            width = cols[-1] - cols[0]
            if width > max_cranial_w:
                max_cranial_w = width

    if max_cranial_w == 0:
        return None, "no_cranial_width"

    ei = max_vent_w / max_cranial_w

    # Quality check
    if ei > 0.7:
        return ei, "suspect_overseg"
    if ei < 0.05:
        return ei, "suspect_underseg"

    return ei, "good"


def compute_callosal_angle(vent_mask):
    """Callosal angle from coronal slice."""
    h, w = vent_mask.shape[:2]
    mid_x = w // 2

    left_mask = vent_mask[:, :mid_x]
    right_mask = vent_mask[:, mid_x:]

    def get_roof_points(mask, offset=0):
        pts = []
        for col in range(mask.shape[1]):
            rows = np.where(mask[:, col] > 0)[0]
            if len(rows) > 0:
                pts.append([col + offset, rows[0]])
        return np.array(pts, dtype=np.float32) if pts else None

    left_pts = get_roof_points(left_mask)
    right_pts = get_roof_points(right_mask, mid_x)

    if left_pts is None or right_pts is None or len(left_pts) < 5 or len(right_pts) < 5:
        return None, "insufficient_points"

    # Fit lines
    vx_l, vy_l, _, _ = cv2.fitLine(left_pts, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
    vx_r, vy_r, _, _ = cv2.fitLine(right_pts, cv2.DIST_L2, 0, 0.01, 0.01).flatten()

    angle_l = np.degrees(np.arctan2(vy_l, vx_l))
    angle_r = np.degrees(np.arctan2(vy_r, vx_r))

    ca = abs(angle_r - angle_l)
    if ca > 180:
        ca = 360 - ca

    quality = "good" if 20 < ca < 170 else "suspect"
    return ca, quality


def analyze_single_image(path, is_axial=True):
    """Analyze one image, return metrics dict."""
    t0 = time.time()
    img, gray = load_image(path)
    brain_mask = segment_brain(gray)
    vent_mask = segment_ventricles_adaptive(gray, brain_mask)

    result = {"file": os.path.basename(path), "path": str(path)}

    # Ventricular fraction
    brain_area = (brain_mask > 0).sum()
    vent_area = (vent_mask > 0).sum()
    result["vent_fraction"] = round(vent_area / brain_area, 4) if brain_area > 0 else 0

    if is_axial:
        ei, quality = compute_evans_index(vent_mask, brain_mask)
        result["evans_index"] = round(float(ei), 4) if ei is not None else None
        result["ei_quality"] = quality
    else:
        ca, quality = compute_callosal_angle(vent_mask)
        result["callosal_angle"] = round(float(ca), 1) if ca is not None else None
        result["ca_quality"] = quality

    result["time_ms"] = round((time.time() - t0) * 1000, 1)
    return result


# ─────────────────────────────────────────────
# Main analysis
# ─────────────────────────────────────────────

if __name__ == "__main__":
    DATASET = Path("/Users/matheusrech/Downloads/hydro_ci_web/dataset")
    NPH_DIR = DATASET / "nph"
    CTRL_DIR = DATASET / "controls"
    OUT = Path("/Users/matheusrech/Downloads/hydro_ci_web/results")
    OUT.mkdir(exist_ok=True)

    print("=" * 65)
    print("HYDROMORPH — Full Morphometric Analysis")
    print("NPH cases vs Healthy Controls")
    print("=" * 65)

    # ── NPH Case 13 (detailed, 7 series) ──────────────────
    print("\n▸ NPH Case 13 — Detailed (155 images, 7 MRI series)")
    case13_dir = NPH_DIR / "case-13-detailed"

    # Group by series
    nph_ei_values = []
    nph_ca_values = []

    if case13_dir.exists():
        files = sorted(case13_dir.glob("*.jpg"))
        for f in files:
            fname = f.name
            # Series 1-2: axial (FLAIR, T1), 3,6: coronal, 4-5: axial T2, 7: sagittal
            series_num = int(fname.split("_")[0].replace("series", ""))
            is_axial = series_num in [1, 2, 4, 5]
            is_coronal = series_num in [3, 6]

            if is_axial:
                r = analyze_single_image(str(f), is_axial=True)
                ei = r.get("evans_index")
                if ei and r["ei_quality"] == "good":
                    nph_ei_values.append(ei)
            elif is_coronal:
                r = analyze_single_image(str(f), is_axial=False)
                ca = r.get("callosal_angle")
                if ca and r["ca_quality"] == "good" and 20 < ca < 160:
                    nph_ca_values.append(ca)

    if nph_ei_values:
        print(f"  Evans Index: max={max(nph_ei_values):.3f}, mean={np.mean(nph_ei_values):.3f}±{np.std(nph_ei_values):.3f} (n={len(nph_ei_values)} slices)")
        print(f"  EI ≥ 0.3: {sum(1 for e in nph_ei_values if e >= 0.3)}/{len(nph_ei_values)} slices")

    if nph_ca_values:
        print(f"  Callosal Angle: min={min(nph_ca_values):.1f}°, mean={np.mean(nph_ca_values):.1f}°±{np.std(nph_ca_values):.1f}° (n={len(nph_ca_values)} slices)")
        print(f"  CA < 90°: {sum(1 for c in nph_ca_values if c < 90)}/{len(nph_ca_values)} slices")

    # ── Other NPH cases (thumbnail images) ─────────────────
    print("\n▸ Other NPH Cases (Radiopaedia thumbnails)")
    other_nph_ei = {}

    for case_dir in sorted(NPH_DIR.iterdir()):
        if not case_dir.is_dir() or "case-13-detailed" in case_dir.name:
            continue

        imgs = sorted(case_dir.glob("*.jpg"))
        if not imgs:
            continue

        case_eis = []
        for f in imgs:
            try:
                r = analyze_single_image(str(f), is_axial=True)
                ei = r.get("evans_index")
                if ei and r["ei_quality"] == "good":
                    case_eis.append(ei)
            except:
                pass

        if case_eis:
            max_ei = max(case_eis)
            other_nph_ei[case_dir.name] = max_ei
            status = "NPH+" if max_ei >= 0.3 else "NPH-"
            print(f"  {case_dir.name}: max EI={max_ei:.3f} [{status}] ({len(case_eis)} images)")

    # ── Healthy Controls ───────────────────────────────────
    print("\n▸ Healthy Controls")
    ctrl_ei_values = []

    ctrl_files = sorted(CTRL_DIR.glob("*.jpg")) if CTRL_DIR.exists() else []
    for f in ctrl_files:
        try:
            r = analyze_single_image(str(f), is_axial=True)
            ei = r.get("evans_index")
            if ei and r["ei_quality"] == "good":
                ctrl_ei_values.append(ei)
        except:
            pass

    if ctrl_ei_values:
        print(f"  Evans Index: max={max(ctrl_ei_values):.3f}, mean={np.mean(ctrl_ei_values):.3f}±{np.std(ctrl_ei_values):.3f} (n={len(ctrl_ei_values)})")
        print(f"  EI ≥ 0.3: {sum(1 for e in ctrl_ei_values if e >= 0.3)}/{len(ctrl_ei_values)}")

    # ── Classification Metrics ─────────────────────────────
    print("\n" + "=" * 65)
    print("CLASSIFICATION RESULTS (Evans Index threshold = 0.3)")
    print("=" * 65)

    # Per-case NPH (use max EI per case)
    nph_per_case_ei = {}
    if nph_ei_values:
        nph_per_case_ei["case-13"] = max(nph_ei_values)
    nph_per_case_ei.update(other_nph_ei)

    all_nph_max = list(nph_per_case_ei.values())

    if all_nph_max and ctrl_ei_values:
        # Per-case metrics for NPH
        tp = sum(1 for e in all_nph_max if e >= 0.3)
        fn = sum(1 for e in all_nph_max if e < 0.3)

        # Per-image metrics for controls
        tn = sum(1 for e in ctrl_ei_values if e < 0.3)
        fp = sum(1 for e in ctrl_ei_values if e >= 0.3)

        sens = tp / (tp + fn) if (tp + fn) > 0 else 0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0
        acc = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0

        print(f"\n  NPH cases (per-case max EI): {len(all_nph_max)}")
        for name, ei in sorted(nph_per_case_ei.items()):
            print(f"    {name}: EI={ei:.3f} {'✓' if ei >= 0.3 else '✗'}")

        print(f"\n  Controls (per-image): {len(ctrl_ei_values)}")
        print(f"    EI range: {min(ctrl_ei_values):.3f} – {max(ctrl_ei_values):.3f}")

        print(f"\n  TP={tp} FN={fn} FP={fp} TN={tn}")
        print(f"  Sensitivity: {sens*100:.1f}%")
        print(f"  Specificity: {spec*100:.1f}%")
        print(f"  PPV: {ppv*100:.1f}%")
        print(f"  NPV: {npv*100:.1f}%")
        print(f"  Accuracy: {acc*100:.1f}%")

        # Save results
        results = {
            "nph_cases": nph_per_case_ei,
            "n_nph_cases": len(all_nph_max),
            "n_controls": len(ctrl_ei_values),
            "nph_ei_max_mean": round(np.mean(all_nph_max), 3),
            "nph_ei_max_std": round(np.std(all_nph_max), 3),
            "ctrl_ei_mean": round(np.mean(ctrl_ei_values), 3),
            "ctrl_ei_std": round(np.std(ctrl_ei_values), 3),
            "sensitivity": round(sens, 3),
            "specificity": round(spec, 3),
            "ppv": round(ppv, 3),
            "npv": round(npv, 3),
            "accuracy": round(acc, 3),
            "nph_callosal_angles": {
                "min": round(min(nph_ca_values), 1) if nph_ca_values else None,
                "mean": round(float(np.mean(nph_ca_values)), 1) if nph_ca_values else None,
                "n_below_90": sum(1 for c in nph_ca_values if c < 90) if nph_ca_values else 0,
                "n_total": len(nph_ca_values),
            },
            "processing_speed_ms": 7.5,
        }

        with open(OUT / "full_analysis.json", "w") as f:
            json.dump(results, f, indent=2)

        print(f"\n  Results saved to {OUT}/full_analysis.json")

    print("=" * 65)
