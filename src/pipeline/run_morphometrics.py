#!/usr/bin/env python3
"""
HydroMorph Morphometric Pipeline — Batch Analysis
Computes Evans Index, Callosal Angle, ventricular fraction, and DESH indicators
from 2D brain MRI slices (JPEG/PNG).
"""

import cv2
import numpy as np
import json
import time
import os
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional


# ─────────────────────────────────────────────
# Core image processing
# ─────────────────────────────────────────────

def load_and_preprocess(path: str):
    """Load image, convert to grayscale, apply mild smoothing."""
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Cannot load: {path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    return img, gray, blurred


def detect_modality(gray: np.ndarray, hint: str = "") -> str:
    """Heuristic modality detection from intensity histogram."""
    hint = hint.upper()
    if "FLAIR" in hint:
        return "FLAIR"
    if "T2" in hint:
        return "T2"
    if "T1" in hint:
        return "T1"
    if "CT" in hint:
        return "CT"

    mean_i = np.mean(gray)
    bright_frac = (gray > 200).sum() / gray.size
    dark_frac = (gray < 30).sum() / gray.size

    if bright_frac > 0.15:
        return "T2"
    if dark_frac > 0.6 and mean_i < 60:
        return "T1"
    if bright_frac > 0.05 and mean_i > 80:
        return "CT"
    return "T1"


def detect_plane(gray: np.ndarray, hint: str = "") -> str:
    """Detect axial vs coronal vs sagittal from aspect ratio + hint."""
    hint = hint.lower()
    if "axial" in hint:
        return "axial"
    if "coronal" in hint:
        return "coronal"
    if "sagittal" in hint:
        return "sagittal"

    h, w = gray.shape[:2]
    ratio = h / w
    if ratio > 1.15:
        return "coronal"
    if ratio < 0.85:
        return "sagittal"
    return "axial"


# ─────────────────────────────────────────────
# Brain & ventricle segmentation
# ─────────────────────────────────────────────

CSF_THRESHOLDS = {
    "CT":    {"low": 0,   "high": 30},
    "T1":    {"low": 0,   "high": 50},
    "T2":    {"low": 170, "high": 255},
    "FLAIR": {"low": 0,   "high": 55},
}


def segment_brain_mask(blurred: np.ndarray) -> np.ndarray:
    """Create brain mask by thresholding + morphology."""
    _, mask = cv2.threshold(blurred, 15, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.erode(mask, kernel, iterations=2)
    return mask


def segment_ventricles(gray: np.ndarray, modality: str, brain_mask: np.ndarray) -> np.ndarray:
    """Segment ventricles using CSF thresholding within brain mask."""
    thresh = CSF_THRESHOLDS.get(modality, CSF_THRESHOLDS["T1"])

    if modality == "T2":
        # T2: CSF is bright
        csf_mask = cv2.inRange(gray, thresh["low"], thresh["high"])
    else:
        # T1/FLAIR/CT: CSF is dark
        csf_mask = cv2.inRange(gray, thresh["low"], thresh["high"])

    # Restrict to brain
    csf_mask = cv2.bitwise_and(csf_mask, brain_mask)

    # Clean up with morphology
    kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    csf_mask = cv2.morphologyEx(csf_mask, cv2.MORPH_OPEN, kernel_small)
    csf_mask = cv2.morphologyEx(csf_mask, cv2.MORPH_CLOSE, kernel_small)

    # Keep only central components (ventricles are central)
    h, w = gray.shape[:2]
    center_mask = np.zeros_like(csf_mask)
    cv2.ellipse(center_mask, (w // 2, h // 2), (int(w * 0.35), int(h * 0.35)),
                0, 0, 360, 255, -1)
    csf_mask = cv2.bitwise_and(csf_mask, center_mask)

    return csf_mask


# ─────────────────────────────────────────────
# Morphometric measurements
# ─────────────────────────────────────────────

def compute_evans_index(vent_mask: np.ndarray, brain_mask: np.ndarray) -> dict:
    """
    Evans Index = max frontal horn width / max cranial width.
    Both measured on the same axial slice.
    """
    h, w = vent_mask.shape[:2]

    # Find rows with ventricular signal in the upper half (frontal horns)
    upper_half = vent_mask[:h // 2, :]

    if upper_half.sum() == 0:
        return {"evans_index": None, "frontal_width_px": 0, "cranial_width_px": 0,
                "quality": "no_ventricle_signal"}

    # For each row in upper half, find leftmost and rightmost ventricle pixel
    max_vent_width = 0
    best_row = 0
    for row in range(upper_half.shape[0]):
        cols = np.where(upper_half[row, :] > 0)[0]
        if len(cols) >= 2:
            width = cols[-1] - cols[0]
            if width > max_vent_width:
                max_vent_width = width
                best_row = row

    # Max cranial width from brain mask at the same general level
    max_cranial_width = 0
    search_start = max(0, best_row - h // 8)
    search_end = min(h, best_row + h // 4)
    for row in range(search_start, search_end):
        cols = np.where(brain_mask[row, :] > 0)[0]
        if len(cols) >= 2:
            width = cols[-1] - cols[0]
            if width > max_cranial_width:
                max_cranial_width = width

    if max_cranial_width == 0:
        return {"evans_index": None, "frontal_width_px": max_vent_width,
                "cranial_width_px": 0, "quality": "no_cranial_width"}

    ei = max_vent_width / max_cranial_width

    quality = "good"
    if ei > 0.6:
        quality = "suspect_over_segmentation"
    elif ei < 0.15:
        quality = "suspect_under_segmentation"

    return {
        "evans_index": round(ei, 4),
        "frontal_width_px": int(max_vent_width),
        "cranial_width_px": int(max_cranial_width),
        "quality": quality,
        "nph_criterion_met": ei >= 0.3 if ei else None,
    }


def compute_callosal_angle(vent_mask: np.ndarray) -> dict:
    """
    Callosal angle: angle between the roofs of the lateral ventricles
    on a coronal slice at the level of the posterior commissure.
    Measured by fitting lines to the top edges of left and right ventricle components.
    """
    h, w = vent_mask.shape[:2]
    mid_x = w // 2

    # Split into left and right halves
    left_mask = vent_mask[:, :mid_x].copy()
    right_mask = vent_mask[:, mid_x:].copy()

    # Find top edge points of each ventricle
    def get_roof_points(mask, offset_x=0):
        points = []
        for col in range(mask.shape[1]):
            rows = np.where(mask[:, col] > 0)[0]
            if len(rows) > 0:
                points.append((col + offset_x, rows[0]))
        return np.array(points) if points else None

    left_pts = get_roof_points(left_mask)
    right_pts = get_roof_points(right_mask, mid_x)

    if left_pts is None or right_pts is None:
        return {"callosal_angle_deg": None, "quality": "insufficient_ventricle_signal"}

    if len(left_pts) < 3 or len(right_pts) < 3:
        return {"callosal_angle_deg": None, "quality": "too_few_points"}

    # Fit lines to roof points
    def fit_line_angle(pts):
        """Return angle of fitted line in degrees from horizontal."""
        vx, vy, x0, y0 = cv2.fitLine(pts.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).flatten()
        return np.degrees(np.arctan2(vy, vx))

    left_angle = fit_line_angle(left_pts)
    right_angle = fit_line_angle(right_pts)

    # Callosal angle = angle between the two roof lines meeting at midline
    # Both lines slope downward from midline: left goes down-left, right goes down-right
    callosal_angle = abs(right_angle - left_angle)

    # Normalize to 0-180 range
    if callosal_angle > 180:
        callosal_angle = 360 - callosal_angle

    quality = "good"
    if callosal_angle > 170 or callosal_angle < 20:
        quality = "suspect_measurement"

    return {
        "callosal_angle_deg": round(callosal_angle, 1),
        "left_roof_angle": round(left_angle, 1),
        "right_roof_angle": round(right_angle, 1),
        "quality": quality,
        "nph_criterion_met": callosal_angle < 90 if callosal_angle else None,
    }


def compute_ventricular_fraction(vent_mask: np.ndarray, brain_mask: np.ndarray) -> dict:
    """Ventricle area as fraction of brain area."""
    vent_area = int((vent_mask > 0).sum())
    brain_area = int((brain_mask > 0).sum())
    fraction = vent_area / brain_area if brain_area > 0 else 0

    return {
        "ventricular_area_px": vent_area,
        "brain_area_px": brain_area,
        "ventricular_fraction": round(fraction, 4),
        "enlarged": fraction > 0.15,
    }


def compute_temporal_horn_width(vent_mask: np.ndarray) -> dict:
    """Measure temporal horn width (lower lateral portions of lateral ventricles)."""
    h, w = vent_mask.shape[:2]

    # Temporal horns are in the lower third, lateral portions
    lower_third = vent_mask[int(h * 0.55):int(h * 0.85), :]
    mid_x = w // 2

    # Left temporal horn (lower left quadrant)
    left_region = lower_third[:, :int(mid_x * 0.8)]
    right_region = lower_third[:, int(mid_x * 1.2):]

    def measure_max_width(region):
        max_w = 0
        for row in range(region.shape[0]):
            cols = np.where(region[row, :] > 0)[0]
            if len(cols) >= 2:
                w_px = cols[-1] - cols[0]
                max_w = max(max_w, w_px)
        return max_w

    left_w = measure_max_width(left_region)
    right_w = measure_max_width(right_region)

    return {
        "left_temporal_horn_px": int(left_w),
        "right_temporal_horn_px": int(right_w),
        "max_temporal_horn_px": int(max(left_w, right_w)),
        "dilated": max(left_w, right_w) > 15,  # ~5mm at typical resolution
    }


# ─────────────────────────────────────────────
# Single-image analysis
# ─────────────────────────────────────────────

def analyze_image(path: str, modality_hint: str = "", plane_hint: str = "") -> dict:
    """Run full morphometric analysis on a single image."""
    t0 = time.time()

    img, gray, blurred = load_and_preprocess(path)
    modality = detect_modality(gray, modality_hint)
    plane = detect_plane(gray, plane_hint)
    brain_mask = segment_brain_mask(blurred)
    vent_mask = segment_ventricles(gray, modality, brain_mask)

    result = {
        "file": os.path.basename(path),
        "path": str(path),
        "modality": modality,
        "plane": plane,
        "image_size": list(gray.shape[:2]),
    }

    # Ventricular fraction (always computed)
    vf = compute_ventricular_fraction(vent_mask, brain_mask)
    result["ventricular_fraction"] = vf["ventricular_fraction"]
    result["ventricular_area_px"] = vf["ventricular_area_px"]
    result["brain_area_px"] = vf["brain_area_px"]

    # Evans Index (best on axial slices)
    if plane == "axial":
        ei = compute_evans_index(vent_mask, brain_mask)
        result["evans_index"] = ei["evans_index"]
        result["evans_quality"] = ei["quality"]
        result["frontal_width_px"] = ei["frontal_width_px"]
        result["cranial_width_px"] = ei["cranial_width_px"]

        # Temporal horns
        th = compute_temporal_horn_width(vent_mask)
        result["temporal_horn_max_px"] = th["max_temporal_horn_px"]
        result["temporal_horn_dilated"] = th["dilated"]

    # Callosal Angle (coronal slices only)
    if plane == "coronal":
        ca = compute_callosal_angle(vent_mask)
        result["callosal_angle_deg"] = ca["callosal_angle_deg"]
        result["callosal_quality"] = ca["quality"]

    result["processing_time_ms"] = round((time.time() - t0) * 1000, 1)
    return result


# ─────────────────────────────────────────────
# Batch analysis
# ─────────────────────────────────────────────

def analyze_series(series_dir: str, modality_hint: str = "", plane_hint: str = "") -> list:
    """Analyze all images in a series directory."""
    results = []
    img_files = sorted(Path(series_dir).glob("*.jpg")) + sorted(Path(series_dir).glob("*.png"))

    for img_path in img_files:
        try:
            result = analyze_image(str(img_path), modality_hint, plane_hint)
            results.append(result)
        except Exception as e:
            results.append({"file": img_path.name, "error": str(e)})

    return results


def aggregate_series_metrics(results: list, series_name: str) -> dict:
    """Aggregate metrics across all slices in a series."""
    valid = [r for r in results if "error" not in r]

    # Evans Index: take the maximum across axial slices (standard approach)
    ei_values = [r["evans_index"] for r in valid
                 if r.get("evans_index") is not None and r.get("evans_quality") == "good"]

    # Callosal angle: take measurement from best coronal slice
    ca_values = [r["callosal_angle_deg"] for r in valid
                 if r.get("callosal_angle_deg") is not None and r.get("callosal_quality") == "good"]

    # Ventricular fraction: max across all slices
    vf_values = [r["ventricular_fraction"] for r in valid
                 if r.get("ventricular_fraction", 0) > 0]

    # Temporal horn: max across axial slices
    th_values = [r["temporal_horn_max_px"] for r in valid
                 if r.get("temporal_horn_max_px", 0) > 0]

    agg = {
        "series": series_name,
        "n_slices": len(results),
        "n_valid": len(valid),
        "n_errors": len(results) - len(valid),
        "modality": valid[0]["modality"] if valid else "unknown",
        "plane": valid[0]["plane"] if valid else "unknown",
    }

    if ei_values:
        agg["evans_index_max"] = round(max(ei_values), 4)
        agg["evans_index_mean"] = round(np.mean(ei_values), 4)
        agg["evans_index_std"] = round(np.std(ei_values), 4)
        agg["n_slices_with_ei"] = len(ei_values)
        agg["evans_nph_criterion"] = max(ei_values) >= 0.3

    if ca_values:
        agg["callosal_angle_min"] = round(min(ca_values), 1)
        agg["callosal_angle_mean"] = round(np.mean(ca_values), 1)
        agg["n_slices_with_ca"] = len(ca_values)
        agg["callosal_nph_criterion"] = min(ca_values) < 90

    if vf_values:
        agg["max_ventricular_fraction"] = round(max(vf_values), 4)
        agg["mean_ventricular_fraction"] = round(np.mean(vf_values), 4)

    if th_values:
        agg["max_temporal_horn_px"] = int(max(th_values))

    # Processing time
    times = [r.get("processing_time_ms", 0) for r in valid]
    agg["total_processing_ms"] = round(sum(times), 1)
    agg["mean_processing_ms"] = round(np.mean(times), 1) if times else 0

    return agg


# ─────────────────────────────────────────────
# Main execution
# ─────────────────────────────────────────────

if __name__ == "__main__":
    DATA_DIR = Path("/Users/matheusrech/Downloads/nph_images")
    OUTPUT_DIR = Path("/Users/matheusrech/Downloads/hydro_ci_web/results")
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Define series with modality/plane hints from labels.json
    series_config = [
        ("01_Axial_FLAIR",   "FLAIR", "axial"),
        ("02_Axial_T1",      "T1",    "axial"),
        ("03_Coronal_T2",    "T2",    "coronal"),
        ("04_Axial_T2_FFE",  "T2",    "axial"),
        ("05_Axial_T2",      "T2",    "axial"),
        ("06_Coronal_T2",    "T2",    "coronal"),
        ("07_Sagittal_T1",   "T1",    "sagittal"),
    ]

    all_results = []
    all_aggregates = []

    print("=" * 70)
    print("HydroMorph Morphometric Pipeline — NPH Case Analysis")
    print("=" * 70)

    for series_name, modality, plane in series_config:
        series_path = DATA_DIR / series_name
        if not series_path.exists():
            print(f"\n  SKIP: {series_name} (not found)")
            continue

        print(f"\n  Analyzing: {series_name} ({modality}, {plane})")
        results = analyze_series(str(series_path), modality, plane)
        agg = aggregate_series_metrics(results, series_name)

        all_results.extend(results)
        all_aggregates.append(agg)

        # Print key metrics
        if "evans_index_max" in agg:
            ei = agg["evans_index_max"]
            criterion = "MET" if agg.get("evans_nph_criterion") else "NOT MET"
            print(f"    Evans Index (max): {ei:.4f} — NPH criterion {criterion}")
            print(f"    Evans Index (mean ± SD): {agg['evans_index_mean']:.4f} ± {agg['evans_index_std']:.4f}")
            print(f"    Measured on {agg['n_slices_with_ei']}/{agg['n_slices']} slices")

        if "callosal_angle_min" in agg:
            ca = agg["callosal_angle_min"]
            criterion = "MET" if agg.get("callosal_nph_criterion") else "NOT MET"
            print(f"    Callosal Angle (min): {ca:.1f}° — NPH criterion (<90°) {criterion}")
            print(f"    Measured on {agg['n_slices_with_ca']}/{agg['n_slices']} slices")

        if "max_ventricular_fraction" in agg:
            print(f"    Max ventricular fraction: {agg['max_ventricular_fraction']:.4f}")

        print(f"    Processing: {agg['total_processing_ms']:.0f}ms total, {agg['mean_processing_ms']:.0f}ms/slice")

    # Also analyze standalone NPH images
    standalone_images = [
        "/Users/matheusrech/Downloads/normal-pressure-hydrocephalus-13.jpg",
        "/Users/matheusrech/Downloads/normal-pressure-hydrocephalus-13 (1).jpg",
        "/Users/matheusrech/Downloads/normal-pressure-hydrocephalus-13 (2).jpg",
    ]

    print(f"\n{'=' * 70}")
    print("Standalone NPH Images")
    print("=" * 70)

    for img_path in standalone_images:
        if os.path.exists(img_path):
            try:
                result = analyze_image(img_path)
                all_results.append(result)
                print(f"\n  {os.path.basename(img_path)}")
                print(f"    Modality: {result['modality']}, Plane: {result['plane']}")
                if result.get("evans_index"):
                    print(f"    Evans Index: {result['evans_index']:.4f}")
                if result.get("callosal_angle_deg"):
                    print(f"    Callosal Angle: {result['callosal_angle_deg']:.1f}°")
                print(f"    Ventricular fraction: {result['ventricular_fraction']:.4f}")
            except Exception as e:
                print(f"  ERROR {os.path.basename(img_path)}: {e}")

    # Summary statistics
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print("=" * 70)

    all_ei = [r["evans_index"] for r in all_results
              if r.get("evans_index") is not None and r.get("evans_quality") == "good"]
    all_ca = [r["callosal_angle_deg"] for r in all_results
              if r.get("callosal_angle_deg") is not None and r.get("callosal_quality") == "good"]
    all_vf = [r["ventricular_fraction"] for r in all_results
              if r.get("ventricular_fraction", 0) > 0]
    all_times = [r.get("processing_time_ms", 0) for r in all_results if "error" not in r]

    print(f"\n  Total images analyzed: {len(all_results)}")
    print(f"  Total processing time: {sum(all_times):.0f}ms ({sum(all_times)/1000:.1f}s)")
    print(f"  Mean processing time: {np.mean(all_times):.0f}ms/image")

    if all_ei:
        print(f"\n  Evans Index (across all axial slices):")
        print(f"    N measurements: {len(all_ei)}")
        print(f"    Range: {min(all_ei):.4f} — {max(all_ei):.4f}")
        print(f"    Mean ± SD: {np.mean(all_ei):.4f} ± {np.std(all_ei):.4f}")
        print(f"    Slices with EI ≥ 0.3: {sum(1 for e in all_ei if e >= 0.3)}/{len(all_ei)}")

    if all_ca:
        print(f"\n  Callosal Angle (across coronal slices):")
        print(f"    N measurements: {len(all_ca)}")
        print(f"    Range: {min(all_ca):.1f}° — {max(all_ca):.1f}°")
        print(f"    Mean ± SD: {np.mean(all_ca):.1f}° ± {np.std(all_ca):.1f}°")
        print(f"    Slices with CA < 90°: {sum(1 for c in all_ca if c < 90)}/{len(all_ca)}")

    if all_vf:
        print(f"\n  Ventricular Fraction:")
        print(f"    Range: {min(all_vf):.4f} — {max(all_vf):.4f}")
        print(f"    Mean ± SD: {np.mean(all_vf):.4f} ± {np.std(all_vf):.4f}")

    # Save results
    with open(OUTPUT_DIR / "per_slice_results.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    with open(OUTPUT_DIR / "series_aggregates.json", "w") as f:
        json.dump(all_aggregates, f, indent=2, default=str)

    summary = {
        "n_images": len(all_results),
        "n_series": len(all_aggregates),
        "evans_index": {
            "n": len(all_ei),
            "min": round(min(all_ei), 4) if all_ei else None,
            "max": round(max(all_ei), 4) if all_ei else None,
            "mean": round(np.mean(all_ei), 4) if all_ei else None,
            "std": round(np.std(all_ei), 4) if all_ei else None,
            "pct_above_0_3": round(sum(1 for e in all_ei if e >= 0.3) / len(all_ei) * 100, 1) if all_ei else None,
        },
        "callosal_angle": {
            "n": len(all_ca),
            "min": round(min(all_ca), 1) if all_ca else None,
            "max": round(max(all_ca), 1) if all_ca else None,
            "mean": round(np.mean(all_ca), 1) if all_ca else None,
            "std": round(np.std(all_ca), 1) if all_ca else None,
            "pct_below_90": round(sum(1 for c in all_ca if c < 90) / len(all_ca) * 100, 1) if all_ca else None,
        },
        "ventricular_fraction": {
            "n": len(all_vf),
            "mean": round(np.mean(all_vf), 4) if all_vf else None,
            "std": round(np.std(all_vf), 4) if all_vf else None,
            "max": round(max(all_vf), 4) if all_vf else None,
        },
        "processing": {
            "total_ms": round(sum(all_times), 1),
            "mean_ms_per_image": round(np.mean(all_times), 1) if all_times else None,
        },
        "series_results": all_aggregates,
    }

    def convert_numpy(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=convert_numpy)

    print(f"\n  Results saved to {OUTPUT_DIR}/")
    print("=" * 70)
