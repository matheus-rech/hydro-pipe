#!/usr/bin/env python3
"""
Generate overlay images for the HydroMorph dashboard.
Produces annotated images showing:
- Brain mask boundary (cyan)
- Ventricle segmentation (red/blue fill)
- Evans Index measurement lines (green)
- Cranial diameter line (yellow)
- Callosal angle lines (magenta)
- Text annotations with measurements
"""

import cv2
import numpy as np
import base64
import json
import os
from pathlib import Path


# Reuse pipeline functions
def segment_brain(gray):
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        mask = np.zeros_like(mask)
        cv2.drawContours(mask, [largest], -1, 255, -1)
    return mask


def segment_ventricles(gray, brain_mask):
    h, w = gray.shape[:2]
    center_mask = np.zeros_like(gray)
    cv2.ellipse(center_mask, (w//2, h//2), (int(w*0.3), int(h*0.3)), 0, 0, 360, 255, -1)
    brain_pixels = gray[brain_mask > 0]
    if len(brain_pixels) == 0:
        return np.zeros_like(gray)

    # Dark ventricles
    p12 = np.percentile(brain_pixels, 12)
    dark_mask = cv2.inRange(gray, 0, int(p12))
    dark_mask = cv2.bitwise_and(dark_mask, brain_mask)
    dark_mask = cv2.bitwise_and(dark_mask, center_mask)

    # Bright ventricles
    p96 = np.percentile(brain_pixels, 96)
    bright_mask = cv2.inRange(gray, int(p96), 255)
    bright_mask = cv2.bitwise_and(bright_mask, brain_mask)
    bright_mask = cv2.bitwise_and(bright_mask, center_mask)

    def score(mask):
        area = (mask > 0).sum()
        if area < 50: return 0
        left = mask[:, :w//2].sum()
        right = mask[:, w//2:].sum()
        sym = min(left, right) / max(left, right) if max(left, right) > 0 else 0
        upper = mask[:h//2, :].sum()
        lower = mask[h//2:, :].sum()
        ur = upper / (upper + lower) if (upper + lower) > 0 else 0
        return area * sym * (0.5 + ur)

    vent_mask = dark_mask if score(dark_mask) >= score(bright_mask) else bright_mask
    is_bright = score(bright_mask) > score(dark_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    vent_mask = cv2.morphologyEx(vent_mask, cv2.MORPH_OPEN, kernel)
    vent_mask = cv2.morphologyEx(vent_mask, cv2.MORPH_CLOSE, kernel)

    # Component filtering
    contours, _ = cv2.findContours(vent_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filtered = np.zeros_like(vent_mask)
    brain_area = (brain_mask > 0).sum()
    min_area = brain_area * 0.001
    max_area = brain_area * 0.25

    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area or area > max_area:
            continue
        M = cv2.moments(c)
        if M["m00"] == 0: continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        if abs(cx - w//2) < w * 0.25 and cy < h * 0.65:
            perimeter = cv2.arcLength(c, True)
            if perimeter > 0:
                compactness = 4 * np.pi * area / (perimeter * perimeter)
                if compactness > 0.08:
                    cv2.drawContours(filtered, [c], -1, 255, -1)

    return filtered


def find_evans_measurements(vent_mask, brain_mask):
    """Find the Evans Index measurement points for visualization."""
    h, w = vent_mask.shape[:2]
    upper_region = vent_mask[:int(h*0.45), :]

    max_vent_w = 0
    best_row = 0
    best_vent_left = 0
    best_vent_right = 0

    for row in range(upper_region.shape[0]):
        cols = np.where(upper_region[row, :] > 0)[0]
        if len(cols) >= 3:
            span = cols[-1] - cols[0]
            fill = len(cols) / span if span > 0 else 0
            if fill > 0.25 and span > max_vent_w:
                max_vent_w = span
                best_row = row
                best_vent_left = cols[0]
                best_vent_right = cols[-1]

    # Cranial width
    max_cranial_w = 0
    cranial_row = 0
    cranial_left = 0
    cranial_right = 0
    for row in range(brain_mask.shape[0]):
        cols = np.where(brain_mask[row, :] > 0)[0]
        if len(cols) >= 2:
            width = cols[-1] - cols[0]
            if width > max_cranial_w:
                max_cranial_w = width
                cranial_row = row
                cranial_left = cols[0]
                cranial_right = cols[-1]

    ei = max_vent_w / max_cranial_w if max_cranial_w > 0 else 0

    return {
        "ei": ei,
        "vent_row": best_row, "vent_left": best_vent_left, "vent_right": best_vent_right, "vent_width": max_vent_w,
        "cranial_row": cranial_row, "cranial_left": cranial_left, "cranial_right": cranial_right, "cranial_width": max_cranial_w,
    }


def find_callosal_measurements(vent_mask):
    """Find callosal angle measurement points."""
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
        return None

    # Fit lines
    vx_l, vy_l, x0_l, y0_l = cv2.fitLine(left_pts, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
    vx_r, vy_r, x0_r, y0_r = cv2.fitLine(right_pts, cv2.DIST_L2, 0, 0.01, 0.01).flatten()

    angle_l = np.degrees(np.arctan2(vy_l, vx_l))
    angle_r = np.degrees(np.arctan2(vy_r, vx_r))
    ca = abs(angle_r - angle_l)
    if ca > 180: ca = 360 - ca

    # Line endpoints for drawing
    scale = 60
    return {
        "ca": ca,
        "left_line": (int(x0_l - vx_l*scale), int(y0_l - vy_l*scale), int(x0_l + vx_l*scale), int(y0_l + vy_l*scale)),
        "right_line": (int(x0_r - vx_r*scale), int(y0_r - vy_r*scale), int(x0_r + vx_r*scale), int(y0_r + vy_r*scale)),
        "apex": (mid_x, int((y0_l + y0_r) / 2)),
    }


def generate_overlay(image_path, output_path, is_coronal=False):
    """Generate an annotated overlay image."""
    img = cv2.imread(image_path)
    if img is None:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    # Resize if too large
    max_dim = 512
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img = cv2.resize(img, None, fx=scale, fy=scale)
        gray = cv2.resize(gray, None, fx=scale, fy=scale)
        h, w = gray.shape[:2]

    brain_mask = segment_brain(gray)
    vent_mask = segment_ventricles(gray, brain_mask)

    # Create overlay
    overlay = img.copy()

    # Ventricle fill (semi-transparent red/cyan)
    vent_color = np.zeros_like(img)
    vent_color[vent_mask > 0] = [0, 120, 255]  # Orange-red for ventricles
    overlay = cv2.addWeighted(overlay, 1.0, vent_color, 0.4, 0)

    # Brain boundary (thin cyan line)
    brain_contours, _ = cv2.findContours(brain_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, brain_contours, -1, (180, 180, 40), 1)  # Cyan boundary

    # Ventricle boundary (bright)
    vent_contours, _ = cv2.findContours(vent_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, vent_contours, -1, (0, 180, 255), 1)  # Orange boundary

    result_data = {"image_size": [w, h]}

    if not is_coronal:
        # Evans Index measurement lines
        ev = find_evans_measurements(vent_mask, brain_mask)
        if ev["vent_width"] > 0:
            # Frontal horn width line (green)
            y = ev["vent_row"]
            cv2.line(overlay, (ev["vent_left"], y), (ev["vent_right"], y), (0, 255, 100), 2)
            # Arrowheads
            cv2.circle(overlay, (ev["vent_left"], y), 3, (0, 255, 100), -1)
            cv2.circle(overlay, (ev["vent_right"], y), 3, (0, 255, 100), -1)

            # Cranial diameter line (gold/yellow)
            cy = ev["cranial_row"]
            cv2.line(overlay, (ev["cranial_left"], cy), (ev["cranial_right"], cy), (55, 168, 200), 2)
            cv2.circle(overlay, (ev["cranial_left"], cy), 3, (55, 168, 200), -1)
            cv2.circle(overlay, (ev["cranial_right"], cy), 3, (55, 168, 200), -1)

            # EI text
            ei_text = f"EI = {ev['ei']:.3f}"
            cv2.putText(overlay, ei_text, (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 100), 1, cv2.LINE_AA)
            cv2.putText(overlay, f"FH: {ev['vent_width']}px", (10, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 100), 1, cv2.LINE_AA)
            cv2.putText(overlay, f"CD: {ev['cranial_width']}px", (10, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (55, 168, 200), 1, cv2.LINE_AA)

            # Legend labels on lines
            mid_vent = (ev["vent_left"] + ev["vent_right"]) // 2
            cv2.putText(overlay, "Frontal Horns", (mid_vent - 40, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 100), 1, cv2.LINE_AA)

            result_data["evans_index"] = round(ev["ei"], 4)
            result_data["type"] = "axial"
    else:
        # Callosal angle
        ca_data = find_callosal_measurements(vent_mask)
        if ca_data:
            # Draw the two roof lines (magenta)
            l = ca_data["left_line"]
            r = ca_data["right_line"]
            cv2.line(overlay, (l[0], l[1]), (l[2], l[3]), (200, 50, 255), 2)
            cv2.line(overlay, (r[0], r[1]), (r[2], r[3]), (200, 50, 255), 2)

            # Apex marker
            apex = ca_data["apex"]
            cv2.circle(overlay, apex, 4, (200, 50, 255), -1)

            # Angle arc
            ca_text = f"CA = {ca_data['ca']:.1f} deg"
            cv2.putText(overlay, ca_text, (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 50, 255), 1, cv2.LINE_AA)

            result_data["callosal_angle"] = round(ca_data["ca"], 1)
            result_data["type"] = "coronal"

    # Badge: modality indicator (top-left)
    cv2.rectangle(overlay, (0, 0), (w, 22), (13, 17, 23), -1)
    badge_text = "CORONAL T2" if is_coronal else "AXIAL"
    cv2.putText(overlay, badge_text, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (140, 148, 158), 1, cv2.LINE_AA)

    # NPH status badge (top-right)
    if result_data.get("evans_index") and result_data["evans_index"] >= 0.3:
        status = "VENTRICULOMEGALY"
        color = (80, 185, 63)  # Green
    elif result_data.get("evans_index") and result_data["evans_index"] < 0.3:
        status = "NORMAL"
        color = (73, 81, 248)  # Red
    else:
        status = ""
        color = (158, 148, 140)

    if status:
        tw = len(status) * 8 + 12
        cv2.rectangle(overlay, (w - tw, 0), (w, 22), (13, 17, 23), -1)
        cv2.putText(overlay, status, (w - tw + 6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)

    cv2.imwrite(output_path, overlay)
    return result_data


def image_to_base64(path):
    """Convert image file to base64 data URI."""
    with open(path, "rb") as f:
        data = f.read()
    ext = Path(path).suffix.lower()
    mime = "image/jpeg" if ext in [".jpg", ".jpeg"] else "image/png"
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


# ─── Main ────────────────────────────────────────────────────────

if __name__ == "__main__":
    DATASET = Path("/Users/matheusrech/Downloads/hydro_ci_web/dataset")
    NPH_DIR = DATASET / "nph"
    CTRL_DIR = DATASET / "controls"
    OUT = Path("/Users/matheusrech/Downloads/hydro_ci_web/results/overlays")
    OUT.mkdir(parents=True, exist_ok=True)

    all_overlays = []

    # ── NPH Cases: pick best axial slice per case ────────────
    print("Generating NPH overlays...")

    # Case-13 detailed: pick specific good slices
    case13 = NPH_DIR / "case-13-detailed"
    for slice_name, is_cor in [
        ("series05_slice006.jpg", False),  # Axial T2 - frontal horns
        ("series04_slice009.jpg", False),  # Axial T2*
        ("series02_slice011.jpg", False),  # Axial T1
        ("series01_slice011.jpg", False),  # Axial FLAIR
        ("series06_slice020.jpg", True),   # Coronal T2 - callosal angle
        ("series03_slice012.jpg", True),   # Coronal T2 - ground truth slice
    ]:
        src = case13 / slice_name
        if src.exists():
            out_name = f"case-13_{slice_name.replace('.jpg', '_overlay.jpg')}"
            out_path = OUT / out_name
            result = generate_overlay(str(src), str(out_path), is_coronal=is_cor)
            if result:
                result["case"] = "case-13"
                result["source"] = slice_name
                result["group"] = "NPH"
                result["overlay_path"] = str(out_path)
                all_overlays.append(result)
                print(f"  {out_name}: {result.get('evans_index') or result.get('callosal_angle', '?')}")

    # Other NPH cases: pick middle axial image
    for case_dir in sorted(NPH_DIR.iterdir()):
        if not case_dir.is_dir() or "case-13" in case_dir.name:
            continue
        imgs = sorted(case_dir.glob("*.jpg"))
        valid_imgs = [f for f in imgs if os.path.getsize(str(f)) > 500]
        if not valid_imgs:
            continue

        # Pick a few images spread across the case
        picks = []
        if len(valid_imgs) >= 3:
            picks = [valid_imgs[len(valid_imgs)//4], valid_imgs[len(valid_imgs)//2], valid_imgs[3*len(valid_imgs)//4]]
        else:
            picks = valid_imgs[:2]

        for img_file in picks:
            out_name = f"{case_dir.name}_{img_file.name.replace('.jpg', '_overlay.jpg')}"
            out_path = OUT / out_name
            result = generate_overlay(str(img_file), str(out_path), is_coronal=False)
            if result:
                result["case"] = case_dir.name
                result["source"] = img_file.name
                result["group"] = "NPH"
                result["overlay_path"] = str(out_path)
                all_overlays.append(result)
                ei = result.get("evans_index", "?")
                print(f"  {out_name}: EI={ei}")

    # ── Controls ────────────────────────────────────────────
    print("\nGenerating control overlays...")
    for img_file in sorted(CTRL_DIR.glob("*.jpg")):
        out_name = f"ctrl_{img_file.name.replace('.jpg', '_overlay.jpg')}"
        out_path = OUT / out_name
        result = generate_overlay(str(img_file), str(out_path), is_coronal=False)
        if result:
            result["case"] = img_file.stem
            result["source"] = img_file.name
            result["group"] = "CTRL"
            result["overlay_path"] = str(out_path)
            all_overlays.append(result)
            ei = result.get("evans_index", "?")
            print(f"  {out_name}: EI={ei}")

    # ── Generate base64 data for embedding in dashboard ──────
    print(f"\nConverting {len(all_overlays)} overlays to base64...")
    for ov in all_overlays:
        if os.path.exists(ov["overlay_path"]):
            ov["base64"] = image_to_base64(ov["overlay_path"])

    # Save manifest
    manifest = []
    for ov in all_overlays:
        entry = {k: v for k, v in ov.items() if k != "base64"}
        manifest.append(entry)

    def np_convert(obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return obj

    with open(OUT / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, default=np_convert)

    # Save a JS-embeddable file with base64 images
    # Pick the best 2 per NPH case + all controls (keep it manageable)
    selected = []
    seen_cases = {}
    for ov in all_overlays:
        case = ov["case"]
        if ov["group"] == "NPH":
            if case not in seen_cases:
                seen_cases[case] = 0
            if seen_cases[case] < 2:
                selected.append(ov)
                seen_cases[case] += 1
        else:
            selected.append(ov)

    print(f"\nSelected {len(selected)} images for dashboard embedding")

    js_data = "const OVERLAY_DATA = " + json.dumps([
        {
            "case": s["case"],
            "group": s["group"],
            "source": s["source"],
            "type": s.get("type", "axial"),
            "evans_index": s.get("evans_index"),
            "callosal_angle": s.get("callosal_angle"),
            "base64": s.get("base64", ""),
        }
        for s in selected
    ], indent=2) + ";\n"

    with open(OUT / "overlay_data.js", "w") as f:
        f.write(js_data)

    print(f"\nDone! Generated {len(all_overlays)} overlays")
    print(f"  Overlay images: {OUT}/")
    print(f"  Manifest: {OUT}/manifest.json")
    print(f"  JS embed data: {OUT}/overlay_data.js ({len(selected)} images, {os.path.getsize(str(OUT / 'overlay_data.js'))//1024}KB)")
    print(f"\nNPH overlays: {sum(1 for o in all_overlays if o['group']=='NPH')}")
    print(f"Control overlays: {sum(1 for o in all_overlays if o['group']=='CTRL')}")
