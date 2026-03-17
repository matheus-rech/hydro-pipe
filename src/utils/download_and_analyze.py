#!/usr/bin/env python3
"""
Download NPH cases from Radiopaedia + healthy controls, then run full analysis.
"""

import urllib.request
import json
import os
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE_DIR = Path("/Users/matheusrech/Downloads/hydro_ci_web/dataset")
NPH_DIR = BASE_DIR / "nph"
CTRL_DIR = BASE_DIR / "controls"

IMAGE_BASE_URL = "https://prod-images-static.radiopaedia.org/images"

# ─── Radiopaedia API ───────────────────────────────────────────────

def fetch_radiopaedia_viewer_json(case_slug):
    """Fetch viewer JSON for a Radiopaedia case via their API."""
    # Radiopaedia exposes viewer data at /cases/{slug}/studies/{study_id}.json
    # First, get the case page to find study IDs
    url = f"https://radiopaedia.org/cases/{case_slug}"
    headers = {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
        'Accept': 'text/html',
    }
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=15) as resp:
            html = resp.read().decode('utf-8', errors='replace')

        # Extract study ID from the page - look for data-study-id or studies URL
        import re
        # Look for /studies/XXXXX pattern
        study_ids = re.findall(r'/studies/(\d+)', html)
        if not study_ids:
            # Try data attribute
            study_ids = re.findall(r'data-study-id="(\d+)"', html)

        if not study_ids:
            return None

        study_id = study_ids[0]

        # Fetch the study JSON
        study_url = f"https://radiopaedia.org/cases/{case_slug}/studies/{study_id}.json"
        req2 = urllib.request.Request(study_url, headers={
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
            'Accept': 'application/json',
        })
        with urllib.request.urlopen(req2, timeout=15) as resp2:
            return json.loads(resp2.read().decode('utf-8'))

    except Exception as e:
        print(f"  Failed to fetch {case_slug}: {e}")
        return None


def download_case_images(viewer_data, output_dir):
    """Download all images from a Radiopaedia case."""
    study = viewer_data.get("study", viewer_data)
    series_list = study.get("series", [])

    os.makedirs(output_dir, exist_ok=True)

    downloaded = 0
    for idx, series in enumerate(series_list):
        frames = series.get("frames", [])
        encodings = series.get("encodings", {})
        thumbnailed_files = encodings.get("thumbnailed_files", [])

        for slice_idx, thumb_file in enumerate(thumbnailed_files):
            frame_id = frames[slice_idx]["id"] if slice_idx < len(frames) else None
            if frame_id is None:
                continue

            # Try different quality levels
            for q in ["gallery", "big_gallery", "original"]:
                if q in thumb_file:
                    filename = thumb_file[q]
                    url = f"{IMAGE_BASE_URL}/{frame_id}/{filename}"
                    filepath = os.path.join(output_dir, f"img_{idx+1:02d}_slice_{slice_idx+1:03d}.jpg")

                    try:
                        req = urllib.request.Request(url, headers={
                            'User-Agent': 'Mozilla/5.0',
                            'Referer': 'https://radiopaedia.org/'
                        })
                        with urllib.request.urlopen(req, timeout=15) as resp:
                            data = resp.read()
                            if len(data) > 500:
                                with open(filepath, 'wb') as f:
                                    f.write(data)
                                downloaded += 1
                    except:
                        pass
                    break

    return downloaded


# ─── Known Radiopaedia NPH cases ────────────────────────────────

NPH_CASES = [
    "normal-pressure-hydrocephalus",
    "normal-pressure-hydrocephalus-1",
    "normal-pressure-hydrocephalus-2",
    "normal-pressure-hydrocephalus-8",
    "normal-pressure-hydrocephalus-9",
    "normal-pressure-hydrocephalus-12",
    "normal-pressure-hydrocephalus-23",
    "normal-pressure-hydrocephalus-36",
]

# Known normal brain cases on Radiopaedia
NORMAL_CASES = [
    "normal-brain-mri-2",
    "normal-brain-mri-3",
    "normal-brain-mri-4",
    "normal-brain-mri-7",
    "normal-brain-mri-9",
    "normal-brain-ct-1",
    "normal-brain-ct-2",
    "normal-ct-head",
    "normal-mri-brain",
]


def download_all_cases():
    """Download NPH and normal cases from Radiopaedia."""

    print("=" * 60)
    print("DOWNLOADING RADIOPAEDIA CASES")
    print("=" * 60)

    # Download NPH cases
    print("\n--- NPH Cases ---")
    nph_results = {}
    for slug in NPH_CASES:
        case_dir = NPH_DIR / slug
        if case_dir.exists() and len(list(case_dir.glob("*.jpg"))) > 0:
            count = len(list(case_dir.glob("*.jpg")))
            print(f"  {slug}: already downloaded ({count} images)")
            nph_results[slug] = count
            continue

        print(f"  {slug}: fetching...")
        viewer = fetch_radiopaedia_viewer_json(slug)
        if viewer:
            count = download_case_images(viewer, str(case_dir))
            print(f"    Downloaded {count} images")
            nph_results[slug] = count
        else:
            print(f"    FAILED")
            nph_results[slug] = 0
        time.sleep(1)  # Rate limiting

    # Download normal cases
    print("\n--- Normal/Control Cases ---")
    ctrl_results = {}
    for slug in NORMAL_CASES:
        case_dir = CTRL_DIR / slug
        if case_dir.exists() and len(list(case_dir.glob("*.jpg"))) > 0:
            count = len(list(case_dir.glob("*.jpg")))
            print(f"  {slug}: already downloaded ({count} images)")
            ctrl_results[slug] = count
            continue

        print(f"  {slug}: fetching...")
        viewer = fetch_radiopaedia_viewer_json(slug)
        if viewer:
            count = download_case_images(viewer, str(case_dir))
            print(f"    Downloaded {count} images")
            ctrl_results[slug] = count
        else:
            print(f"    FAILED")
            ctrl_results[slug] = 0
        time.sleep(1)

    print("\n--- Summary ---")
    nph_total = sum(v for v in nph_results.values() if v > 0)
    ctrl_total = sum(v for v in ctrl_results.values() if v > 0)
    print(f"  NPH: {sum(1 for v in nph_results.values() if v > 0)}/{len(NPH_CASES)} cases, {nph_total} images")
    print(f"  Controls: {sum(1 for v in ctrl_results.values() if v > 0)}/{len(NORMAL_CASES)} cases, {ctrl_total} images")

    return nph_results, ctrl_results


if __name__ == "__main__":
    download_all_cases()
