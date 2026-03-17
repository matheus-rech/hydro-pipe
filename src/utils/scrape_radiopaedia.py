#!/usr/bin/env python3
"""
Scrape NPH case images from Radiopaedia using their thumbnail URLs.
Works by fetching case pages and extracting image URLs from HTML.
"""

import re
import os
import urllib.request
import time

CASES = {
    "normal-pressure-hydrocephalus": "case-0",
    "normal-pressure-hydrocephalus-1": "case-1",
    "normal-pressure-hydrocephalus-2": "case-2",
    "normal-pressure-hydrocephalus-8": "case-8",
    "normal-pressure-hydrocephalus-9": "case-9",
    "normal-pressure-hydrocephalus-12": "case-12",
    "normal-pressure-hydrocephalus-13": "case-13",
    "normal-pressure-hydrocephalus-23": "case-23",
    "normal-pressure-hydrocephalus-36": "case-36",
}

BASE = "/Users/matheusrech/Downloads/hydro_ci_web/dataset/nph"
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
    'Referer': 'https://radiopaedia.org/',
}


def fetch_page(slug):
    url = f"https://radiopaedia.org/cases/{slug}"
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.read().decode('utf-8', errors='replace')
    except Exception as e:
        print(f"  FAILED to fetch page: {e}")
        return None


def extract_image_urls(html):
    """Extract all brain image URLs from case page."""
    # Pattern: prod-images-static.radiopaedia.org/images/{id}/{hash}_{quality}.jpg
    pattern = r'https://prod-images-static\.radiopaedia\.org/images/(\d+)/([a-f0-9]+)_(\w+)\.(jpg|jpeg|png)'
    matches = re.findall(pattern, html)

    # Deduplicate by image ID, prefer gallery > thumb
    seen = {}
    for img_id, hash_val, quality, ext in matches:
        if img_id not in seen or quality in ('gallery', 'big_gallery', 'original'):
            seen[img_id] = (img_id, hash_val, quality, ext)

    # Build gallery URLs (better quality than thumb)
    urls = []
    for img_id, hash_val, quality, ext in seen.values():
        # Try gallery version
        gallery_url = f"https://prod-images-static.radiopaedia.org/images/{img_id}/{hash_val}_gallery.jpg"
        urls.append((img_id, gallery_url))

    return urls


def download_image(url, filepath):
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = resp.read()
            if len(data) > 500:
                with open(filepath, 'wb') as f:
                    f.write(data)
                return True
    except:
        pass
    return False


def main():
    os.makedirs(BASE, exist_ok=True)

    total_downloaded = 0
    for slug, case_dir_name in CASES.items():
        case_dir = os.path.join(BASE, case_dir_name)

        # Skip if already has images
        if os.path.exists(case_dir):
            existing = [f for f in os.listdir(case_dir) if f.endswith('.jpg') and os.path.getsize(os.path.join(case_dir, f)) > 500]
            if existing:
                print(f"  {slug}: already has {len(existing)} images, skipping")
                total_downloaded += len(existing)
                continue

        os.makedirs(case_dir, exist_ok=True)

        print(f"  {slug}: fetching page...")
        html = fetch_page(slug)
        if not html:
            continue

        urls = extract_image_urls(html)
        print(f"    Found {len(urls)} images")

        for idx, (img_id, url) in enumerate(urls):
            filepath = os.path.join(case_dir, f"img_{idx+1:02d}.jpg")
            ok = download_image(url, filepath)
            status = "OK" if ok else "FAIL"
            print(f"    [{status}] img_{idx+1:02d}.jpg (ID: {img_id})")
            if ok:
                total_downloaded += 1

        time.sleep(1)  # Rate limit

    print(f"\nTotal: {total_downloaded} images downloaded")

    # Summary
    for case_dir_name in sorted(CASES.values()):
        case_dir = os.path.join(BASE, case_dir_name)
        if os.path.exists(case_dir):
            count = len([f for f in os.listdir(case_dir) if f.endswith('.jpg') and os.path.getsize(os.path.join(case_dir, f)) > 500])
            print(f"  {case_dir_name}: {count} images")


if __name__ == "__main__":
    main()
