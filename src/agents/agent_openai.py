#!/usr/bin/env python3
"""
AI Agent for Evans Index measurement using GPT-4o Vision + tool loop.
Self-correcting: if EI is implausible, the agent re-measures.
"""

import openai
import base64
import cv2
import numpy as np
import json
import time
import os
from pathlib import Path

client = openai.OpenAI()

# ─── Tools ───────────────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_intensity_profile",
            "description": (
                "Get the grayscale intensity profile along a horizontal line at Y coordinate. "
                "Returns a 50-point summary of intensities across the image width, plus detected edges. "
                "Use to find skull boundaries (intensity jumps) and ventricle boundaries."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "y": {"type": "integer", "description": "Y row coordinate to sample"},
                },
                "required": ["y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "measure_width_at_row",
            "description": (
                "Measure the width of a structure at a given Y row by finding contiguous "
                "pixels that match a criterion. Returns the leftmost and rightmost X coordinates "
                "of the structure, its pixel width, and the cranial (brain) width at that row. "
                "Use 'dark' for T1/FLAIR/CT ventricles, 'bright' for T2 ventricles."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "y": {"type": "integer", "description": "Y row coordinate"},
                    "structure": {"type": "string", "enum": ["dark_ventricle", "bright_ventricle"], "description": "What to measure"},
                },
                "required": ["y", "structure"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "scan_for_frontal_horns",
            "description": (
                "Scan rows in the upper portion of the image to find the level with maximum "
                "ventricular width. Returns the best Y level for Evans Index measurement "
                "along with the frontal horn width and cranial width at that level. "
                "Set modality to 'T1' for dark ventricles or 'T2' for bright ventricles."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "modality": {"type": "string", "enum": ["T1", "T2"], "description": "T1 = dark ventricles, T2 = bright ventricles"},
                    "y_start": {"type": "integer", "description": "Start scanning from this Y (default: 20% of image height)"},
                    "y_end": {"type": "integer", "description": "Stop scanning at this Y (default: 50% of image height)"},
                },
                "required": ["modality"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_evans_index",
            "description": (
                "Submit the final Evans Index measurement. Call this ONCE when confident. "
                "Evans Index = frontal_horn_width / cranial_diameter. "
                "Normal < 0.3, ventriculomegaly >= 0.3, severe > 0.4. "
                "Values > 0.6 are very rare. Values > 0.7 are almost impossible."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "evans_index": {"type": "number"},
                    "frontal_horn_width_px": {"type": "integer"},
                    "cranial_diameter_px": {"type": "integer"},
                    "measurement_y": {"type": "integer", "description": "Y level where measured"},
                    "confidence": {"type": "string", "enum": ["high", "moderate", "low"]},
                    "assessment": {"type": "string", "enum": ["ventriculomegaly", "borderline", "normal", "not_axial"]},
                    "notes": {"type": "string"},
                },
                "required": ["evans_index", "frontal_horn_width_px", "cranial_diameter_px", "confidence", "assessment"],
            },
        },
    },
]


# ─── Image context & tool execution ─────────────────────────────

class BrainImage:
    def __init__(self, path):
        self.img = cv2.imread(path)
        self.gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
        self.h, self.w = self.gray.shape[:2]

        # Precompute brain mask
        blurred = cv2.GaussianBlur(self.gray, (7, 7), 0)
        _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        self.brain_mask = np.zeros_like(mask)
        if contours:
            cv2.drawContours(self.brain_mask, [max(contours, key=cv2.contourArea)], -1, 255, -1)

    def get_intensity_profile(self, y):
        y = max(0, min(y, self.h - 1))
        row = self.gray[y, :].astype(int)
        # 50-point summary
        step = max(1, self.w // 50)
        summary = [int(row[i]) for i in range(0, self.w, step)]

        # Find edges (large intensity changes)
        edges = []
        for i in range(1, len(row) - 1):
            diff = abs(int(row[i]) - int(row[i-1]))
            if diff > 25:
                edges.append({"x": i, "intensity": int(row[i]), "jump": diff})

        return {
            "y": y, "image_width": self.w,
            "profile_50pt": summary,
            "n_edges": len(edges),
            "key_edges": sorted(edges, key=lambda e: -e["jump"])[:10],
            "brain_left": int(np.argmax(self.brain_mask[y, :] > 0)) if (self.brain_mask[y, :] > 0).any() else None,
            "brain_right": int(self.w - 1 - np.argmax(self.brain_mask[y, ::-1] > 0)) if (self.brain_mask[y, :] > 0).any() else None,
        }

    def measure_width_at_row(self, y, structure):
        y = max(0, min(y, self.h - 1))
        row = self.gray[y, :]
        brain_row = self.brain_mask[y, :]
        brain_pixels = row[brain_row > 0]

        if len(brain_pixels) == 0:
            return {"error": "No brain signal at this Y level"}

        # Threshold
        if structure == "dark_ventricle":
            thresh = np.percentile(brain_pixels, 12)  # Balanced: darkest 12%
            vent_mask = (row < thresh) & (brain_row > 0)
        else:
            thresh = np.percentile(brain_pixels, 96)  # Balanced: brightest 4%
            vent_mask = (row > thresh) & (brain_row > 0)

        # Central region only
        center_start = int(self.w * 0.2)
        center_end = int(self.w * 0.8)
        vent_mask[:center_start] = False
        vent_mask[center_end:] = False

        cols = np.where(vent_mask)[0]
        brain_cols = np.where(brain_row > 0)[0]

        result = {"y": y, "structure": structure}

        if len(cols) >= 2:
            # Check fill ratio (reject if too sparse)
            span = int(cols[-1] - cols[0])
            fill = len(cols) / span if span > 0 else 0
            result["vent_left_x"] = int(cols[0])
            result["vent_right_x"] = int(cols[-1])
            result["vent_width_px"] = span
            result["fill_ratio"] = round(fill, 2)
        else:
            result["vent_width_px"] = 0
            result["note"] = "No ventricle signal found at this row"

        if len(brain_cols) >= 2:
            result["brain_left_x"] = int(brain_cols[0])
            result["brain_right_x"] = int(brain_cols[-1])
            result["cranial_width_px"] = int(brain_cols[-1] - brain_cols[0])
        else:
            result["cranial_width_px"] = 0

        if result.get("vent_width_px", 0) > 0 and result.get("cranial_width_px", 0) > 0:
            result["ei_at_row"] = round(result["vent_width_px"] / result["cranial_width_px"], 4)

        return result

    def scan_for_frontal_horns(self, modality, y_start=None, y_end=None):
        if y_start is None:
            y_start = int(self.h * 0.15)
        if y_end is None:
            y_end = int(self.h * 0.55)

        structure = "dark_ventricle" if modality == "T1" else "bright_ventricle"
        best_row = None
        best_width = 0
        best_cranial = 0

        for y in range(y_start, y_end, 2):  # Sample every 2 rows for speed
            r = self.measure_width_at_row(y, structure)
            vw = r.get("vent_width_px", 0)
            fill = r.get("fill_ratio", 0)
            cw = r.get("cranial_width_px", 0)

            if vw > best_width and fill > 0.25 and cw > 0:
                best_width = vw
                best_row = y
                best_cranial = cw

        if best_row is not None:
            ei = best_width / best_cranial if best_cranial > 0 else 0
            return {
                "best_y": best_row,
                "frontal_horn_width_px": best_width,
                "cranial_width_px": best_cranial,
                "evans_index_estimate": round(ei, 4),
                "modality_used": modality,
                "scanned_range": [y_start, y_end],
            }
        else:
            return {
                "error": f"No frontal horns detected in Y range [{y_start}, {y_end}] with modality={modality}",
                "suggestion": "Try the other modality (T1 vs T2) or adjust Y range",
            }


def execute_tool(brain: BrainImage, name: str, args: dict):
    if name == "get_intensity_profile":
        return brain.get_intensity_profile(args["y"])
    elif name == "measure_width_at_row":
        return brain.measure_width_at_row(args["y"], args["structure"])
    elif name == "scan_for_frontal_horns":
        return brain.scan_for_frontal_horns(
            args["modality"],
            args.get("y_start"), args.get("y_end")
        )
    elif name == "submit_evans_index":
        return {"status": "recorded", **args}
    return {"error": f"Unknown tool: {name}"}


# ─── Agent loop ──────────────────────────────────────────────────

def encode_image_url(path):
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    ext = Path(path).suffix.lower()
    mime = "image/jpeg" if ext in [".jpg", ".jpeg"] else "image/png"
    return f"data:{mime};base64,{b64}"


def run_agent(image_path, max_turns=8, verbose=True):
    brain = BrainImage(image_path)
    data_url = encode_image_url(image_path)

    system = (
        "You are a neuroradiology Evans Index measurement agent. "
        "You receive a brain MRI/CT image and must measure the Evans Index precisely.\n\n"
        "CRITICAL VALIDATION RULES:\n"
        "- Evans Index CANNOT exceed 0.6 except in the most extreme obstructive hydrocephalus\n"
        "- If a tool returns EI > 0.6, the measurement is WRONG. You MUST try the other modality or a different Y level.\n"
        "- Normal adults: EI = 0.20-0.28. Borderline: 0.28-0.30. NPH: 0.30-0.50. Severe: 0.40-0.55.\n"
        "- USE YOUR EYES: Look at the image. Are the ventricles actually large? If they look small/normal, EI should be <0.3.\n\n"
        "PROTOCOL:\n"
        "1. Look at the image carefully. Describe what you see: ventricle size, modality, plane.\n"
        "2. If NOT axial, submit assessment='not_axial' immediately.\n"
        "3. Determine modality: On T2, ventricles (CSF) are VERY BRIGHT (white). On T1/FLAIR, ventricles are DARK.\n"
        "4. Use scan_for_frontal_horns with BOTH T1 and T2 modes. Pick the result that gives a physiologically plausible EI (0.15-0.55 range).\n"
        "5. If both modes give EI > 0.6, the segmentation is failing. Use get_intensity_profile to manually identify ventricle edges.\n"
        "6. Submit final measurement. If unsure, set confidence='low'.\n\n"
        f"Image size: {brain.w}x{brain.h} pixels."
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url, "detail": "high"}},
                {"type": "text", "text": "Measure the Evans Index on this brain image. Follow the protocol."},
            ],
        }
    ]

    final_result = None
    total_tokens = 0

    for turn in range(max_turns):
        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "system", "content": system}] + messages,
            tools=TOOLS,
            max_tokens=1500,
        )

        msg = resp.choices[0].message
        total_tokens += (resp.usage.total_tokens if resp.usage else 0)

        if verbose and msg.content:
            print(f"  Agent: {msg.content[:200]}")

        if not msg.tool_calls:
            messages.append({"role": "assistant", "content": msg.content or ""})
            break

        # Execute tool calls
        messages.append(msg)
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            if verbose:
                print(f"  Tool: {tc.function.name}({json.dumps(args)[:80]})")

            result = execute_tool(brain, tc.function.name, args)

            if tc.function.name == "submit_evans_index":
                final_result = result

            if verbose:
                print(f"  → {json.dumps(result)[:120]}")

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(result),
            })

    return {
        "image": os.path.basename(image_path),
        "result": final_result,
        "tokens": total_tokens,
        "turns": turn + 1,
    }


# ─── Main ────────────────────────────────────────────────────────

if __name__ == "__main__":
    DATASET = Path("/Users/matheusrech/Downloads/hydro_ci_web/dataset")
    OUT = Path("/Users/matheusrech/Downloads/hydro_ci_web/results")

    # Build test set: representative images
    test_set = []

    # NPH: pick best axial slice per case
    nph_dir = DATASET / "nph"
    for case_dir in sorted(nph_dir.iterdir()):
        if not case_dir.is_dir():
            continue
        imgs = sorted(case_dir.glob("*.jpg"))
        if not imgs:
            continue
        # For detailed case, pick multiple known good axial slices
        if "case-13-detailed" in case_dir.name:
            for s in ["series05_slice006.jpg", "series04_slice009.jpg", "series02_slice011.jpg"]:
                target = case_dir / s
                if target.exists():
                    test_set.append(("NPH", f"case-13({s[:8]})", str(target)))
                    break
            continue
        # For others, pick middle image
        mid = imgs[len(imgs) // 2]
        test_set.append(("NPH", case_dir.name, str(mid)))

    # Controls: pick 5
    ctrl_dir = DATASET / "controls"
    for f in sorted(ctrl_dir.glob("*.jpg"))[:5]:
        test_set.append(("CTRL", f.stem, str(f)))

    print("=" * 65)
    print("HYDROMORPH AGENT — GPT-4o Vision Evans Index Measurement")
    print(f"Testing on {len(test_set)} images")
    print("=" * 65)

    all_results = []
    for group, name, path in test_set:
        print(f"\n{'─'*55}")
        print(f"▸ [{group}] {name}")
        print(f"{'─'*55}")

        t0 = time.time()
        try:
            r = run_agent(path, max_turns=6, verbose=True)
            elapsed = time.time() - t0
            res = r.get("result", {})

            ei = res.get("evans_index") if res else None
            conf = res.get("confidence", "?") if res else "?"
            assess = res.get("assessment", "?") if res else "?"
            notes = res.get("notes", "") if res else ""

            print(f"\n  ► EI={ei} | {assess} | confidence={conf}")
            print(f"  ► {notes[:100]}")
            print(f"  ► {elapsed:.1f}s | {r['tokens']} tokens | {r['turns']} turns")

            all_results.append({
                "group": group, "case": name, "file": r["image"],
                "evans_index": ei, "confidence": conf, "assessment": assess,
                "notes": notes, "time_sec": round(elapsed, 1),
                "tokens": r["tokens"], "turns": r["turns"],
            })
        except Exception as e:
            print(f"  ERROR: {e}")
            all_results.append({"group": group, "case": name, "error": str(e)})

    # ── Summary ──────────────────────────────
    print(f"\n{'='*65}")
    print("RESULTS")
    print(f"{'='*65}")

    nph = [r for r in all_results if r["group"] == "NPH" and r.get("evans_index") is not None]
    ctrl = [r for r in all_results if r["group"] == "CTRL" and r.get("evans_index") is not None]

    if nph:
        nph_ei = [r["evans_index"] for r in nph]
        print(f"\nNPH (n={len(nph)}):")
        for r in nph:
            mark = "✓" if r["evans_index"] >= 0.3 else "✗"
            print(f"  {r['case']}: EI={r['evans_index']:.3f} {mark} [{r['assessment']}] conf={r['confidence']}")
        print(f"  Mean EI: {np.mean(nph_ei):.3f} ± {np.std(nph_ei):.3f}")
        print(f"  Sensitivity: {sum(1 for e in nph_ei if e >= 0.3)}/{len(nph_ei)} = {sum(1 for e in nph_ei if e >= 0.3)/len(nph_ei)*100:.0f}%")

    if ctrl:
        ctrl_ei = [r["evans_index"] for r in ctrl]
        print(f"\nControls (n={len(ctrl)}):")
        for r in ctrl:
            mark = "✓" if r["evans_index"] < 0.3 else "✗"
            print(f"  {r['case']}: EI={r['evans_index']:.3f} {mark} [{r['assessment']}] conf={r['confidence']}")
        print(f"  Mean EI: {np.mean(ctrl_ei):.3f} ± {np.std(ctrl_ei):.3f}")
        print(f"  Specificity: {sum(1 for e in ctrl_ei if e < 0.3)}/{len(ctrl_ei)} = {sum(1 for e in ctrl_ei if e < 0.3)/len(ctrl_ei)*100:.0f}%")

    if nph and ctrl:
        tp = sum(1 for e in nph_ei if e >= 0.3)
        fn = len(nph_ei) - tp
        tn = sum(1 for e in ctrl_ei if e < 0.3)
        fp = len(ctrl_ei) - tn
        sens = tp/(tp+fn) if (tp+fn) else 0
        spec = tn/(tn+fp) if (tn+fp) else 0
        acc = (tp+tn)/(tp+tn+fp+fn)
        print(f"\n  Overall: Sens={sens*100:.0f}% Spec={spec*100:.0f}% Acc={acc*100:.0f}%")

    with open(OUT / "agent_results.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nSaved to {OUT}/agent_results.json")
