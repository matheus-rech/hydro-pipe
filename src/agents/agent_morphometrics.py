#!/usr/bin/env python3
"""
AI Agent for NPH Morphometrics — Self-Correcting Measurement Loop

The agent:
1. Views the brain image (via Claude Vision)
2. Uses tools to measure Evans Index by identifying anatomical landmarks
3. Validates measurements against physiological ranges
4. Self-corrects if measurements are implausible
5. Reports final measurements with confidence

This is the key innovation: an agentic loop that mimics how a neuroradiologist
actually measures Evans Index — by looking at the image and placing lines.
"""

import anthropic
import base64
import cv2
import numpy as np
import json
import time
import os
from pathlib import Path


# ─── Tools the agent can call ────────────────────────────────────

TOOLS = [
    {
        "name": "measure_pixel_distance",
        "description": (
            "Measure the distance in pixels between two points on the brain image. "
            "Use this to measure frontal horn width, cranial diameter, or any distance. "
            "Provide coordinates as (x1, y1) and (x2, y2) in pixels. "
            "The image origin (0,0) is top-left."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "x1": {"type": "integer", "description": "X coordinate of first point"},
                "y1": {"type": "integer", "description": "Y coordinate of first point"},
                "x2": {"type": "integer", "description": "X coordinate of second point"},
                "y2": {"type": "integer", "description": "Y coordinate of second point"},
                "label": {"type": "string", "description": "What this measurement represents (e.g., 'frontal_horn_width', 'max_cranial_diameter')"},
            },
            "required": ["x1", "y1", "x2", "y2", "label"],
        },
    },
    {
        "name": "compute_evans_index",
        "description": (
            "Compute Evans Index from frontal horn width and maximum cranial diameter. "
            "Evans Index = frontal_horn_width / max_cranial_diameter. "
            "Normal: < 0.3. Ventriculomegaly: >= 0.3. "
            "Values > 0.6 are extremely rare and should be rechecked. "
            "Values > 0.7 are physiologically impossible for most cases."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "frontal_horn_width_px": {"type": "number", "description": "Maximum width between the frontal horns of the lateral ventricles, in pixels"},
                "max_cranial_diameter_px": {"type": "number", "description": "Maximum internal cranial diameter at the same axial level, in pixels"},
                "pixel_spacing_mm": {"type": "number", "description": "Optional: pixel spacing in mm for real-world measurement"},
            },
            "required": ["frontal_horn_width_px", "max_cranial_diameter_px"],
        },
    },
    {
        "name": "get_intensity_profile",
        "description": (
            "Get the intensity profile along a horizontal line at a given Y coordinate. "
            "Returns the grayscale intensity values across the image width. "
            "Use this to identify brain boundaries (bright skull) and ventricle boundaries (dark CSF on T1, bright on T2). "
            "The profile helps you precisely locate the edges of structures."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "y": {"type": "integer", "description": "Y coordinate (row) to sample"},
                "x_start": {"type": "integer", "description": "Starting X coordinate (default: 0)"},
                "x_end": {"type": "integer", "description": "Ending X coordinate (default: image width)"},
            },
            "required": ["y"],
        },
    },
    {
        "name": "report_measurement",
        "description": (
            "Submit the final Evans Index measurement with confidence assessment. "
            "Call this when you are satisfied with your measurement after validation."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "evans_index": {"type": "number", "description": "Final Evans Index value"},
                "frontal_horn_width_px": {"type": "number"},
                "max_cranial_diameter_px": {"type": "number"},
                "confidence": {"type": "string", "enum": ["high", "moderate", "low"]},
                "nph_assessment": {"type": "string", "enum": ["ventriculomegaly_present", "borderline", "normal", "unable_to_assess"]},
                "reasoning": {"type": "string", "description": "Brief explanation of measurement approach and any corrections made"},
                "measurement_y_level": {"type": "integer", "description": "Y coordinate where the measurement was taken"},
            },
            "required": ["evans_index", "confidence", "nph_assessment", "reasoning"],
        },
    },
]


# ─── Tool implementations ────────────────────────────────────────

class ImageContext:
    """Holds the loaded image for tool execution."""
    def __init__(self, image_path):
        self.path = image_path
        self.img = cv2.imread(image_path)
        self.gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
        self.h, self.w = self.gray.shape[:2]
        self.measurements = []

    def measure_distance(self, x1, y1, x2, y2, label):
        dist = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
        self.measurements.append({
            "label": label, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "distance_px": round(dist, 1)
        })
        return {"distance_px": round(dist, 1), "label": label}

    def get_intensity_profile(self, y, x_start=0, x_end=None):
        if x_end is None:
            x_end = self.w
        y = max(0, min(y, self.h - 1))
        x_start = max(0, x_start)
        x_end = min(x_end, self.w)

        profile = self.gray[y, x_start:x_end].tolist()

        # Find key transitions (brain boundaries, ventricle edges)
        # Look for significant intensity changes
        arr = np.array(profile)
        transitions = []

        # Find skull/brain boundary (high intensity -> lower)
        for i in range(1, len(arr) - 1):
            if abs(int(arr[i]) - int(arr[i-1])) > 30:
                transitions.append({"x": x_start + i, "intensity": int(arr[i]), "type": "edge"})

        return {
            "y": y,
            "x_range": [x_start, x_end],
            "profile_length": len(profile),
            "min_intensity": int(arr.min()),
            "max_intensity": int(arr.max()),
            "mean_intensity": round(float(arr.mean()), 1),
            "transitions": transitions[:20],  # Limit for token economy
            "profile_summary": [int(arr[i]) for i in range(0, len(arr), max(1, len(arr)//40))],  # 40-point summary
        }

    def compute_evans(self, fh_width, cranial_width, pixel_spacing=None):
        ei = fh_width / cranial_width if cranial_width > 0 else 0

        result = {
            "evans_index": round(ei, 4),
            "frontal_horn_width_px": round(fh_width, 1),
            "max_cranial_diameter_px": round(cranial_width, 1),
        }

        if pixel_spacing:
            result["frontal_horn_width_mm"] = round(fh_width * pixel_spacing, 1)
            result["max_cranial_diameter_mm"] = round(cranial_width * pixel_spacing, 1)

        # Validation flags
        if ei > 0.7:
            result["warning"] = "Evans Index > 0.7 is extremely unusual. Please recheck your measurements."
        elif ei > 0.5:
            result["note"] = "Evans Index > 0.5 indicates severe ventriculomegaly. Verify frontal horn boundaries."

        return result


def execute_tool(ctx: ImageContext, tool_name: str, tool_input: dict) -> dict:
    if tool_name == "measure_pixel_distance":
        return ctx.measure_distance(**tool_input)
    elif tool_name == "compute_evans_index":
        return ctx.compute_evans(
            tool_input["frontal_horn_width_px"],
            tool_input["max_cranial_diameter_px"],
            tool_input.get("pixel_spacing_mm"),
        )
    elif tool_name == "get_intensity_profile":
        return ctx.get_intensity_profile(**tool_input)
    elif tool_name == "report_measurement":
        return {"status": "measurement_recorded", **tool_input}
    else:
        return {"error": f"Unknown tool: {tool_name}"}


# ─── Agent loop ──────────────────────────────────────────────────

def encode_image(path):
    """Encode image as base64 for Claude Vision."""
    with open(path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8")


def run_agent(image_path: str, max_turns: int = 10, verbose: bool = True) -> dict:
    """Run the measurement agent on a single image."""

    client = anthropic.Anthropic()
    ctx = ImageContext(image_path)

    # Encode image
    img_b64 = encode_image(image_path)
    ext = Path(image_path).suffix.lower()
    media_type = "image/jpeg" if ext in [".jpg", ".jpeg"] else "image/png"

    system_prompt = """You are a neuroradiology measurement agent. Your task is to measure the Evans Index on brain MRI/CT images.

Evans Index = maximum width of frontal horns of lateral ventricles / maximum internal skull diameter at the same level.

**Measurement protocol:**
1. First, examine the image to determine the imaging modality (T1, T2, FLAIR, CT) and plane (axial, coronal, sagittal).
2. If this is NOT an axial slice, report that Evans Index cannot be measured and explain why.
3. Identify the level of the frontal horns of the lateral ventricles (the widest point of the anterior horns).
4. Use get_intensity_profile at that Y level to precisely locate:
   - The inner skull boundaries (left and right) → cranial diameter
   - The outer ventricle boundaries (left frontal horn to right frontal horn) → frontal horn width
5. Use measure_pixel_distance to record both measurements.
6. Use compute_evans_index to calculate the ratio.
7. If the result seems implausible (>0.6 for mild/moderate NPH, or >0.7 at all), re-examine by trying adjacent Y levels.
8. Submit your final measurement with report_measurement.

**Key anatomical guidance:**
- On T1/FLAIR/CT: ventricles are DARK (low intensity), brain is medium, skull is bright
- On T2: ventricles are BRIGHT (high intensity), brain is medium, skull is dark
- Frontal horns are in the upper-middle portion of an axial slice
- The maximum frontal horn width is typically at the level where the two lateral ventricle frontal horns are widest apart
- Cranial diameter should be the maximum INTERNAL skull width (not external)

Image dimensions: {w} x {h} pixels.""".format(w=ctx.w, h=ctx.h)

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": img_b64,
                    },
                },
                {
                    "type": "text",
                    "text": "Please measure the Evans Index on this brain image. Follow the measurement protocol carefully.",
                },
            ],
        }
    ]

    final_result = None
    total_tokens = 0

    for turn in range(max_turns):
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2048,
            system=system_prompt,
            tools=TOOLS,
            messages=messages,
        )

        total_tokens += response.usage.input_tokens + response.usage.output_tokens

        # Process response
        tool_calls = []
        text_content = ""

        for block in response.content:
            if block.type == "text":
                text_content += block.text
                if verbose:
                    print(f"  Agent: {block.text[:200]}")
            elif block.type == "tool_use":
                tool_calls.append(block)
                if verbose:
                    print(f"  Tool: {block.name}({json.dumps(block.input)[:100]})")

        # If agent is done (no tool calls)
        if not tool_calls:
            break

        # Execute tools
        messages.append({"role": "assistant", "content": response.content})

        tool_results = []
        for tc in tool_calls:
            result = execute_tool(ctx, tc.name, tc.input)

            if tc.name == "report_measurement":
                final_result = result

            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tc.id,
                "content": json.dumps(result),
            })

            if verbose:
                print(f"  Result: {json.dumps(result)[:150]}")

        messages.append({"role": "user", "content": tool_results})

        if response.stop_reason == "end_turn":
            break

    return {
        "image": os.path.basename(image_path),
        "agent_result": final_result,
        "measurements": ctx.measurements,
        "total_tokens": total_tokens,
        "turns": turn + 1,
    }


# ─── Batch analysis ──────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    DATASET = Path("/Users/matheusrech/Downloads/hydro_ci_web/dataset")
    OUT = Path("/Users/matheusrech/Downloads/hydro_ci_web/results")
    OUT.mkdir(exist_ok=True)

    # Select a representative sample for the agent to analyze
    test_images = []

    # NPH cases — pick one representative axial image per case
    nph_cases = {
        "case-13": "series04_slice010.jpg",  # Axial T2* at frontal horn level
        "case-1": "img_01.jpg",
    }
    for case, fname in nph_cases.items():
        p = DATASET / "nph" / case / fname if case != "case-13" else DATASET / "nph" / "case-13-detailed" / fname
        if p.exists():
            test_images.append(("NPH", case, str(p)))

    # Other NPH cases
    for case_dir in sorted((DATASET / "nph").iterdir()):
        if not case_dir.is_dir() or "case-13" in case_dir.name or "case-1" == case_dir.name:
            continue
        imgs = sorted(case_dir.glob("*.jpg"))
        if imgs:
            # Pick the middle image (likely best axial slice)
            mid = imgs[len(imgs) // 2]
            test_images.append(("NPH", case_dir.name, str(mid)))

    # Controls — pick 5 random
    ctrl_dir = DATASET / "controls"
    ctrl_imgs = sorted(ctrl_dir.glob("*.jpg"))[:5] if ctrl_dir.exists() else []
    for f in ctrl_imgs:
        test_images.append(("CTRL", f.stem, str(f)))

    print("=" * 65)
    print("HYDROMORPH AGENT — AI-Assisted Evans Index Measurement")
    print(f"Analyzing {len(test_images)} images")
    print("=" * 65)

    results = []
    for group, name, path in test_images:
        print(f"\n{'─'*50}")
        print(f"▸ [{group}] {name}: {os.path.basename(path)}")
        print(f"{'─'*50}")

        t0 = time.time()
        try:
            r = run_agent(path, max_turns=8, verbose=True)
            elapsed = time.time() - t0

            agent_res = r.get("agent_result", {})
            ei = agent_res.get("evans_index") if agent_res else None
            conf = agent_res.get("confidence", "?") if agent_res else "?"
            assess = agent_res.get("nph_assessment", "?") if agent_res else "?"

            print(f"\n  ► Evans Index: {ei}")
            print(f"  ► Confidence: {conf}")
            print(f"  ► Assessment: {assess}")
            print(f"  ► Time: {elapsed:.1f}s | Tokens: {r['total_tokens']} | Turns: {r['turns']}")

            results.append({
                "group": group, "case": name, "file": os.path.basename(path),
                "evans_index": ei, "confidence": conf, "assessment": assess,
                "time_sec": round(elapsed, 1), "tokens": r["total_tokens"],
                "turns": r["turns"], "reasoning": agent_res.get("reasoning", "") if agent_res else "",
            })
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({"group": group, "case": name, "error": str(e)})

    # Summary
    print(f"\n{'='*65}")
    print("AGENT RESULTS SUMMARY")
    print(f"{'='*65}")

    nph_results = [r for r in results if r["group"] == "NPH" and r.get("evans_index")]
    ctrl_results = [r for r in results if r["group"] == "CTRL" and r.get("evans_index")]

    if nph_results:
        print(f"\nNPH cases (n={len(nph_results)}):")
        for r in nph_results:
            ei = r["evans_index"]
            print(f"  {r['case']}: EI={ei:.3f} [{r['assessment']}] (conf: {r['confidence']})")

    if ctrl_results:
        print(f"\nControls (n={len(ctrl_results)}):")
        for r in ctrl_results:
            ei = r["evans_index"]
            print(f"  {r['case']}: EI={ei:.3f} [{r['assessment']}] (conf: {r['confidence']})")

    # Save
    with open(OUT / "agent_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\nResults saved to {OUT}/agent_results.json")
