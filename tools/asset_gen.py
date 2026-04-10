#!/usr/bin/env python3
"""Asset Generator CLI - creates images and videos via configurable providers, GLBs via Tripo3D.

Subcommands:
  image   Generate a PNG from a prompt (provider-dependent cost)
  video   Generate MP4 video from prompt + reference image (provider-dependent cost)
  glb     Convert a PNG to a GLB 3D model via Tripo3D (30-60¢)

Providers are configured in provider_config.json (see providers.py).

Output: JSON to stdout. Progress to stderr.
"""

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

from tripo3d import MODEL_P1, MODEL_V31, image_to_glb
from providers import (
    GeminiSDKProvider,
    load_provider_config,
    resolve_provider,
)

TOOLS_DIR = Path(__file__).parent
BUDGET_FILE = Path("assets/budget.json")


# ---------------------------------------------------------------------------
# Budget tracking (unchanged)
# ---------------------------------------------------------------------------

def _load_budget():
    if not BUDGET_FILE.exists():
        return None
    return json.loads(BUDGET_FILE.read_text())


def _spent_total(budget):
    return sum(v for entry in budget.get("log", []) for v in entry.values())


def check_budget(cost_cents: int):
    """Check remaining budget. Exit with error JSON if insufficient."""
    budget = _load_budget()
    if budget is None:
        return
    spent = _spent_total(budget)
    remaining = budget.get("budget_cents", 0) - spent
    if cost_cents > remaining:
        result_json(False, error=f"Budget exceeded: need {cost_cents}¢ but only {remaining}¢ remaining ({spent}¢ of {budget['budget_cents']}¢ spent)")
        sys.exit(1)


def record_spend(cost_cents: int, service: str):
    """Append a generation record to the budget log."""
    budget = _load_budget()
    if budget is None:
        return
    budget.setdefault("log", []).append({service: cost_cents})
    BUDGET_FILE.write_text(json.dumps(budget, indent=2) + "\n")


# ---------------------------------------------------------------------------
# GLB quality presets (unchanged)
# ---------------------------------------------------------------------------

QUALITY_PRESETS = {
    "default": {
        "model_version": MODEL_P1,
        "texture_quality": "standard",
        "cost_cents": 50,
    },
    "high": {
        "model_version": MODEL_V31,
        "texture_quality": "detailed",
        "cost_cents": 40,
    },
}


# ---------------------------------------------------------------------------
# Output helper (unchanged)
# ---------------------------------------------------------------------------

def result_json(ok: bool, path: str | None = None, cost_cents: int = 0, error: str | None = None):
    d = {"ok": ok, "cost_cents": cost_cents}
    if path:
        d["path"] = path
    if error:
        d["error"] = error
    print(json.dumps(d))


# ---------------------------------------------------------------------------
# Unified size/ratio lists (union of all providers)
# ---------------------------------------------------------------------------

ALL_SIZES = ["512", "1K", "2K", "4K"]
ALL_ASPECT_RATIOS = sorted({
    "1:1", "1:4", "1:8", "2:3", "3:2", "3:4", "4:1", "4:3",
    "4:5", "5:4", "8:1", "9:16", "16:9", "21:9",
    "2:1", "1:2", "19.5:9", "9:19.5", "20:9", "9:20", "auto",
})


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_image(args):
    config_file = load_provider_config(getattr(args, "config", None))
    provider = resolve_provider(args.provider, args.model, config_file)

    size = args.size

    # Validate size against provider
    provider_sizes = provider.config.image_sizes
    if hasattr(provider, "image_sizes"):
        provider_sizes = provider.image_sizes
    if size not in provider_sizes:
        result_json(False, error=f"Provider '{provider.config.name}' does not support size {size}. Use: {', '.join(provider_sizes)}")
        sys.exit(1)

    cost = provider.get_image_cost(size)
    check_budget(cost)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    reference = Path(args.image) if args.image else None
    if reference and not reference.exists():
        result_json(False, error=f"Reference image not found: {reference}")
        sys.exit(1)

    label = f"{provider.config.name} {size} {args.aspect_ratio}"
    if reference:
        label += " (image-to-image)"
    print(f"Generating image ({label})...", file=sys.stderr)

    try:
        provider.generate_image(
            args.prompt, output,
            size=size,
            aspect_ratio=args.aspect_ratio,
            reference_image=reference,
        )
    except Exception as e:
        result_json(False, error=str(e))
        sys.exit(1)

    print(f"Saved: {output}", file=sys.stderr)
    record_spend(cost, provider.config.name)
    result_json(True, path=str(output), cost_cents=cost)


def cmd_video(args):
    config_file = load_provider_config(getattr(args, "config", None))
    provider = resolve_provider(args.provider, None, config_file)

    if not provider.supports_video():
        result_json(False, error=f"Provider '{provider.config.name}' does not support video generation")
        sys.exit(1)

    cost = provider.get_video_cost(args.duration)
    check_budget(cost)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    image_path = Path(args.image)
    if not image_path.exists():
        result_json(False, error=f"Reference image not found: {image_path}")
        sys.exit(1)

    print(f"Generating {args.duration}s video via {provider.config.name}...", file=sys.stderr)

    try:
        provider.generate_video(
            args.prompt, output,
            reference_image=image_path,
            duration=args.duration,
            resolution=args.resolution,
        )
    except Exception as e:
        result_json(False, error=str(e))
        sys.exit(1)

    print(f"Saved: {output}", file=sys.stderr)
    record_spend(cost, f"{provider.config.name}-video")
    result_json(True, path=str(output), cost_cents=cost)


def cmd_glb(args):
    image_path = Path(args.image)
    if not image_path.exists():
        result_json(False, error=f"Image not found: {image_path}")
        sys.exit(1)

    preset = QUALITY_PRESETS.get(args.quality, QUALITY_PRESETS["default"])
    check_budget(preset["cost_cents"])

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    print(f"Converting to GLB (quality={args.quality})...", file=sys.stderr)

    try:
        image_to_glb(
            image_path,
            output,
            model_version=preset["model_version"],
            texture_quality=preset["texture_quality"],
        )
    except Exception as e:
        result_json(False, error=str(e))
        sys.exit(1)

    print(f"Saved: {output}", file=sys.stderr)
    record_spend(preset["cost_cents"], "tripo3d")
    result_json(True, path=str(output), cost_cents=preset["cost_cents"])


def cmd_set_budget(args):
    BUDGET_FILE.parent.mkdir(parents=True, exist_ok=True)
    budget = {"budget_cents": args.cents, "log": []}
    if BUDGET_FILE.exists():
        old = json.loads(BUDGET_FILE.read_text())
        budget["log"] = old.get("log", [])
    BUDGET_FILE.write_text(json.dumps(budget, indent=2) + "\n")
    spent = _spent_total(budget)
    print(json.dumps({"ok": True, "budget_cents": args.cents, "spent_cents": spent, "remaining_cents": args.cents - spent}))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Asset Generator — images and videos via configurable providers, GLBs via Tripo3D")
    parser.add_argument("--provider", default=None,
                        help="Provider name from config (e.g. grok-proxy, grok-official)")
    parser.add_argument("--config", default=None,
                        help="Path to provider_config.json override")
    sub = parser.add_subparsers(dest="command", required=True)

    p_img = sub.add_parser("image", help="Generate a PNG image")
    p_img.add_argument("--prompt", required=True, help="Full image generation prompt")
    p_img.add_argument("--model", choices=["gemini", "grok"], default=None,
                       help="Legacy backend selector: grok (default) or gemini. Prefer --provider.")
    p_img.add_argument("--size", choices=ALL_SIZES, default="1K",
                       help="Resolution. Default: 1K.")
    p_img.add_argument("--aspect-ratio", choices=ALL_ASPECT_RATIOS, default="1:1",
                       help="Aspect ratio. Default: 1:1")
    p_img.add_argument("--image", default=None, help="Reference image for image-to-image edit")
    p_img.add_argument("-o", "--output", required=True, help="Output PNG path")
    p_img.set_defaults(func=cmd_image)

    p_vid = sub.add_parser("video", help="Generate MP4 video from prompt + reference image")
    p_vid.add_argument("--prompt", required=True, help="Video generation prompt")
    p_vid.add_argument("--image", required=True, help="Reference image path (starting frame)")
    p_vid.add_argument("--duration", type=int, required=True, help="Duration in seconds (1-15)")
    p_vid.add_argument("--resolution", choices=["480p", "720p"], default="720p",
                       help="Video resolution. Default: 720p")
    p_vid.add_argument("-o", "--output", required=True, help="Output MP4 path")
    p_vid.set_defaults(func=cmd_video)

    p_glb = sub.add_parser("glb", help="Convert PNG to GLB 3D model (30-60 cents)")
    p_glb.add_argument("--image", required=True, help="Input PNG path")
    p_glb.add_argument("--quality", default="default", choices=list(QUALITY_PRESETS.keys()), help="Quality preset")
    p_glb.add_argument("-o", "--output", required=True, help="Output GLB path")
    p_glb.set_defaults(func=cmd_glb)

    p_budget = sub.add_parser("set_budget", help="Set the asset generation budget in cents")
    p_budget.add_argument("cents", type=int, help="Budget in cents")
    p_budget.set_defaults(func=cmd_set_budget)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
