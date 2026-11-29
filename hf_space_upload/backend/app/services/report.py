"""Report generation (FR-11).

The LLM only *writes* the report; it never computes anything. All numbers come from the
structured payload, and the prompt forbids adding facts that are not in it. If no LLM is
reachable, a deterministic template produces the same sections.

Providers (configs/default.yaml -> report.provider):
  ollama  - local model served by Ollama (default llama3.2:3b), no data leaves the machine
  openai  - any OpenAI-compatible endpoint (OPENAI_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL)
  template- no LLM
  auto    - try ollama, then openai, then template
"""
from __future__ import annotations

import json
import os

import requests

from ..config import CONFIG

SYSTEM_PROMPT = (
    "You are a remote-sensing analyst writing a short report for a non-expert decision maker. "
    "Use ONLY the facts and numbers in the JSON you are given. Do not invent locations, dates, causes "
    "or numbers. If something is not in the JSON, say it was not measured. "
    "Write these sections with markdown headings: Summary; Image quality; Restoration applied; "
    "Land cover; Infrastructure; Change detection (only if present); Limitations. "
    "Keep it under 300 words. Percentages should be rounded to one decimal place."
)


def template_report(p: dict) -> str:
    q = p.get("quality", {})
    lines = ["# GeoDiffusion AI - Analytical Report", "", "## Summary"]
    scene = p.get("scene", {})
    lines.append(f"Scene **{scene.get('filename', 'unknown')}** ({scene.get('width')}x{scene.get('height')} px, "
                 f"CRS {scene.get('crs') or 'not georeferenced'}) was analysed"
                 + (f" with the **{p['restoration']['method']}** restoration method." if p.get("restoration") else "."))
    if q:
        lines += ["", "## Image quality",
              f"- Blur (Laplacian variance): {q.get('blur_score')} ({'flagged' if q.get('blur_flag') else 'ok'})",
              f"- Noise sigma estimate: {q.get('noise_score')} ({'flagged' if q.get('noise_flag') else 'ok'})",
              f"- Haze (dark-channel median): {q.get('haze_score')} ({'flagged' if q.get('haze_flag') else 'ok'})",
              f"- Cloud fraction: {q.get('cloud_score')} ({'flagged' if q.get('cloud_flag') else 'ok'})",
              f"- Selected restoration branch: **{q.get('branch')}**"]
    r = p.get("restoration", {})
    if r:
        lines += ["", "## Restoration applied", f"- Method: {r.get('method')}, branch: {r.get('branch')}, time: {r.get('seconds')} s"]
    lc = p.get("land_cover", {})
    if lc:
        lines += ["", "## Land cover", f"Model: {lc.get('model')}"]
        for k, v in sorted(lc.get("fractions", {}).items(), key=lambda kv: -kv[1]):
            lines.append(f"- {k}: {100 * v:.1f} %")
    inf = p.get("infrastructure")
    if inf and "error" not in inf:
        lines += ["", "## Infrastructure",
                  f"- Buildings: {inf.get('building_objects')} objects, {100 * inf.get('building_fraction', 0):.1f} % of the scene",
                  f"- Roads: {inf.get('road_objects')} segments, {100 * inf.get('road_fraction', 0):.1f} % of the scene"]
    ch = p.get("change")
    if ch:
        lines += ["", "## Change detection"]
        for k, v in ch.items():
            if isinstance(v, dict) and "fraction" in v:
                extra = f", {v['hectares']} ha" if "hectares" in v else ""
                lines.append(f"- {k.replace('_', ' ')}: {100 * v['fraction']:.2f} % of the area{extra}")
    lines += ["", "## Limitations",
              "- Values are model outputs, not field-verified ground truth.",
              "- Diffusion restoration can create plausible but non-existent detail; check critical areas against the raw image."]
    return "\n".join(lines)


def _ollama(payload: dict) -> str | None:
    cfg = CONFIG["report"]
    try:
        r = requests.post(cfg["ollama_url"].rstrip("/") + "/api/chat", timeout=180, json={
            "model": cfg["ollama_model"], "stream": False, "options": {"temperature": 0.1},
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": json.dumps(payload, indent=1, default=str)}]})
        r.raise_for_status()
        return r.json()["message"]["content"]
    except Exception:
        return None


def _openai(payload: dict) -> str | None:
    base, key, model = os.getenv("OPENAI_BASE_URL"), os.getenv("OPENAI_API_KEY"), os.getenv("OPENAI_MODEL")
    if not (base and key and model):
        return None
    try:
        r = requests.post(base.rstrip("/") + "/chat/completions", timeout=120,
                          headers={"Authorization": f"Bearer {key}"},
                          json={"model": model, "temperature": 0.1, "messages": [
                              {"role": "system", "content": SYSTEM_PROMPT},
                              {"role": "user", "content": json.dumps(payload, default=str)}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    except Exception:
        return None


def generate_report(payload: dict) -> tuple[str, str]:
    """Return (report_markdown, provider_used)."""
    provider = CONFIG["report"]["provider"]
    order = {"auto": ["ollama", "openai"], "ollama": ["ollama"], "openai": ["openai"], "template": []}[provider]
    for name in order:
        text = _ollama(payload) if name == "ollama" else _openai(payload)
        if text:
            model = CONFIG["report"]["ollama_model"] if name == "ollama" else os.getenv("OPENAI_MODEL")
            return text, f"{name}:{model}"
    return template_report(payload), "template"
