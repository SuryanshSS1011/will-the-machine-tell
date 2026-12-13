"""List the exact model IDs each provider offers, so config.toml can pin them.

  python -m harness.list_models anthropic            # needs ANTHROPIC_API_KEY
  python -m harness.list_models google               # needs GEMINI_API_KEY
  python -m harness.list_models openrouter [--open]  # no key needed; --open keeps open-weight models only
  ... [--filter text]                                 # case-insensitive substring filter on the ID
"""
from __future__ import annotations

import argparse
import os

from .core import load_env

load_env()
import sys

import requests


def anthropic():
    r = requests.get("https://api.anthropic.com/v1/models?limit=1000", timeout=30,
                     headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"})
    r.raise_for_status()
    return [(m["id"], m.get("display_name", ""), m.get("created_at", "")[:10]) for m in r.json()["data"]]


def google():
    r = requests.get("https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000", timeout=30,
                     headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]})
    r.raise_for_status()
    return [(m["name"].split("/", 1)[1], m.get("displayName", ""), m.get("version", ""))
            for m in r.json()["models"] if "generateContent" in m.get("supportedGenerationMethods", [])]


def openrouter(open_only):
    r = requests.get("https://openrouter.ai/api/v1/models", timeout=30)
    r.raise_for_status()
    rows = []
    for m in r.json()["data"]:
        hf = m.get("hugging_face_id") or ""
        if open_only and not hf:
            continue
        p = m.get("pricing", {})
        price = f"${float(p.get('prompt', 0)) * 1e6:.2f}/${float(p.get('completion', 0)) * 1e6:.2f} per M tok"
        rows.append((m["id"], hf or "(closed)", price))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("provider", choices=["anthropic", "google", "openrouter"])
    ap.add_argument("--filter", default="")
    ap.add_argument("--open", action="store_true")
    a = ap.parse_args()
    try:
        rows = {"anthropic": anthropic, "google": google}.get(a.provider, lambda: openrouter(a.open))()
    except KeyError as e:
        sys.exit(f"Set the {e} environment variable first.")
    rows = [r for r in rows if a.filter.lower() in r[0].lower()]
    for r in sorted(rows):
        print(f"{r[0]:55s} {r[1]:45s} {r[2]}")
    print(f"{len(rows)} models")


if __name__ == "__main__":
    main()
