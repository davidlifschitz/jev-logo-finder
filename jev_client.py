"""Minimal TypeSafe System One (Jev) client with image + Box support.

API: POST https://api.typesafe.ai/v1/systemone
Auth: Authorization: Bearer $TYPESAFE_API_KEY
Images/Box need the `TypeSafe-Danger-Zone-Images: true` header and Jev 1.14.

Docs: https://docs.typesafe.ai/images.md and https://docs.typesafe.ai/primitives/box.md
"""
from __future__ import annotations

import base64
import io
import json
import os
import time
import uuid

import requests
from PIL import Image

ENDPOINT = "https://api.typesafe.ai/v1/systemone"
DEFAULT_MODEL = "jev-1.14.0"  # Box questions need Jev 1.14
PRICE_PER_BILLION_INPUT_TOKENS = 42.0  # USD, typesafe.ai pricing at time of writing


class JevError(RuntimeError):
    pass


def image_asset(img: Image.Image, fmt: str = "png") -> tuple[str, dict]:
    """Return (reference, asset) for one image. Jev requires 280..1568 px per side."""
    w, h = img.size
    if not (280 <= w <= 1568 and 280 <= h <= 1568):
        raise ValueError(f"image side out of Jev range 280..1568: {img.size}")
    buf = io.BytesIO()
    if fmt == "png":
        img.convert("RGB").save(buf, "PNG")
    else:
        img.convert("RGB").save(buf, "JPEG", quality=92)
    ref = f"{uuid.uuid4()}-img"
    asset = {"type": "image", "format": fmt, "data_base64": base64.b64encode(buf.getvalue()).decode("ascii")}
    return ref, asset


class JevClient:
    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL, timeout: float = 180.0):
        self.api_key = api_key or os.environ.get("TYPESAFE_API_KEY", "")
        if not self.api_key:
            raise JevError("TYPESAFE_API_KEY is not set")
        self.model = model
        self.timeout = timeout
        self.usage_input_tokens = 0
        self.usage_output_tokens = 0
        self.requests = 0

    @property
    def estimated_cost_usd(self) -> float:
        return self.usage_input_tokens / 1e9 * PRICE_PER_BILLION_INPUT_TOKENS

    def system_one(self, state, questions: dict, assets: dict | None = None,
                   images: bool = True, max_retries: int = 3) -> dict:
        """Ask typed questions about `state`. Returns the full response dict."""
        body: dict = {"model": self.model, "state": state, "questions": questions}
        if assets:
            body["assets"] = assets
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if images:
            headers["TypeSafe-Danger-Zone-Images"] = "true"

        last_err: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                resp = requests.post(ENDPOINT, headers=headers, json=body, timeout=self.timeout)
            except requests.RequestException as e:  # network hiccup: retry
                last_err = e
                time.sleep(2 ** attempt)
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                last_err = JevError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                time.sleep(2 ** attempt * 2)
                continue
            if resp.status_code != 200:
                raise JevError(f"HTTP {resp.status_code}: {resp.text[:500]}")
            data = resp.json()
            usage = data.get("usage", {})
            self.usage_input_tokens += int(usage.get("input_tokens", 0))
            self.usage_output_tokens += int(usage.get("output_tokens", 0))
            self.requests += 1
            return data
        raise JevError(f"Jev request failed after retries: {last_err}")

    # -- typed question helpers -------------------------------------------------
    @staticmethod
    def noul(instructions, true: str, false: str) -> dict:
        return {"type": "noul", "instructions": instructions,
                "criteria": {"true": true, "false": false}}

    @staticmethod
    def score(instructions, levels: list[str]) -> dict:
        return {"type": "score", "instructions": instructions, "criteria": levels}

    @staticmethod
    def choice(instructions, criteria: dict) -> dict:
        return {"type": "choice", "instructions": instructions, "criteria": criteria}

    @staticmethod
    def box(instructions) -> dict:
        return {"type": "box", "instructions": instructions}
