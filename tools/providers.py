"""Provider abstraction for image/video generation backends.

Supports multiple providers (Grok, Gemini, future: Kling, Qwen, etc.)
via a config-driven architecture. Each provider implements generate_image()
and optionally generate_video() using raw HTTP requests.
"""

from __future__ import annotations

import abc
import base64
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import requests
from PIL import Image

TOOLS_DIR = Path(__file__).parent


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

class ProviderConfig:
    """Resolved configuration for a single provider."""

    def __init__(self, name: str, data: dict):
        self.name = name
        self.type: str = data["type"]
        self.base_url: str = data["base_url"].rstrip("/")
        self.api_key: str = self._resolve_api_key(data)
        self.image_model: str = data.get("image_model", "")
        self.video_model: str = data.get("video_model", "")
        self.image_cost: int = data.get("image_cost", 2)
        self.video_cost_per_sec: int = data.get("video_cost_per_sec", 5)
        self.image_sizes: list[str] = data.get("image_sizes", ["1K", "2K"])
        self.image_aspect_ratios: list[str] = data.get("image_aspect_ratios", ["1:1"])
        # Endpoint overrides (default to standard OpenAI-compatible paths)
        self.image_endpoint: str = data.get("image_endpoint", "/v1/images/generations")
        self.image_edit_endpoint: str = data.get("image_edit_endpoint", "/v1/images/edits")
        self.video_endpoint: str = data.get("video_endpoint", "/v1/videos/generations")
        self.video_poll_endpoint: str = data.get("video_poll_endpoint", "/v1/videos/{id}")
        self.video_poll_interval: int = data.get("video_poll_interval", 5)
        self.video_timeout: int = data.get("video_timeout", 600)

    @staticmethod
    def _resolve_api_key(data: dict) -> str:
        if data.get("api_key"):
            return data["api_key"]
        env_var = data.get("api_key_env", "")
        key = os.environ.get(env_var, "")
        if not key:
            raise ValueError(
                f"No API key for provider. Set 'api_key' in config or env var '{env_var}'"
            )
        return key


class ProviderConfigFile:
    """Top-level config file with multiple providers."""

    def __init__(self, data: dict):
        self.default_provider: str = data.get("default_provider", "")
        self._providers_data: dict = data.get("providers", {})

    def get_provider_names(self) -> list[str]:
        return list(self._providers_data.keys())

    def get_provider_config(self, name: str) -> ProviderConfig:
        if name not in self._providers_data:
            available = ", ".join(self.get_provider_names())
            raise ValueError(f"Unknown provider '{name}'. Available: {available}")
        return ProviderConfig(name, self._providers_data[name])

    def get_default_provider_config(self) -> ProviderConfig:
        if not self.default_provider:
            raise ValueError("No default_provider set in config")
        return self.get_provider_config(self.default_provider)


def load_provider_config(config_path: str | None = None) -> ProviderConfigFile:
    """Load provider config from file.

    Resolution order (first found wins):
    1. Explicit config_path argument
    2. assets/provider_config.json (project-local override)
    3. {TOOLS_DIR}/provider_config.json (shipped default)
    """
    candidates: list[Path] = []
    if config_path:
        candidates.append(Path(config_path))
    candidates.append(Path("assets/provider_config.json"))
    candidates.append(TOOLS_DIR / "provider_config.json")

    for path in candidates:
        if path.exists():
            with open(path) as f:
                data = json.load(f)
            print(f"Loaded provider config: {path}", file=sys.stderr)
            return ProviderConfigFile(data)

    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"No provider config found. Searched: {searched}")


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def mime_for_image(path: Path) -> str:
    """Detect image MIME type from file extension."""
    return {
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".png": "image/png", ".webp": "image/webp",
    }.get(path.suffix.lower(), "image/png")


def image_data_uri(image_path: Path) -> str:
    """Load image and return as base64 data URI."""
    b64 = base64.b64encode(image_path.read_bytes()).decode()
    mime = mime_for_image(image_path)
    return f"data:{mime};base64,{b64}"


# ---------------------------------------------------------------------------
# Base Provider
# ---------------------------------------------------------------------------

class BaseProvider(abc.ABC):
    """Abstract base for generation providers."""

    def __init__(self, config: ProviderConfig):
        self.config = config

    @abc.abstractmethod
    def generate_image(
        self,
        prompt: str,
        output: Path,
        *,
        size: str = "1K",
        aspect_ratio: str = "1:1",
        reference_image: Optional[Path] = None,
    ) -> None:
        """Generate an image and save to output path. Raises on failure."""
        ...

    def generate_video(
        self,
        prompt: str,
        output: Path,
        *,
        reference_image: Path,
        duration: int = 5,
        resolution: str = "720p",
    ) -> None:
        """Generate a video and save to output path. Raises on failure."""
        raise NotImplementedError(f"Provider '{self.config.name}' does not support video generation")

    def supports_image(self) -> bool:
        return bool(self.config.image_model)

    def supports_video(self) -> bool:
        return bool(self.config.video_model)

    def get_image_cost(self, size: str) -> int:
        return self.config.image_cost

    def get_video_cost(self, duration: int) -> int:
        return duration * self.config.video_cost_per_sec


# ---------------------------------------------------------------------------
# Grok via OpenAI-compatible REST API
# ---------------------------------------------------------------------------

class GrokOpenAIProvider(BaseProvider):
    """Grok image/video via OpenAI-compatible REST API.

    Works with api.x.ai official API and any third-party proxy
    that implements the OpenAI images/generations and videos/generations endpoints.
    """

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }

    def generate_image(
        self,
        prompt: str,
        output: Path,
        *,
        size: str = "1K",
        aspect_ratio: str = "1:1",
        reference_image: Optional[Path] = None,
    ) -> None:
        headers = self._headers()

        if reference_image:
            # Image-to-image: use /edits endpoint
            url = f"{self.config.base_url}{self.config.image_edit_endpoint}"
            ref_uri = image_data_uri(reference_image)
            body = {
                "model": self.config.image_model,
                "prompt": prompt,
                "image": {"url": ref_uri, "type": "image_url"},
                "response_format": "b64_json",
                "n": 1,
            }
        else:
            # Text-to-image: use /generations endpoint
            url = f"{self.config.base_url}{self.config.image_endpoint}"
            body = {
                "model": self.config.image_model,
                "prompt": prompt,
                "response_format": "b64_json",
                "n": 1,
                "size": size,
                "aspect_ratio": aspect_ratio,
            }

        resp = requests.post(url, headers=headers, json=body, timeout=120)
        if resp.status_code != 200:
            error_detail = ""
            try:
                error_detail = resp.json()
            except Exception:
                error_detail = resp.text[:500]
            raise RuntimeError(
                f"Image generation failed (HTTP {resp.status_code}): {error_detail}"
            )

        resp_json = resp.json()
        if "data" not in resp_json or not resp_json["data"]:
            raise RuntimeError(f"No image data in response: {json.dumps(resp_json)[:500]}")

        item = resp_json["data"][0]
        img_bytes: bytes

        if "b64_json" in item:
            img_bytes = base64.b64decode(item["b64_json"])
        elif "url" in item:
            img_bytes = requests.get(item["url"], timeout=60).content
        else:
            raise RuntimeError(f"No image data in response item: {list(item.keys())}")

        # Convert to PNG (providers may return JPEG)
        img = Image.open(io.BytesIO(img_bytes))
        img.save(output, format="PNG")

    def generate_video(
        self,
        prompt: str,
        output: Path,
        *,
        reference_image: Path,
        duration: int = 5,
        resolution: str = "720p",
    ) -> None:
        headers = self._headers()

        # Step 1: Submit generation request
        url = f"{self.config.base_url}{self.config.video_endpoint}"
        ref_uri = image_data_uri(reference_image)
        body = {
            "model": self.config.video_model,
            "prompt": prompt,
            "image": {"url": ref_uri, "type": "image_url"},
            "duration": duration,
            "resolution": resolution,
        }

        resp = requests.post(url, headers=headers, json=body, timeout=60)
        if resp.status_code != 200:
            error_detail = ""
            try:
                error_detail = resp.json()
            except Exception:
                error_detail = resp.text[:500]
            raise RuntimeError(
                f"Video generation submit failed (HTTP {resp.status_code}): {error_detail}"
            )

        resp_json = resp.json()
        request_id = resp_json.get("request_id") or resp_json.get("id")
        if not request_id:
            raise RuntimeError(f"No request_id in video response: {json.dumps(resp_json)[:500]}")

        print(f"  Video request_id: {request_id}", file=sys.stderr)

        # Step 2: Poll until complete
        poll_url = self.config.video_poll_endpoint.replace("{id}", request_id)
        poll_full_url = f"{self.config.base_url}{poll_url}"
        video_data = self._poll_video(poll_full_url, headers)

        # Step 3: Download MP4
        video_url = video_data.get("video", {}).get("url")
        if not video_url:
            raise RuntimeError(f"No video URL in completed response: {json.dumps(video_data)[:500]}")

        print(f"  Downloading video...", file=sys.stderr)
        dl = requests.get(video_url, timeout=120)
        dl.raise_for_status()
        output.write_bytes(dl.content)

    def _poll_video(self, poll_url: str, headers: dict) -> dict:
        """Poll GET /v1/videos/{id} until status=='done' or timeout."""
        start = time.time()
        consecutive_failures = 0

        while time.time() - start < self.config.video_timeout:
            try:
                resp = requests.get(poll_url, headers=headers, timeout=30)
                resp.raise_for_status()
                consecutive_failures = 0
            except Exception as e:
                consecutive_failures += 1
                if consecutive_failures >= 3:
                    raise RuntimeError(f"Video polling failed after 3 consecutive errors: {e}")
                print(f"  Poll error ({consecutive_failures}/3): {e}", file=sys.stderr)
                time.sleep(self.config.video_poll_interval)
                continue

            data = resp.json()
            status = data.get("status", "")

            if status == "done":
                return data
            elif status in ("failed", "cancelled"):
                error_msg = data.get("error", "Unknown error")
                raise RuntimeError(f"Video generation failed (status={status}): {error_msg}")

            elapsed = int(time.time() - start)
            print(f"  Video status: {status} ({elapsed}s elapsed)", file=sys.stderr)
            time.sleep(self.config.video_poll_interval)

        raise TimeoutError(
            f"Video generation timed out after {self.config.video_timeout}s"
        )


# ---------------------------------------------------------------------------
# Gemini via google-genai SDK (kept as-is)
# ---------------------------------------------------------------------------

class GeminiSDKProvider(BaseProvider):
    """Gemini image generation using google-genai SDK."""

    MODEL = "gemini-3.1-flash-image-preview"
    SIZES = ["512", "1K", "2K", "4K"]
    COSTS = {"512": 5, "1K": 7, "2K": 10, "4K": 15}
    ASPECT_RATIOS = [
        "1:1", "1:4", "1:8", "2:3", "3:2", "3:4", "4:1", "4:3",
        "4:5", "5:4", "8:1", "9:16", "16:9", "21:9",
    ]

    def __init__(self, config: ProviderConfig):
        super().__init__(config)
        # Lazy import — only needed when Gemini is actually used
        from google import genai
        from google.genai import types
        self._genai = genai
        self._types = types

    def generate_image(
        self,
        prompt: str,
        output: Path,
        *,
        size: str = "1K",
        aspect_ratio: str = "1:1",
        reference_image: Optional[Path] = None,
    ) -> None:
        config = self._types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            image_config=self._types.ImageConfig(
                image_size=size,
                aspect_ratio=aspect_ratio,
            ),
        )

        contents = []
        if reference_image:
            if not reference_image.exists():
                raise FileNotFoundError(f"Reference image not found: {reference_image}")
            contents.append(
                self._types.Part.from_bytes(
                    data=reference_image.read_bytes(),
                    mime_type=mime_for_image(reference_image),
                )
            )
        contents.append(prompt)

        client = self._genai.Client()
        response = client.models.generate_content(
            model=self.MODEL,
            contents=contents,
            config=config,
        )

        if response.parts is None:
            reason = "unknown"
            if response.candidates and response.candidates[0].finish_reason:
                reason = response.candidates[0].finish_reason
            raise RuntimeError(f"Gemini generation blocked (reason: {reason})")

        for part in response.parts:
            if part.inline_data is not None:
                img = Image.open(io.BytesIO(part.inline_data.data))
                img.save(output, format="PNG")
                return

        raise RuntimeError("Gemini returned no image data")

    def get_image_cost(self, size: str) -> int:
        return self.COSTS.get(size, 7)

    @property
    def image_sizes(self) -> list[str]:
        return self.SIZES

    @property
    def image_aspect_ratios(self) -> list[str]:
        return self.ASPECT_RATIOS


# ---------------------------------------------------------------------------
# Provider Registry & Factory
# ---------------------------------------------------------------------------

PROVIDER_REGISTRY: dict[str, type[BaseProvider]] = {
    "openai-compatible": GrokOpenAIProvider,
    "gemini": GeminiSDKProvider,
}


def create_provider(config: ProviderConfig) -> BaseProvider:
    """Factory: instantiate the right provider class based on config type."""
    cls = PROVIDER_REGISTRY.get(config.type)
    if cls is None:
        available = ", ".join(PROVIDER_REGISTRY.keys())
        raise ValueError(
            f"Unknown provider type '{config.type}'. Available: {available}"
        )
    return cls(config)


def resolve_provider(
    args_provider: str | None,
    args_model: str | None,
    config_file: ProviderConfigFile,
) -> BaseProvider:
    """Determine which provider to use based on --provider, --model, or defaults.

    Priority: --provider > --model > config default_provider
    """
    # --provider takes highest priority
    if args_provider:
        pc = config_file.get_provider_config(args_provider)
        return create_provider(pc)

    # --model is legacy backward compat
    if args_model == "gemini":
        pc = config_file.get_provider_config("gemini")
        return create_provider(pc)

    # Default provider
    pc = config_file.get_default_provider_config()
    return create_provider(pc)
