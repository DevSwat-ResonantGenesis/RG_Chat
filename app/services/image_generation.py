"""Image generation for Resonant Chat via OpenAI gpt-image.

Each image's token usage is recorded on the request's usage meter, so it is charged together
with the chat message. Keys are passed per call (the service is shared between requests)."""
import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import httpx
from rg_llm import metering

logger = logging.getLogger(__name__)

IMAGE_MODEL = os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-2")
_SIZES = {"1024x1024", "1536x1024", "1024x1536"}
_LEGACY_SIZES = {"1792x1024": "1536x1024", "1024x1792": "1024x1536"}
_QUALITY = {"standard": "medium", "hd": "high", "low": "low", "medium": "medium", "high": "high"}


class GeneratedImage:
    """Represents a generated image."""

    def __init__(
        self,
        url: Optional[str] = None,
        base64_data: Optional[str] = None,
        revised_prompt: Optional[str] = None,
        model: str = IMAGE_MODEL,
        size: str = "1024x1024",
        created_at: Optional[datetime] = None,
    ):
        self.url = url
        self.base64_data = base64_data
        self.revised_prompt = revised_prompt
        self.model = model
        self.size = size
        self.created_at = created_at or datetime.now()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "url": self.url,
            "base64_data": self.base64_data,
            "revised_prompt": self.revised_prompt,
            "model": self.model,
            "size": self.size,
            "created_at": self.created_at.isoformat(),
        }


def _real_key(key: Optional[str]) -> Optional[str]:
    key = (key or "").strip()
    return key if len(key) >= 20 and "placeholder" not in key.lower() else None


class ImageGenerationService:
    timeout = 180.0

    async def generate(
        self,
        prompt: str,
        size: str = "1024x1024",
        quality: str = "medium",
        user_openai_key: Optional[str] = None,
        **_ignored: Any,
    ) -> List[GeneratedImage]:
        """Generate one image. Uses the user's own OpenAI key if given, else the platform key."""
        user_key = _real_key(user_openai_key)
        api_key = user_key or _real_key(os.getenv("OPENAI_API_KEY"))
        if not api_key:
            raise ValueError("Image generation is not available: no OpenAI key configured.")
        size = _LEGACY_SIZES.get(size, size)
        if size not in _SIZES:
            size = "1024x1024"
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                "https://api.openai.com/v1/images/generations",
                headers={"Authorization": f"Bearer {api_key}"},
                json={"model": IMAGE_MODEL, "prompt": prompt, "n": 1, "size": size,
                      "quality": _QUALITY.get(quality, "medium")},
            )
        try:
            data = resp.json()
        except ValueError:
            data = {}
        if resp.status_code != 200:
            message = (data.get("error") or {}).get("message") or resp.text[:200]
            raise ValueError(f"Image generation failed: {message}")
        metering.record_usage({"kind": "image", "model": IMAGE_MODEL, "usage": data.get("usage") or {},
                               "key_source": "user" if user_key else "platform"})
        images = [GeneratedImage(url=item.get("url"), base64_data=item.get("b64_json"),
                                 revised_prompt=item.get("revised_prompt"), model=IMAGE_MODEL, size=size)
                  for item in data.get("data", [])]
        logger.info("Generated %d image(s) with %s", len(images), IMAGE_MODEL)
        return images

    def extract_image_prompt(self, message: str) -> str:
        """Extract the image generation prompt from a user message."""
        prefixes = [
            "generate an image of", "generate image of", "create an image of", "create image of",
            "make an image of", "make image of", "generate a picture of", "create a picture of",
            "make a picture of", "draw me", "draw a", "draw", "paint me", "paint a", "paint",
            "can you generate", "can you create", "can you make", "please generate", "please create",
            "please make", "i want", "i need", "show me",
        ]
        lowered = message.lower()
        for prefix in prefixes:
            if lowered.startswith(prefix):
                return message[len(prefix):].strip()
        return message.strip()


image_generation = ImageGenerationService()
