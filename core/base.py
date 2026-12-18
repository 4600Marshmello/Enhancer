"""Engine interface, image types and the result object shared by every backend."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

MODES: tuple[str, ...] = ("auto", "enhance", "colour", "4k", "8k", "face", "denoise")

MODE_LABELS: dict[str, str] = {
    "auto": "Auto",
    "enhance": "Enhance",
    "colour": "Colour",
    "4k": "4K",
    "8k": "8K",
    "face": "Face",
    "denoise": "Denoise",
}

MODE_HINTS: dict[str, str] = {
    "auto": "Detect the image type and pick the best pipeline",
    "enhance": "Balanced clean-up and detail without face restoration",
    "colour": "Colour, contrast and tone only - no resizing",
    "4k": "Long side up to 3840 px",
    "8k": "Long side up to 7680 px (profile limited)",
    "face": "Force the portrait pipeline with face restoration",
    "denoise": "Remove noise and compression artifacts, no upscaling",
}

IMAGE_TYPES: tuple[str, ...] = (
    "portrait",
    "jewellery",
    "old",
    "compressed",
    "lowlight",
    "landscape",
    "text",
    "anime",
)

TYPE_LABELS: dict[str, str] = {
    "portrait": "Portrait",
    "jewellery": "Jewellery / fashion",
    "old": "Old / low resolution",
    "compressed": "Compressed JPEG",
    "lowlight": "Low light",
    "landscape": "Landscape",
    "text": "Text / graphic",
    "anime": "Anime / illustration",
}


class EnhanceError(RuntimeError):
    """Raised when an image cannot be processed. Message is user friendly."""


@dataclass
class EnhanceResult:
    output_path: str
    mode: str
    image_type: str
    width: int
    height: int
    elapsed: float
    engine: str = "opencv"
    note: str = ""
    extras: dict = field(default_factory=dict)

    @property
    def type_label(self) -> str:
        return TYPE_LABELS.get(self.image_type, self.image_type)

    @property
    def mode_label(self) -> str:
        return MODE_LABELS.get(self.mode, self.mode)

    @property
    def resolution(self) -> str:
        return f"{self.width} x {self.height}"


class Engine(ABC):
    """A pluggable enhancement backend."""

    name: str = "base"

    @abstractmethod
    async def enhance(self, input_path: str, output_path: str, mode: str) -> EnhanceResult:
        """Process ``input_path`` into ``output_path`` and return the result metadata."""

    def supports(self, mode: str) -> bool:
        return mode in MODES
