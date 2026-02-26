"""
Style prompt configurations for the AI Room Styling System.

Each style has a "positive" prompt (what to generate) and a "negative" prompt
(what to avoid).  All prompts end with QUALITY_MODIFIERS baked into the
positive component to ensure consistent output quality.

The single base SDXL model is used for ALL styles via prompt engineering.

References:
    SDD Section 6.3 (StyleManager.STYLE_PROMPTS)
    TechStack.md Section 15.5 (prompt engineering strategy)
"""

from src.config.constants import NEGATIVE_UNIVERSAL, QUALITY_MODIFIERS

# ---------------------------------------------------------------------------
# Per-style prompt pairs  (positive, negative)
# ---------------------------------------------------------------------------

STYLE_PROMPTS: dict = {
    "modern": {
        "positive": (
            "modern interior design, contemporary style, clean lines, "
            "minimalist furniture, neutral color palette, white walls, "
            "geometric shapes, sleek surfaces, ambient lighting, "
            f"{QUALITY_MODIFIERS}"
        ),
        "negative": (
            f"cluttered, messy, outdated, vintage, ornate, "
            f"dark, {NEGATIVE_UNIVERSAL}"
        ),
    },
    "minimal": {
        "positive": (
            "minimalist japandi interior, scandinavian design, "
            "natural wood accents, warm white walls, simple furniture, "
            "negative space, zen atmosphere, natural light, "
            f"{QUALITY_MODIFIERS}"
        ),
        "negative": (
            f"cluttered, busy, ornate, colorful, maximalist, " f"{NEGATIVE_UNIVERSAL}"
        ),
    },
    "luxury": {
        "positive": (
            "luxury interior design, high-end elegant style, "
            "marble flooring, gold brass accents, velvet furniture, "
            "crystal chandelier, premium materials, rich textures, "
            f"{QUALITY_MODIFIERS}"
        ),
        "negative": (f"cheap, plastic, sparse, plain, " f"{NEGATIVE_UNIVERSAL}"),
    },
}
