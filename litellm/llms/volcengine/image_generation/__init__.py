"""
Volcengine Image Generation Module
"""

from litellm.llms.base_llm.image_generation.transformation import (
    BaseImageGenerationConfig,
)

from .transformation import VolcEngineImageGenerationConfig

__all__ = [
    "VolcEngineImageGenerationConfig",
]


def get_volcengine_image_generation_config(model: str) -> BaseImageGenerationConfig:
    """
    Get the image generation config for Volcengine models.
    
    Args:
        model: The model name
        
    Returns:
        VolcEngineImageGenerationConfig instance
    """
    return VolcEngineImageGenerationConfig()
