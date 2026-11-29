"""VEN-VL's image adapter for VLMEvalKit."""

import os

from PIL import Image

from .base import BaseModel


class VENVL(BaseModel):
    INTERLEAVE = True
    allowed_types = ["text", "image"]

    def __init__(self):
        super().__init__()
        from ven_vl.inference import VENVLInference

        model_path = os.environ.get("VEN_VL_MODEL_PATH")
        if not model_path:
            raise ValueError("Set VEN_VL_MODEL_PATH to the checkpoint directory or Hugging Face model ID.")
        self.inference = VENVLInference(
            model_path, max_new_tokens=int(os.environ.get("VEN_VL_MAX_NEW_TOKENS", "4096"))
        )

    def generate_inner(self, message, dataset=None):
        images, content = [], []
        for item in message:
            if item["type"] == "text":
                content.append(item["value"])
            else:
                with Image.open(item["value"]) as image:
                    images.append(image.convert("RGB"))
                content.append("<image>\n")
        return self.inference.predict(images, "".join(content))
