"""CLIP and RADIO towers for the released VEN-VL checkpoint."""

from hashlib import file_digest
from pathlib import Path

import torch
from torch import nn
from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModel, SamImageProcessor


CLIP_ID = "openai/clip-vit-large-patch14-336"
RADIO_FILENAME = "radio_v2.5-h.pth.tar"
RADIO_SHA256 = "167ca9a324bb5a58292d73b947a2699211f89a60d64502dda0410677e1637247"


class CLIPTower(nn.Module):
    def __init__(self, config, source):
        super().__init__()
        self.image_processor = CLIPImageProcessor.from_pretrained(source)
        vision_config = CLIPVisionConfig.from_pretrained(source)
        self.vision_tower = CLIPVisionModel(vision_config)
        self.select_layer = config.mm_vision_select_layer

    def forward(self, pixels):
        result = self.vision_tower(pixels, output_hidden_states=True)
        return result.hidden_states[self.select_layer][:, 1:]


class RADIOTower(nn.Module):
    def __init__(self, weights):
        super().__init__()
        # Torch Hub deserializes this particular NVIDIA archive with pickle.
        with Path(weights).open("rb") as archive:
            if file_digest(archive, "sha256").hexdigest() != RADIO_SHA256:
                raise ValueError(f"RADIO weights do not match the official v2.5-H archive: {weights}")
        self.image_processor = SamImageProcessor(
            size={"longest_edge": 384},
            pad_size={"height": 384, "width": 384},
            do_pad=False,
            do_normalize=True,
        )
        source = Path(__file__).resolve().parents[2] / "_vendor" / "radio_source"
        self.vision_tower = torch.hub.load(
            str(source), "radio_model", version=str(weights), source="local"
        )
        self.vision_tower.make_preprocessor_external()

    def forward(self, pixels):
        _, features = self.vision_tower(pixels)
        return features


class DualVisionTower(nn.Module):
    def __init__(self, clip, radio):
        super().__init__()
        self.vision_towers = nn.ModuleList([clip, radio])

    def forward(self, clip_pixels, radio_pixels):
        clip, radio = self.vision_towers
        return clip(clip_pixels), radio(radio_pixels)
