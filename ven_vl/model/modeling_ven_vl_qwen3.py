"""VEN-VL checkpoint architecture."""

import torch
from torch import nn
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

from .hte import VisualMoE, decoder_forward
from .mke import ensemble, insert_visual_embeddings
from .vision.encoders import CLIPTower, DualVisionTower
from .vision.projectors import PixelShuffleProjector, SimpleMultiProjector


class MELlavaQwen3QMoEConfig(Qwen3Config):
    model_type = "me_llava_qwen3_qmoe"


class MELlavaQwen3QMoEForCausalLM(Qwen3ForCausalLM):
    config_class = MELlavaQwen3QMoEConfig

    @classmethod
    def can_generate(cls):
        # Use generate_images, which manages per-layer compacted caches.
        return False

    def __init__(self, config, radio, clip_source):
        super().__init__(config)
        clip = CLIPTower(config, clip_source)
        self.model.vision_tower = DualVisionTower(clip, radio)
        self.model.mm_projector = SimpleMultiProjector([
            PixelShuffleProjector(clip.vision_tower.config.hidden_size, config.hidden_size, (2, 2)),
            PixelShuffleProjector(1280, config.hidden_size, (2, 2)),
        ])
        self.model.image_newline = nn.Parameter(torch.empty(config.hidden_size))
        for index, num_experts in zip(config.moe["moe_layers_idx"], config.moe["num_experts"]):
            decoder = self.model.layers[index]
            decoder.mlp = VisualMoE(config, decoder.mlp, num_experts)

    def generate_image(self, input_ids, clip_pixels, radio_pixels, image_size,
                       max_new_tokens, repetition_penalty=1.1, use_cache=True, stop_tokens=None):
        return self.generate_images(
            input_ids, [(clip_pixels, radio_pixels, image_size)], max_new_tokens,
            repetition_penalty=repetition_penalty, use_cache=use_cache, stop_tokens=stop_tokens,
        )

    @torch.inference_mode()
    def generate_images(self, input_ids, images, max_new_tokens, repetition_penalty=1.1,
                        use_cache=True, stop_tokens=None):
        visual = [ensemble(self.model, *image) for image in images]
        embeddings, mask = insert_visual_embeddings(self.model, input_ids, visual)
        if stop_tokens is None:
            stop_tokens = {self.config.eos_token_id}
        output = []
        cache = DynamicCache() if use_cache else None
        positions = torch.arange(embeddings.shape[1], device=embeddings.device)[None]
        for _ in range(max_new_tokens):
            state = decoder_forward(self.model, embeddings, mask, positions, cache)
            logits = self.lm_head(state)[0, -1].float()
            if output and repetition_penalty != 1:
                scores = logits[output]
                logits[output] = torch.where(scores < 0, scores * repetition_penalty,
                                             scores / repetition_penalty)
            token = logits.argmax().item()
            output.append(token)
            if token in stop_tokens:
                break
            next_embedding = self.model.embed_tokens(positions.new_tensor([[token]]))
            if use_cache:
                embeddings = next_embedding
                positions = positions[:, -1:] + 1
                mask = mask.new_zeros((1, 1))
            else:
                embeddings = torch.cat([embeddings, next_embedding], dim=1)
                positions = torch.cat([positions, positions[:, -1:] + 1], dim=1)
                mask = torch.cat([mask, mask.new_zeros((1, 1))], dim=1)
        return output
