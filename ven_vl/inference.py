"""Image inference shared by evaluation entry points."""

from pathlib import Path

from PIL import Image
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, GenerationConfig

from .image_processing import expand2square, process_anyres_image, tokenizer_image_token
from .model.modeling_ven_vl_qwen3 import MELlavaQwen3QMoEConfig, MELlavaQwen3QMoEForCausalLM
from .model.vision.encoders import CLIP_ID, RADIO_FILENAME, RADIOTower


class VENVLInference:
    def __init__(self, model_path, max_new_tokens=4096, use_cache=True, device="cuda"):
        checkpoint = Path(model_path).expanduser()
        if not checkpoint.is_dir():
            if checkpoint.is_absolute() or model_path.startswith(("./", "../")):
                raise FileNotFoundError(checkpoint)
            checkpoint = Path(snapshot_download(
                repo_id=model_path,
                allow_patterns=["*.json", "*.txt", "*.safetensors", RADIO_FILENAME, "clip/*.json"],
            ))
        radio_path = checkpoint / RADIO_FILENAME
        if not radio_path.is_file():
            raise FileNotFoundError(f"Missing RADIO v2.5-H weights: {radio_path}")
        clip_source = checkpoint / "clip"
        if not clip_source.is_dir():
            clip_source = CLIP_ID

        self.device = torch.device(device)
        if self.device.type == "cuda":
            major, _ = torch.cuda.get_device_capability(self.device)
            dtype = torch.bfloat16 if major >= 8 else torch.float16
        else:
            dtype = torch.float32
        config = MELlavaQwen3QMoEConfig.from_pretrained(checkpoint)
        self.model, load_info = MELlavaQwen3QMoEForCausalLM.from_pretrained(
            checkpoint, config=config, radio=RADIOTower(radio_path),
            clip_source=str(clip_source), torch_dtype=dtype,
            attn_implementation="sdpa", use_safetensors=True, output_loading_info=True,
            device_map={"": str(self.device)},
        )
        if load_info["missing_keys"] or load_info["unexpected_keys"]:
            raise ValueError(f"VEN-VL checkpoint did not match the architecture: {load_info}")
        self.model.to(dtype=dtype).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive.")
        generation_path = checkpoint / "generation_config.json"
        if generation_path.is_file():
            eos = GenerationConfig.from_pretrained(checkpoint).eos_token_id
        else:
            eos = config.eos_token_id
        self.stop_tokens = {eos} if isinstance(eos, int) else set(eos)
        self.max_new_tokens = max_new_tokens
        self.use_cache = use_cache

    def _prepare_image(self, image):
        clip, radio = self.model.model.vision_tower.vision_towers
        clip_pixels = process_anyres_image(
            image, clip.image_processor, self.model.config.image_grid_pinpoints
        )
        radio_processor = radio.image_processor
        square = expand2square(image, tuple(int(x * 255) for x in radio_processor.image_mean))
        radio_pixels = radio_processor.preprocess(square, return_tensors="pt")["pixel_values"]
        tensor_options = {"device": self.device, "dtype": self.model.dtype}
        return clip_pixels.to(**tensor_options), radio_pixels.to(**tensor_options), image.size

    def predict(self, image, content):
        """Answer a prompt containing one placeholder per supplied image."""
        images = [image] if isinstance(image, Image.Image) else image
        if not images:
            raise ValueError("VEN-VL expects at least one image.")
        prompt = (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{content}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        input_ids = tokenizer_image_token(prompt, self.tokenizer, return_tensors="pt")
        tokens = self.model.generate_images(
            input_ids.to(self.device), [self._prepare_image(image) for image in images], self.max_new_tokens,
            use_cache=self.use_cache, stop_tokens=self.stop_tokens,
        )
        return self.tokenizer.decode(tokens, skip_special_tokens=True)
