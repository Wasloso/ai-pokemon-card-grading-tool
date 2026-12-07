import torch
from PIL import Image, ImageOps
from torchvision import transforms

MODEL_NAME = "convnextv2_tiny.fcmae_ft_in22k_in1k"
FEATURE_DIM = 768
IMAGE_SIZE = 224
PAD_VALUE = 127

# Keep the complete crop, preserve aspect ratio and pad to a square
def prepare_corner(image: Image.Image, *, color_mode: str = "grayscale") -> Image.Image:
    if color_mode == "grayscale":
        image = ImageOps.grayscale(image).convert("RGB")
    elif color_mode == "rgb":
        image = image.convert("RGB")
    else:
        raise ValueError(f"Unsupported color mode: {color_mode}")

    return ImageOps.pad(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
        method=Image.Resampling.BICUBIC,
        color=(PAD_VALUE,) * 3,
    )

# Normalize using the pretrained checkpoint's RGB statistics
def build_transform(mean: tuple, std: tuple):
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; check your PyTorch build or use --device cpu")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable; use --device cpu")
    return torch.device(name)

# Reusable inference-only encoder for both dataset and application crops
class CornerFeatureExtractor:
    def __init__(self, *, device: str = "auto", color_mode: str = "grayscale"):
        import timm
        from timm.data import resolve_model_data_config

        if color_mode not in {"grayscale", "rgb"}:
            raise ValueError(f"Unsupported color mode: {color_mode}")
        self.device = resolve_device(device)
        self.color_mode = color_mode
        self.model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0)
        self.model.requires_grad_(False)
        self.model.eval().to(self.device)
        if self.model.num_features != FEATURE_DIM:
            raise RuntimeError("Unexpected feature dimension")
        config = resolve_model_data_config(self.model)
        if tuple(config["input_size"]) != (3, IMAGE_SIZE, IMAGE_SIZE):
            raise RuntimeError("Unexpected checkpoint input size")
        self.mean = tuple(config["mean"])
        self.std = tuple(config["std"])
        self.transform = build_transform(self.mean, self.std)

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        return self.transform(prepare_corner(image, color_mode=self.color_mode))

    @torch.inference_mode()
    def encode(self, batch: torch.Tensor) -> torch.Tensor:
        if batch.ndim != 4 or tuple(batch.shape[1:]) != (3, IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError("Expected a batch shaped (N, 3, 224, 224)")
        features = self.model(batch.to(self.device))
        if tuple(features.shape) != (len(batch), FEATURE_DIM):
            raise RuntimeError(f"Unexpected feature shape: {tuple(features.shape)}")
        if not torch.isfinite(features).all():
            raise RuntimeError("Non-finite features returned by encoder")
        return features.cpu().float()
