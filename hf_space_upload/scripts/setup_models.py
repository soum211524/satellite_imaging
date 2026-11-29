"""Download the pretrained models into ./models so the app works offline afterwards.

  * CompVis/ldm-super-resolution-4x-openimages  (latent diffusion 4x SR, ~650 MB)
  * nvidia/segformer-b0-finetuned-ade-512-512   (SegFormer-B0, ~15 MB) - starting point for LoveDA fine-tuning
  * facebook/sam2.1-hiera-tiny                  (SAM 2.1 tiny, ~160 MB)
"""
from common import ROOT, log  # noqa: E402

from huggingface_hub import snapshot_download

MODELS = [
    "CompVis/ldm-super-resolution-4x-openimages",
    "nvidia/segformer-b0-finetuned-ade-512-512",
    "facebook/sam2.1-hiera-tiny",
]


def main():
    for mid in MODELS:
        dest = ROOT / "models" / mid.replace("/", "__")
        present = dest.exists() and (any(dest.rglob("*.safetensors")) or any(dest.rglob("*.bin")))
        if present:
            log(f"model already present: {mid}")
            continue
        log(f"downloading {mid} ...")
        snapshot_download(mid, local_dir=str(dest), allow_patterns=["*.json", "*.safetensors", "*.txt", "*.bin"])
        log(f"  -> {dest}")


if __name__ == "__main__":
    main()
