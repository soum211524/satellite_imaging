"""Download the data used in the report.

1. LoveDA (Wang et al., 2021), validation split, from Zenodo record 5706578.
   Only a fixed random subset is extracted, directly from the remote zip with HTTP range
   requests (no need to download the full archive):
     train: 300 images (150 urban + 150 rural) for SegFormer fine-tuning
     test :  40 images ( 20 urban +  20 rural) for the restoration experiment
   Images are resized 1024 -> 512 px (0.3 m -> 0.6 m GSD).
2. Two Sentinel-2 L2A scenes of the same area (default: south-west Jaipur periphery),
   dry season 2019 and 2025, from Microsoft Planetary Computer, bands B02,B03,B04,B08,B11.
   Used for the change-detection demo and as real GeoTIFF inputs for the dashboard.
"""
import argparse
import io
import json
import random

import numpy as np
from PIL import Image

from common import LOVEDA_DIR, SENTINEL_DIR, log

LOVEDA_URL = "https://zenodo.org/records/5706578/files/Val.zip?download=1"


def _open_loveda_zip(force_full=False):
    """Range-request the remote zip; if the server refuses, download it fully (resumable)."""
    local = LOVEDA_DIR / "Val.zip"
    if not local.exists() and not force_full:
        try:
            from remotezip import RemoteZip
            log("opening LoveDA Val.zip on Zenodo (range requests)...")
            return RemoteZip(LOVEDA_URL, timeout=120)
        except Exception as e:
            log(f"range requests not available ({e}); downloading the full Val.zip instead")
    import zipfile
    import requests
    part = LOVEDA_DIR / "Val.zip.part"
    while not local.exists():
        have = part.stat().st_size if part.exists() else 0
        with requests.get(LOVEDA_URL, stream=True, timeout=120, headers={"Range": f"bytes={have}-"} if have else {}) as r:
            r.raise_for_status()
            total = have + int(r.headers.get("Content-Length", 0))
            with open(part, "ab" if have and r.status_code == 206 else "wb") as f:
                done = have if r.status_code == 206 else 0
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if done % (100 << 20) < (1 << 20):
                        log(f"  {done / 1e9:.2f} / {total / 1e9:.2f} GB")
        part.rename(local)
    return zipfile.ZipFile(local)


def _extract(z, split):
    for part, lst in split.items():
        (LOVEDA_DIR / part / "images").mkdir(parents=True, exist_ok=True)
        (LOVEDA_DIR / part / "masks").mkdir(parents=True, exist_ok=True)
        for i, name in enumerate(lst):
            stem = ("U" if "/Urban/" in name else "R") + "_" + name.rsplit("/", 1)[-1][:-4]
            out_img = LOVEDA_DIR / part / "images" / f"{stem}.png"
            if out_img.exists():
                continue
            img_b = z.read(name)
            mask_b = z.read(name.replace("images_png", "masks_png"))
            img = Image.open(io.BytesIO(img_b)).convert("RGB").resize((512, 512), Image.BILINEAR)
            mask = Image.open(io.BytesIO(mask_b)).resize((512, 512), Image.NEAREST)
            mask.save(LOVEDA_DIR / part / "masks" / f"{stem}.png")
            img.save(out_img)
            if i % 25 == 0:
                log(f"  {part}: {i + 1}/{len(lst)}")


HF_REPO = "datasets/chloechia/loveda"   # mirror of the LoveDA files (same ids and labels)


class _HFZip:
    """Minimal zip-like reader over the Hugging Face mirror (streams files into memory,
    so folder names containing ':' never touch the Windows file system)."""
    def __init__(self):
        from huggingface_hub import HfFileSystem
        self.fs = HfFileSystem()
        self.img_dir = f"{HF_REPO}/urban:rural val images"
        self.mask_dir = f"{HF_REPO}/urban:rural val masks"

    def namelist(self):
        out = []
        for p in self.fs.ls(self.img_dir, detail=False):
            n = p.rsplit("/", 1)[-1]
            if n.endswith(".png"):
                dom = "Rural" if int(n[:-4]) < 3514 else "Urban"   # LoveDA val ids: rural 2522-3513, urban 3514-4190
                out.append(f"Val/{dom}/images_png/{n}")
        return out

    def read(self, name):
        n = name.rsplit("/", 1)[-1]
        d = self.mask_dir if "masks_png" in name else self.img_dir
        return self.fs.cat_file(f"{d}/{n}")

    def close(self):
        pass


def loveda(n_train=120, n_test=12, seed=2026):
    done = LOVEDA_DIR / "split.json"
    if done.exists():
        log("LoveDA subset already prepared")
        return
    try:
        z = _HFZip()
        names = z.namelist()
        log(f"using Hugging Face mirror of LoveDA ({len(names)} validation images)")
        _loveda_from(z, names, n_train, n_test, seed, done, source="hf://" + HF_REPO)
        return
    except Exception as e:
        log(f"Hugging Face mirror failed ({type(e).__name__}: {e}); trying Zenodo")
    z = _open_loveda_zip()
    _loveda_from(z, z.namelist(), n_train, n_test, seed, done, source=LOVEDA_URL)


def _loveda_from(z, names, n_train, n_test, seed, done, source):
    imgs = sorted(n for n in names if "/images_png/" in n and n.endswith(".png"))
    by_domain = {d: [n for n in imgs if f"/{d}/" in n] for d in ("Urban", "Rural")}
    log(f"  archive lists {len(imgs)} images ({ {k: len(v) for k, v in by_domain.items()} })")
    rng = random.Random(seed)
    split = {"test": [], "train": []}
    for d, lst in by_domain.items():
        lst = lst[:]
        rng.shuffle(lst)
        split["test"] += lst[: n_test // 2]
        split["train"] += lst[n_test // 2: n_test // 2 + n_train // 2]
    for attempt in range(3):
        try:
            _extract(z, split)
            break
        except Exception as e:
            import traceback
            log(f"  extraction error: {type(e).__name__}: {e}")
            log(traceback.format_exc()[-1500:])
            try:
                z.close()
            except Exception:
                pass
            if source != LOVEDA_URL:
                raise
            z = _open_loveda_zip(force_full=True)
    else:
        raise RuntimeError("LoveDA extraction failed 3 times")
    z.close()
    done.write_text(json.dumps({"source": source, "seed": seed, "n_train": n_train, "n_test": n_test,
                                "resize": "1024->512", **split}, indent=1))
    log("LoveDA subset ready")


def sentinel(bbox=(75.62, 26.80, 75.70, 26.87), periods=("2019-01-15/2019-04-15", "2025-01-15/2025-04-15")):
    import planetary_computer
    import pystac_client
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds

    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1",
                                    modifier=planetary_computer.sign_inplace)
    bands = ["B02", "B03", "B04", "B08", "B11"]
    tile = None
    for k, period in enumerate(periods):
        out = SENTINEL_DIR / f"jaipur_{period[:4]}.tif"
        if out.exists():
            log(f"Sentinel-2 {period[:4]} already downloaded")
            continue
        items = list(cat.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=period,
                                query={"eo:cloud_cover": {"lt": 5}}).items())
        if tile:
            items = [i for i in items if i.properties.get("s2:mgrs_tile") == tile] or items
        if not items:
            raise RuntimeError(f"no Sentinel-2 scene found for {period}")
        item = min(items, key=lambda i: i.properties["eo:cloud_cover"])
        tile = item.properties.get("s2:mgrs_tile")
        log(f"Sentinel-2 {item.id} cloud={item.properties['eo:cloud_cover']:.2f}%")
        stack, profile = [], None
        for b in bands:
            with rasterio.open(item.assets[b].href) as src:
                wb = transform_bounds("EPSG:4326", src.crs, *bbox)
                if profile is None:
                    win = from_bounds(*wb, transform=src.transform).round_offsets().round_lengths()
                    ref_transform = src.window_transform(win)
                    shape = (int(win.height), int(win.width))
                    profile = {"driver": "GTiff", "height": shape[0], "width": shape[1], "count": len(bands),
                               "dtype": "uint16", "crs": src.crs, "transform": ref_transform, "compress": "deflate"}
                    stack.append(src.read(1, window=win))
                else:
                    w2 = from_bounds(*wb, transform=src.transform)
                    stack.append(src.read(1, window=w2, out_shape=shape, resampling=Resampling.bilinear))
        with rasterio.open(out, "w", **profile) as dst:
            dst.write(np.stack(stack).astype("uint16"))
            dst.descriptions = tuple(bands)
            dst.update_tags(DATE_ACQUIRED=item.properties["datetime"][:10], SOURCE=item.id,
                            band_names=",".join(bands))
        log(f"  -> {out} {profile['width']}x{profile['height']} px")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-sentinel", action="store_true")
    a = ap.parse_args()
    loveda()
    if not a.skip_sentinel:
        try:
            sentinel()
        except Exception as e:
            log(f"Sentinel-2 download failed ({e}); change-detection demo will be skipped")
