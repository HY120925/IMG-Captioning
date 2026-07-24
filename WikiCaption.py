# wiki_caption.py — scrape images from a web page and caption them (stable version of N_img_Cap.py)
# Run with:  python wiki_caption.py
#            python wiki_caption.py https://en.wikipedia.org/wiki/Taj_Mahal   (any page you like)
# Output:    web_captions.txt
#
# Fixes vs the original:
# - Removed the broken Gradio block at the bottom (it passed a closed file, not a function — instant crash)
# - Added request timeouts and a User-Agent header (Wikipedia rejects requests without one)
# - One bad image no longer stops the run

import sys

import requests
import torch
from bs4 import BeautifulSoup
from io import BytesIO
from PIL import Image
from transformers import AutoProcessor, BlipForConditionalGeneration

MODEL_NAME = "Salesforce/blip-image-captioning-base"
DEFAULT_URL = "https://en.wikipedia.org/wiki/IBM"
HEADERS = {"User-Agent": "Mozilla/5.0 (image-captioning student project)"}
MIN_PIXELS = 400  # skip tiny icons


def main() -> None:
    url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_URL

    # --- 1. Download and parse the page ---
    print(f"Fetching page: {url}")
    try:
        response = requests.get(url, headers=HEADERS, timeout=15)
        response.raise_for_status()
    except requests.RequestException as e:
        print(f"Could not fetch the page: {e}")
        sys.exit(1)

    soup = BeautifulSoup(response.text, "html.parser")
    img_elements = soup.find_all("img")
    print(f"Found {len(img_elements)} <img> tags. Filtering and captioning...")

    # --- 2. Load the model once ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model on {device} (first run downloads ~1 GB)...")
    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    model = BlipForConditionalGeneration.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    # --- 3. Caption each usable image ---
    ok = 0
    with open("web_captions.txt", "w", encoding="utf-8") as caption_file:
        for img_element in img_elements:
            img_url = img_element.get("src")
            if not img_url:
                continue

            # Skip vector icons and tracking pixels
            if "svg" in img_url or "1x1" in img_url:
                continue

            # Fix protocol-relative URLs like //upload.wikimedia.org/...
            if img_url.startswith("//"):
                img_url = "https:" + img_url
            elif not img_url.startswith(("http://", "https://")):
                continue

            try:
                img_response = requests.get(img_url, headers=HEADERS, timeout=15)
                img_response.raise_for_status()

                raw_image = Image.open(BytesIO(img_response.content))
                if raw_image.size[0] * raw_image.size[1] < MIN_PIXELS:
                    continue  # too small, probably an icon

                raw_image = raw_image.convert("RGB")
                inputs = processor(raw_image, return_tensors="pt").to(device)
                with torch.no_grad():
                    out = model.generate(**inputs, max_new_tokens=50)
                caption = processor.decode(out[0], skip_special_tokens=True)

                caption_file.write(f"{img_url}: {caption}\n")
                print(f"OK  {caption}")
                ok += 1
            except Exception as e:
                print(f"SKIPPED {img_url} ({e})")
                continue

    print(f"\nDone. {ok} images captioned. Saved to web_captions.txt")


if __name__ == "__main__":
    main()