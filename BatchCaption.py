# batch_caption.py — caption every image in a folder (stable version of image_cap.py)
# Run with:  python batch_caption.py path/to/your/images
# Output:    captions.txt in the current folder
#
# Note: this uses the small BLIP model (~1 GB), NOT BLIP-2 (~15 GB).
# BLIP-2 will freeze most laptops; the small model gives similar captions for a class project.

import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, BlipForConditionalGeneration

MODEL_NAME = "Salesforce/blip-image-captioning-base"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main() -> None:


    if len(sys.argv) < 2:
        print("Usage: python batch_caption.py path/to/your/images")
        sys.exit(1)

    image_dir = Path(sys.argv[1])
    if not image_dir.is_dir():
        print(f"Error: '{image_dir}' is not a folder.")
        sys.exit(1)

    
    image_paths = sorted(
        p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS
    )
    if not image_paths:
        print(f"No images found in '{image_dir}'. Looking for: {', '.join(sorted(IMAGE_EXTS))}")
        sys.exit(1)

    print(f"Found {len(image_paths)} image(s).")

    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model on {device} (first run downloads ~1 GB)...")
    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    model = BlipForConditionalGeneration.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    
    ok, failed = 0, 0
    with open("captions.txt", "w", encoding="utf-8") as caption_file:
        for i, img_path in enumerate(image_paths, start=1):
            try:
                raw_image = Image.open(img_path).convert("RGB")
                inputs = processor(raw_image, return_tensors="pt").to(device)
                with torch.no_grad():
                    out = model.generate(**inputs, max_new_tokens=50)
                caption = processor.decode(out[0], skip_special_tokens=True)

                caption_file.write(f"{img_path.name}: {caption}\n")
                print(f"[{i}/{len(image_paths)}] {img_path.name}: {caption}")
                ok += 1
            except Exception as e:
                print(f"[{i}/{len(image_paths)}] SKIPPED {img_path.name} ({e})")
                failed += 1

    print(f"\nDone. {ok} captioned, {failed} skipped. Saved to captions.txt")


if __name__ == "__main__":
    main()