# app.py — Image Captioning web app (stable version of Project1.py)
# Run with:  python app.py
# Then open the local URL printed in the terminal (usually http://127.0.0.1:7860)

import gradio as gr
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, BlipForConditionalGeneration

MODEL_NAME = "Salesforce/blip-image-captioning-base"

# Use GPU if available, otherwise CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading model on {device} (first run downloads ~1 GB, please wait)...")

processor = AutoProcessor.from_pretrained(MODEL_NAME)
model = BlipForConditionalGeneration.from_pretrained(MODEL_NAME).to(device)
model.eval()  # inference mode

print("Model loaded. Starting app...")


def caption_image(input_image: np.ndarray) -> str:
    """Take an uploaded image and return a generated caption."""
    if input_image is None:
        return "Please upload an image first."

    try:
        raw_image = Image.fromarray(input_image).convert("RGB")
        inputs = processor(raw_image, return_tensors="pt").to(device)

        with torch.no_grad():  # no gradients needed for inference — faster, less memory
            out = model.generate(**inputs, max_new_tokens=50)

        caption = processor.decode(out[0], skip_special_tokens=True)
        return caption

    except Exception as e:
        return f"Sorry, could not caption this image. ({e})"


iface = gr.Interface(
    fn=caption_image,
    inputs=gr.Image(label="Upload an image"),
    outputs=gr.Textbox(label="Generated caption"),
    title="Image Captioning with BLIP",
    description="Upload an image and the BLIP model will describe it in one sentence.",
    flagging_mode="never",  # disables the .gradio/flagged folder clutter
)

if __name__ == "__main__":
    iface.launch()