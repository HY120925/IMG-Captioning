# Image Captioning with BLIP

Generate one-line descriptions of images using the BLIP model (Salesforce, via Hugging Face).

## Setup

```bash
pip install -r requirements.txt
```

First run downloads the model (~1 GB). It is cached after that.

## Scripts

**1. Web app** — upload an image, get a caption:

```bash
python app.py
```

Then open the local URL printed in the terminal (usually http://127.0.0.1:7860).

**2. Batch captioning** — caption every image in a folder, save to `captions.txt`:

```bash
python batch_caption.py path/to/your/images
```

**3. Web page captioning** — scrape images from a page and caption them, save to `web_captions.txt`:

```bash
python wiki_caption.py
python wiki_caption.py https://en.wikipedia.org/wiki/Taj_Mahal
```

## Notes

- Runs on CPU by default; uses GPU automatically if available.
- Each caption takes roughly 5–20 seconds on CPU.