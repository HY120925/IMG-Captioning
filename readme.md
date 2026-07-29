# Image Captioning with BLIP

Generate one-line descriptions of images using the BLIP model (Salesforce, via Hugging Face).

## Demo

> Add a screenshot of the web app generating a caption here.

## Features

- **Web app** — upload an image, get an instant caption
- **Batch captioning** — caption every image in a folder at once
- **Web page captioning** — scrape and caption all images from any webpage/URL

## Tech Stack

- **Model:** BLIP (Salesforce), via Hugging Face Transformers
- **Interface:** Gradio (web app)
- **Language:** Python

## Setup

```bash
git clone https://github.com/Yogesh-Vats-11/IMG-Captioning.git
cd IMG-Captioning
pip install -r requirements.txt
```

First run downloads the model (~1 GB). It is cached after that.

## Scripts

**1. Web app** — upload an image, get a caption:

```bash
python app.py
```

Then open the local URL printed in the terminal (usually `http://127.0.0.1:7860`).

**2. Batch captioning** — caption every image in a folder, save to `captions.txt`:

```bash
python BatchCaption.py path/to/your/images
```

**3. Web page captioning** — scrape images from a page and caption them, save to `web_captions.txt`:

```bash
python WikiCaption.py
python WikiCaption.py https://en.wikipedia.org/wiki/Taj_Mahal
```

## Notes

- Runs on CPU by default; uses GPU automatically if available.
- Each caption takes roughly 5–20 seconds on CPU.

## What I'd Improve Next

- Add a live hosted demo (e.g., Hugging Face Spaces)
- Support batch captioning directly from the web UI
- Add caption quality evaluation (BLEU/CIDEr scores) against a labeled test set

## Author

**Yogesh** — B.Tech, AI & Machine Learning, Amity University Gurugram
[GitHub](https://github.com/Yogesh-Vats-11) · [LinkedIn](https://www.linkedin.com/in/yogesh-22a62b27a/)