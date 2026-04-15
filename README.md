# Goldman-ai-Audio

Python toolkit for AI audio generation:
- **Text → SFX** (sound effects)
- **Video → SFX** (automatic scene captioning + SFX generation)
- **Text → Music**

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### 1) Text to SFX

```bash
python src/sfx_studio.py text \
  --prompt "heavy rain, thunder cracks, and city traffic in the distance" \
  --seconds 7 \
  --out outputs/rain_city.wav
```

### 2) Video to SFX

```bash
python src/sfx_studio.py video \
  --video assets/sample.mp4 \
  --seconds 8 \
  --out outputs/sample_sfx.wav
```

How video mode works:
1. Samples frames from the video.
2. Captions key frames using BLIP.
3. Combines captions into a scene prompt.
4. Generates realistic scene SFX with AudioLDM2.

### 3) Text to Music

```bash
python src/sfx_studio.py music \
  --prompt "dark cinematic hybrid with deep drums" \
  --seconds 12 \
  --out outputs/cinematic.wav
```

## Notes

- First run downloads model weights (can be multiple GB).
- GPU is strongly recommended; CPU works but is slower.
- This starter is designed to be hackable so you can swap models/prompts.
