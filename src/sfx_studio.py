"""AI SFX studio: text-to-SFX, video-to-SFX, and music generation.

Examples:
  python src/sfx_studio.py text --prompt "thunderstorm with distant siren" --out thunder.wav
  python src/sfx_studio.py video --video demo.mp4 --out demo_sfx.wav
  python src/sfx_studio.py music --prompt "cinematic hybrid trailer" --out trailer.wav
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import soundfile as sf
import torch


@dataclass
class DeviceConfig:
    device: str
    dtype: torch.dtype


def pick_device() -> DeviceConfig:
    if torch.cuda.is_available():
        return DeviceConfig(device="cuda", dtype=torch.float16)
    return DeviceConfig(device="cpu", dtype=torch.float32)


class TextToSFX:
    def __init__(self, model_id: str = "cvssp/audioldm2", num_steps: int = 100):
        from diffusers import AudioLDM2Pipeline

        cfg = pick_device()
        self.pipe = AudioLDM2Pipeline.from_pretrained(model_id, torch_dtype=cfg.dtype)
        self.pipe = self.pipe.to(cfg.device)
        self.num_steps = num_steps

    def generate(self, prompt: str, seconds: float = 6.0, guidance_scale: float = 3.5) -> np.ndarray:
        audio = self.pipe(
            prompt,
            num_inference_steps=self.num_steps,
            audio_length_in_s=seconds,
            guidance_scale=guidance_scale,
        ).audios[0]
        return np.asarray(audio, dtype=np.float32)


class VideoToSFX:
    def __init__(self, text_to_sfx: TextToSFX, frame_step: int = 24):
        self.text_to_sfx = text_to_sfx
        self.frame_step = frame_step

        from transformers import BlipForConditionalGeneration, BlipProcessor

        model_id = "Salesforce/blip-image-captioning-base"
        self.caption_processor = BlipProcessor.from_pretrained(model_id)
        self.caption_model = BlipForConditionalGeneration.from_pretrained(model_id)

    def _sample_frames(self, video_path: str) -> List[np.ndarray]:
        import cv2

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        frames: List[np.ndarray] = []
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % self.frame_step == 0:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
            i += 1

        cap.release()
        if not frames:
            raise ValueError("No frames sampled from video.")
        return frames

    def _caption(self, frame: np.ndarray) -> str:
        from PIL import Image

        image = Image.fromarray(frame)
        inputs = self.caption_processor(images=image, return_tensors="pt")
        out = self.caption_model.generate(**inputs, max_new_tokens=25)
        return self.caption_processor.decode(out[0], skip_special_tokens=True)

    def video_prompt(self, video_path: str) -> str:
        frames = self._sample_frames(video_path)
        captions = [self._caption(f) for f in frames[:8]]
        joined = ", ".join(dict.fromkeys(captions))
        return (
            "Create realistic environmental SFX only (no speech, no melody). "
            f"Scene summary: {joined}."
        )

    def generate(self, video_path: str, seconds: float = 8.0) -> np.ndarray:
        prompt = self.video_prompt(video_path)
        print(f"[video->sfx prompt] {prompt}")
        return self.text_to_sfx.generate(prompt=prompt, seconds=seconds)


class TextToMusic:
    def __init__(self, model_id: str = "facebook/musicgen-medium"):
        from audiocraft.models import MusicGen

        cfg = pick_device()
        self.model = MusicGen.get_pretrained(model_id, device=cfg.device)

    def generate(self, prompt: str, seconds: int = 10) -> np.ndarray:
        self.model.set_generation_params(duration=seconds)
        wav = self.model.generate([prompt])
        tensor = wav[0].detach().cpu().float().numpy()
        if tensor.ndim > 1:
            tensor = np.mean(tensor, axis=0)
        return np.asarray(tensor, dtype=np.float32)


def save_wav(path: str, audio: np.ndarray, sample_rate: int = 16000) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, sample_rate)
    print(f"Saved: {path} ({len(audio) / sample_rate:.2f}s)")


def build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AI SFX studio")
    sub = p.add_subparsers(dest="mode", required=True)

    t = sub.add_parser("text", help="text to sound effect")
    t.add_argument("--prompt", required=True)
    t.add_argument("--seconds", type=float, default=6.0)
    t.add_argument("--out", required=True)

    v = sub.add_parser("video", help="video to sound effect")
    v.add_argument("--video", required=True)
    v.add_argument("--seconds", type=float, default=8.0)
    v.add_argument("--out", required=True)

    m = sub.add_parser("music", help="text to music")
    m.add_argument("--prompt", required=True)
    m.add_argument("--seconds", type=int, default=10)
    m.add_argument("--out", required=True)

    return p


def main() -> None:
    args = build_cli().parse_args()

    if args.mode == "text":
        t2sfx = TextToSFX()
        audio = t2sfx.generate(prompt=args.prompt, seconds=args.seconds)
        save_wav(args.out, audio, sample_rate=16000)

    elif args.mode == "video":
        t2sfx = TextToSFX()
        v2sfx = VideoToSFX(t2sfx)
        audio = v2sfx.generate(video_path=args.video, seconds=args.seconds)
        save_wav(args.out, audio, sample_rate=16000)

    elif args.mode == "music":
        t2music = TextToMusic()
        audio = t2music.generate(prompt=args.prompt, seconds=args.seconds)
        save_wav(args.out, audio, sample_rate=32000)


if __name__ == "__main__":
    main()
