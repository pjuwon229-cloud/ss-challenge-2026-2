import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CV_PKG_PARENT = ROOT / "data" / "ext" / "ClearerVoice-Studio" / "clearvoice"
if str(CV_PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(CV_PKG_PARENT))

MPSENET_DIR = ROOT / "data" / "ext" / "MP-SENet"
if str(MPSENET_DIR) not in sys.path:
    sys.path.insert(0, str(MPSENET_DIR))

from clearvoice.utils.decode import power_compress, stft, istft
from src.enhance import load_model as load_moss_model
from dataset import mag_pha_stft, mag_pha_istft
from env import AttrDict
from models.model import MPNet


TARGET_SR = 16000


def to_mono_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    wav = wav.astype(np.float32, copy=False)
    if sr != TARGET_SR:
        g = math.gcd(sr, TARGET_SR)
        wav = resample_poly(wav, TARGET_SR // g, sr // g).astype(np.float32)
    return wav


def fit_exact_length(wav: np.ndarray, target_len: int) -> np.ndarray:
    if len(wav) == target_len:
        return wav
    if len(wav) > target_len:
        return wav[:target_len]
    return np.pad(wav, (0, target_len - len(wav)), mode="constant")


def run_mossformer_batch(wavs_16k: list, moss_ckpt: Path, device: str) -> list:
    cv, _ = load_moss_model()
    wrapper = cv.models[0]
    model = wrapper.model
    stft_args = wrapper.args

    state = torch.load(moss_ckpt, map_location=device)
    sd = state["model"] if isinstance(state, dict) and "model" in state else state
    model.load_state_dict(sd, strict=False)
    model.to(device).eval()

    win_inc = int(stft_args.win_inc)
    outs = []
    with torch.no_grad():
        for w in tqdm(wavs_16k, desc="[1/2] MossFormerGAN"):
            x = torch.from_numpy(w).float().unsqueeze(0).to(device)
            input_len = x.size(-1)
            nframe = int(np.ceil(input_len / win_inc))
            padded_len = nframe * win_inc
            if padded_len - input_len > 0:
                x = torch.cat([x, x[:, : padded_len - input_len]], dim=-1)

            norm_factor = torch.sqrt(
                x.size(-1) / torch.sum(x ** 2.0, dim=-1, keepdim=True).clamp_min(1e-12)
            )
            x_norm = x * norm_factor

            spec = stft(x_norm, stft_args, center=True, periodic=True, onesided=True).to(torch.float32)
            comp = power_compress(spec).permute(0, 1, 3, 2)
            out = model(comp)
            pred_real = out[0].float().permute(0, 1, 3, 2)
            pred_imag = out[1].float().permute(0, 1, 3, 2)
            mag = torch.sqrt(pred_real.pow(2) + pred_imag.pow(2) + 1e-12)
            scale = mag.pow(1.0 / 0.3 - 1.0)
            uncomp = torch.stack([pred_real * scale, pred_imag * scale], dim=-1).squeeze(1)
            est = istft(uncomp, stft_args, center=True, periodic=True, onesided=True)
            if est.ndim == 1:
                est = est.unsqueeze(0)
            est = (est / norm_factor)[:, :input_len].squeeze(0).cpu().numpy()
            outs.append(fit_exact_length(est.astype(np.float32), input_len))

    del model, cv
    if device == "cuda":
        torch.cuda.empty_cache()
    return outs


def run_mpsenet_batch(wavs_16k: list, mp_ckpt: Path, mp_cfg: Path, device: str) -> list:
    with open(mp_cfg, encoding="utf-8") as f:
        h = AttrDict(json.load(f))

    model = MPNet(h).to(device)
    ckpt = torch.load(mp_ckpt, map_location=device)
    sd = ckpt["generator"] if isinstance(ckpt, dict) and "generator" in ckpt else ckpt
    model.load_state_dict(sd, strict=False)
    model.eval()

    outs = []
    with torch.no_grad():
        for w in tqdm(wavs_16k, desc="[2/2] MP-SENet"):
            orig_len = len(w)
            x = torch.FloatTensor(w).to(device)
            norm_factor = torch.sqrt(
                torch.tensor(len(x), device=device, dtype=torch.float32)
                / torch.sum(x ** 2.0).clamp_min(1e-12)
            )
            x_norm = (x * norm_factor).unsqueeze(0)
            noisy_amp, noisy_pha, _ = mag_pha_stft(
                x_norm, h.n_fft, h.hop_size, h.win_size, h.compress_factor
            )
            amp_g, pha_g, _ = model(noisy_amp, noisy_pha)
            est = mag_pha_istft(
                amp_g, pha_g, h.n_fft, h.hop_size, h.win_size, h.compress_factor
            )
            est = (est.squeeze(0) / norm_factor).cpu().numpy().astype(np.float32)
            outs.append(fit_exact_length(est, orig_len))

    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return outs


def main():
    ap = argparse.ArgumentParser(description="Speech Enhancement Ensemble Inference")
    ap.add_argument("--input", default="input", help="Input directory containing noisy .wav files")
    ap.add_argument("--output", default="output", help="Output directory for enhanced .wav files")
    ap.add_argument("--moss-ckpt", default="weights/mossformer_vrn1.pt")
    ap.add_argument("--mp-ckpt", default="weights/mpsenet_g_best_dns")
    ap.add_argument("--mp-cfg", default="weights/mpsenet_config.json")
    ap.add_argument("--alpha", type=float, default=0.35, help="Weight for MossFormerGAN (1-alpha for MP-SENet)")
    args = ap.parse_args()

    in_dir = ROOT / args.input
    out_dir = ROOT / args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    wav_files = sorted(in_dir.glob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"No .wav files found in {in_dir}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Info] device={device} | files={len(wav_files)} | alpha={args.alpha:.2f}")

    wavs_16k = []
    meta = []
    for p in wav_files:
        wav, sr = sf.read(p, dtype="float32")
        orig_len = wav.shape[0]
        w16 = to_mono_16k(wav, sr)
        wavs_16k.append(w16)
        meta.append((p.name, sr, orig_len))

    moss_outs = run_mossformer_batch(wavs_16k, ROOT / args.moss_ckpt, device)
    mp_outs = run_mpsenet_batch(wavs_16k, ROOT / args.mp_ckpt, ROOT / args.mp_cfg, device)

    for (fname, orig_sr, orig_len), m_wav, p_wav in zip(meta, moss_outs, mp_outs):
        L = min(len(m_wav), len(p_wav))
        ens = args.alpha * m_wav[:L] + (1.0 - args.alpha) * p_wav[:L]

        if orig_sr != TARGET_SR:
            g = math.gcd(TARGET_SR, orig_sr)
            ens = resample_poly(ens, orig_sr // g, TARGET_SR // g).astype(np.float32)

        ens = fit_exact_length(ens, orig_len)
        ens = np.clip(ens, -1.0, 1.0).astype(np.float32)
        sf.write(out_dir / fname, ens, orig_sr, subtype="PCM_16")

    print(f"[Done] Saved {len(wav_files)} enhanced files to {out_dir}")


if __name__ == "__main__":
    main()