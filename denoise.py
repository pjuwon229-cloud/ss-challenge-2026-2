import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from tqdm import tqdm
import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CV_PKG_PARENT = ROOT / "data" / "ext" / "ClearerVoice-Studio" / "clearvoice"
if str(CV_PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(CV_PKG_PARENT))

MPSENET_DIR = ROOT / "data" / "ext" / "MP-SENet"
if str(MPSENET_DIR) not in sys.path:
    sys.path.insert(0, str(MPSENET_DIR))

TFLOCO_DIR = ROOT / "data" / "ext" / "tf-locoformer"
if str(TFLOCO_DIR) not in sys.path:
    sys.path.insert(0, str(TFLOCO_DIR))

from clearvoice.models.mossformer_gan_se.generator import MossFormerGAN_SE_16K
from clearvoice.utils.decode import power_compress, stft, istft
from dataset import mag_pha_stft, mag_pha_istft
from env import AttrDict
from models.model import MPNet
from standalone.tflocoformer_separator import TFLocoformerSeparator

TARGET_SR = 16000
TFLOCO_N_FFT = 256
TFLOCO_HOP = 128
TFLOCO_NORM_VAR = True


def safe_torch_load(path: Path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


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
    cfg_path = (
        CV_PKG_PARENT
        / "clearvoice"
        / "config"
        / "inference"
        / "MossFormerGAN_SE_16K.yaml"
    )
    with open(cfg_path, encoding="utf-8") as f:
        cfg_dict = yaml.safe_load(f)
    cfg_dict["use_cuda"] = 1 if device == "cuda" else 0
    stft_args = SimpleNamespace(**cfg_dict)

    model = MossFormerGAN_SE_16K(stft_args).model
    state = safe_torch_load(moss_ckpt, map_location=device)
    sd = state["model"] if isinstance(state, dict) and "model" in state else state
    model.load_state_dict(sd, strict=False)
    model.to(device).eval()

    win_inc = int(stft_args.win_inc)
    outs = []
    with torch.no_grad():
        for w in tqdm(wavs_16k, desc="[1/3] MossFormerGAN"):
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

    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return outs


def run_mpsenet_batch(wavs_16k: list, mp_ckpt: Path, mp_cfg: Path, device: str) -> list:
    with open(mp_cfg, encoding="utf-8") as f:
        h = AttrDict(json.load(f))

    model = MPNet(h).to(device)
    ckpt = safe_torch_load(mp_ckpt, map_location=device)
    sd = ckpt["generator"] if isinstance(ckpt, dict) and "generator" in ckpt else ckpt
    model.load_state_dict(sd, strict=False)
    model.eval()

    outs = []
    with torch.no_grad():
        for w in tqdm(wavs_16k, desc="[2/3] MP-SENet"):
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


def run_tflocoformer_batch(wavs_16k: list, tf_ckpt: Path, device: str) -> list:
    model = TFLocoformerSeparator(
        num_spk=1,
        n_layers=6,
        emb_dim=128,
        norm_type="rmsgroupnorm",
        num_groups=4,
        tf_order="ft",
        n_heads=4,
        flash_attention=False,
        attention_dim=128,
        pos_enc="rope",
        ffn_type=["swiglu_conv1d", "swiglu_conv1d"],
        ffn_hidden_dim=[384, 384],
        conv1d_kernel=4,
        conv1d_shift=1,
        dropout=0.0,
        eps=1e-5,
    )
    ckpt = safe_torch_load(tf_ckpt, map_location="cpu")
    if any(k.startswith("separator.") for k in ckpt.keys()):
        sd = {k[len("separator."):]: v for k, v in ckpt.items() if k.startswith("separator.")}
    else:
        sd = ckpt
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()

    window = torch.hann_window(TFLOCO_N_FFT, device=device)
    outs = []
    with torch.inference_mode():
        for w in tqdm(wavs_16k, desc="[3/3] TF-Locoformer"):
            orig_len = len(w)
            x = torch.from_numpy(w).float().unsqueeze(0).to(device)
            scale = None
            if TFLOCO_NORM_VAR:
                scale = x.std(dim=-1, keepdim=True).clamp(min=1e-8)
                x = x / scale

            spec = torch.stft(
                x,
                n_fft=TFLOCO_N_FFT,
                hop_length=TFLOCO_HOP,
                win_length=TFLOCO_N_FFT,
                window=window,
                center=True,
                return_complex=True,
            )
            out_spec = model(spec.transpose(1, 2))[:, 0].transpose(1, 2)
            y = torch.istft(
                out_spec,
                n_fft=TFLOCO_N_FFT,
                hop_length=TFLOCO_HOP,
                win_length=TFLOCO_N_FFT,
                window=window,
                center=True,
                length=orig_len,
            )
            if scale is not None:
                y = y * scale

            y_np = np.clip(y.squeeze(0).cpu().numpy().astype(np.float32), -1.0, 1.0)
            outs.append(fit_exact_length(y_np, orig_len))

    del model, window
    if device == "cuda":
        torch.cuda.empty_cache()
    return outs


def resolve_dir(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (ROOT / p)


def main():
    ap = argparse.ArgumentParser(description="3-Model Speech Enhancement Ensemble Inference")
    ap.add_argument("--input", default="input", help="Input directory containing noisy .wav files")
    ap.add_argument("--output", default="output", help="Output directory for enhanced .wav files")
    ap.add_argument("--moss-ckpt", default="weights/mossformer_vrn1.pt")
    ap.add_argument("--mp-ckpt", default="weights/mpsenet_g_best_dns")
    ap.add_argument("--mp-cfg", default="weights/mpsenet_config.json")
    ap.add_argument("--tf-ckpt", default="weights/tflocoformer_dns.pth")
    ap.add_argument("--w-moss", type=float, default=0.175)
    ap.add_argument("--w-mp", type=float, default=0.325)
    ap.add_argument("--w-tf", type=float, default=0.500)
    args = ap.parse_args()

    in_dir = resolve_dir(args.input)
    out_dir = resolve_dir(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    wav_files = sorted(in_dir.glob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"No .wav files found in {in_dir}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"[Info] device={device} | files={len(wav_files)} | "
        f"weights=(moss={args.w_moss:.3f}, mp={args.w_mp:.3f}, tf={args.w_tf:.3f})"
    )

    wavs_16k = []
    meta = []
    for p in wav_files:
        wav, sr = sf.read(p, dtype="float32")
        orig_len = wav.shape[0]
        w16 = to_mono_16k(wav, sr)
        wavs_16k.append(w16)
        meta.append((p.name, sr, orig_len))

    moss_outs = run_mossformer_batch(wavs_16k, resolve_dir(args.moss_ckpt), device)
    mp_outs = run_mpsenet_batch(wavs_16k, resolve_dir(args.mp_ckpt), resolve_dir(args.mp_cfg), device)
    tf_outs = run_tflocoformer_batch(wavs_16k, resolve_dir(args.tf_ckpt), device)

    for (fname, orig_sr, orig_len), m_wav, p_wav, t_wav in zip(meta, moss_outs, mp_outs, tf_outs):
        L = min(len(m_wav), len(p_wav), len(t_wav))
        m_seg, p_seg, t_seg = m_wav[:L], p_wav[:L], t_wav[:L]

        ref = (0.35 * m_seg + 0.65 * p_seg).astype(np.float64)
        t64 = t_seg.astype(np.float64)
        beta = float(np.dot(ref, t64) / (np.dot(t64, t64) + 1e-12))
        beta = float(np.clip(beta, 0.5, 2.5))
        t_cal = (t_seg * beta).astype(np.float32)

        ens = args.w_moss * m_seg + args.w_mp * p_seg + args.w_tf * t_cal

        if orig_sr != TARGET_SR:
            g = math.gcd(TARGET_SR, orig_sr)
            ens = resample_poly(ens, orig_sr // g, TARGET_SR // g).astype(np.float32)

        ens = fit_exact_length(ens, orig_len)
        ens = np.clip(ens, -1.0, 1.0).astype(np.float32)
        sf.write(out_dir / fname, ens, orig_sr, subtype="PCM_16")

    print(f"[Done] Saved {len(wav_files)} enhanced files to {out_dir}")


if __name__ == "__main__":
    main()
