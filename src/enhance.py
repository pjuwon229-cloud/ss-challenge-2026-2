import shutil
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CV_PKG_PARENT = ROOT / "data" / "ext" / "ClearerVoice-Studio" / "clearvoice"
if str(CV_PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(CV_PKG_PARENT))

try:
    from clearvoice import ClearVoice
except ImportError:
    from clearvoice.clearvoice import ClearVoice


def _sync_pretrained_checkpoint():
    src_dir = ROOT / "data" / "ext" / "pretrained"
    dst_dir = ROOT / "checkpoints" / "MossFormerGAN_SE_16K"
    if src_dir.exists() and not dst_dir.exists():
        dst_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_dir, dst_dir)


def load_model(ckpt_path=None, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    _sync_pretrained_checkpoint()
    cv = ClearVoice(task="speech_enhancement", model_names=["MossFormerGAN_SE_16K"])

    if ckpt_path is not None and Path(ckpt_path).exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        raw_model = cv.models[0].model
        raw_model.load_state_dict(state.get("model", state), strict=False)
        raw_model.to(device).eval()

    return cv, device


@torch.no_grad()
def enhance_waveform(wav: np.ndarray, model, device: str) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32)
    orig_len = len(x)
    inp = x.reshape(1, -1)

    out = model(inp, False)
    if isinstance(out, dict):
        out = next(iter(out.values()))
    if isinstance(out, torch.Tensor):
        out = out.detach().cpu().numpy()
    y = np.asarray(out, dtype=np.float32).reshape(-1)

    if len(y) > orig_len:
        y = y[:orig_len]
    elif len(y) < orig_len:
        y = np.pad(y, (0, orig_len - len(y)))
    return y