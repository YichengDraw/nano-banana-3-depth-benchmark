#!/usr/bin/env python3
"""
Run ALL 5 SOTA Depth models on the 30-frame Real-Sensor-GT Video Benchmark
(dexycb_s03, dexycb_s07, tum_desk — 10 consecutive frames each):
  1. MoGe-2 (single-frame metric 3D)
  2. Apple Depth Pro (single-frame sharp-edge metric)
  3. Depth Anything 3 Mono-Large (single-frame relative)
  4. Depth Anything 3 Large v1.1 — Single-Frame mode
  5. Depth Anything 3 Large v1.1 — 10-Frame Multi-View Joint Video mode!
"""
import os
import sys
import json
import time
import traceback
from pathlib import Path

# Ensure MoGe and Depth-Anything-3 are installed in your Python environment
# (or set PYTHONPATH accordingly).

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(os.environ.get("GT_ROOT", "./data"))
MODELS = Path(os.environ.get("GT_MODELS", str(ROOT / "models")))
OUT = Path(os.environ.get("GT_OUT", str(ROOT / "outputs")))
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEQS = ["dexycb_s03", "dexycb_s07", "tum_desk"]


def get_seq_frames():
    out = {}
    for seq in SEQS:
        paths = sorted((ROOT / "gt_bench" / seq / "rgb").glob("frame_*.jpg"))
        out[seq] = paths
    return out


def run_moge2(seq_map):
    print("\n=== [1/5] MoGe-2 ===", flush=True)
    odir = OUT / "moge2"
    odir.mkdir(parents=True, exist_ok=True)
    from moge.model.v2 import MoGeModel
    model = MoGeModel.from_pretrained(str(MODELS / "moge2" / "model.pt")).to(DEVICE).eval()
    with torch.inference_mode():
        for seq, paths in seq_map.items():
            sdir = odir / seq; sdir.mkdir(exist_ok=True)
            for k, p in enumerate(paths):
                arr = np.array(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
                inp = torch.from_numpy(arr).permute(2, 0, 1).to(DEVICE)
                pred = model.infer(inp)
                np.savez_compressed(
                    sdir / f"frame_{k:02d}.npz",
                    depth=pred["depth"].detach().cpu().numpy().astype(np.float32),
                    mask=pred["mask"].detach().cpu().numpy().astype(bool),
                    intrinsics=pred["intrinsics"].detach().cpu().numpy().astype(np.float32),
                )
            print(f"  MoGe-2 {seq}: {len(paths)} frames done", flush=True)
    del model; torch.cuda.empty_cache()


def run_depthpro(seq_map):
    print("\n=== [2/5] Apple Depth Pro ===", flush=True)
    odir = OUT / "depthpro"
    odir.mkdir(parents=True, exist_ok=True)
    from transformers import AutoImageProcessor, DepthProForDepthEstimation
    ldir = str(MODELS / "depthpro")
    proc = AutoImageProcessor.from_pretrained(ldir, local_files_only=True)
    model = DepthProForDepthEstimation.from_pretrained(ldir, torch_dtype=torch.float16, local_files_only=True).to(DEVICE).eval()
    with torch.inference_mode():
        for seq, paths in seq_map.items():
            sdir = odir / seq; sdir.mkdir(exist_ok=True)
            for k, p in enumerate(paths):
                im = Image.open(p).convert("RGB")
                W, H = im.size
                inp = proc(images=im, return_tensors="pt").to(DEVICE, dtype=torch.float16)
                post = proc.post_process_depth_estimation(model(**inp), target_sizes=[(H, W)])[0]
                np.savez_compressed(
                    sdir / f"frame_{k:02d}.npz",
                    depth=post["predicted_depth"].detach().cpu().numpy().astype(np.float32),
                )
            print(f"  DepthPro {seq}: {len(paths)} frames done", flush=True)
    del model; torch.cuda.empty_cache()


def run_da3_mono(seq_map):
    print("\n=== [3/5] Depth Anything 3 Mono-Large ===", flush=True)
    odir = OUT / "da3_mono"
    odir.mkdir(parents=True, exist_ok=True)
    from depth_anything_3.api import DepthAnything3
    model = DepthAnything3.from_pretrained(str(MODELS / "da3_mono")).to(DEVICE).eval()
    with torch.inference_mode():
        for seq, paths in seq_map.items():
            sdir = odir / seq; sdir.mkdir(exist_ok=True)
            for k, p in enumerate(paths):
                im = Image.open(p).convert("RGB")
                W, H = im.size
                pred = model.inference([im], process_res=max(W, H))
                d = pred.depth[0]
                if torch.is_tensor(d): d = d.detach().cpu().numpy()
                d = d.astype(np.float32)
                if d.shape != (H, W): d = cv2.resize(d, (W, H), interpolation=cv2.INTER_LINEAR)
                np.savez_compressed(sdir / f"frame_{k:02d}.npz", depth=d)
            print(f"  DA3-Mono {seq}: {len(paths)} frames done", flush=True)
    del model; torch.cuda.empty_cache()


def run_da3_large11(seq_map):
    print("\n=== [4 & 5/5] Depth Anything 3 Large v1.1 (Single-Frame AND 10-Frame Joint Multi-View!) ===", flush=True)
    from depth_anything_3.api import DepthAnything3
    model = DepthAnything3.from_pretrained(str(MODELS / "da3_large11")).to(DEVICE).eval()

    # Single-frame mode
    odir_s = OUT / "da3_large11_single"
    odir_s.mkdir(parents=True, exist_ok=True)
    # 10-frame multi-view joint video mode!
    odir_mv = OUT / "da3_large11_multiview10"
    odir_mv.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for seq, paths in seq_map.items():
            ims = [Image.open(p).convert("RGB") for p in paths]
            W, H = ims[0].size

            # (A) Single-frame independently
            sdir = odir_s / seq; sdir.mkdir(exist_ok=True)
            for k, im in enumerate(ims):
                pred = model.inference([im], process_res=max(W, H))
                d = pred.depth[0]
                if torch.is_tensor(d): d = d.detach().cpu().numpy()
                d = d.astype(np.float32)
                if d.shape != (H, W): d = cv2.resize(d, (W, H), interpolation=cv2.INTER_LINEAR)
                np.savez_compressed(sdir / f"frame_{k:02d}.npz", depth=d)
            print(f"  DA3-Large1.1-Single {seq}: {len(ims)} frames done", flush=True)

            # (B) ALL 10 frames jointly in ONE multi-view forward pass!
            mdir = odir_mv / seq; mdir.mkdir(exist_ok=True)
            t0 = time.time()
            pred_mv = model.inference(ims, process_res=max(W, H))
            dt = time.time() - t0
            for k in range(len(ims)):
                d = pred_mv.depth[k]
                if torch.is_tensor(d): d = d.detach().cpu().numpy()
                d = d.astype(np.float32)
                if d.shape != (H, W): d = cv2.resize(d, (W, H), interpolation=cv2.INTER_LINEAR)
                np.savez_compressed(mdir / f"frame_{k:02d}.npz", depth=d)
            print(f"  DA3-Large1.1-MultiView10 {seq}: 10 frames JOINT in {dt:.2f}s", flush=True)

    del model; torch.cuda.empty_cache()


def main():
    seq_map = get_seq_frames()
    print(f"Running GT Benchmark SOTA suite on {torch.cuda.get_device_name(0)}: { {k: len(v) for k, v in seq_map.items()} }", flush=True)
    for fn in [run_moge2, run_depthpro, run_da3_mono, run_da3_large11]:
        try:
            fn(seq_map)
        except Exception as e:
            print(f"ERROR in {fn.__name__}: {e}", flush=True)
            traceback.print_exc()
    print("\nGT BENCHMARK SOTA SUITE COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
