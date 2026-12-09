#!/usr/bin/env python3
"""
True Hardware-Sensor Ground-Truth Video Depth Benchmark Evaluation:
Datasets (30 real RGB-D video frames, 10 consecutive frames each):
  - dexycb_s03: DexYCB Subject 03 (RealSense D415 mm GT + Hand/Object masks)
  - dexycb_s07: DexYCB Subject 07 (RealSense D415 mm GT + Hand/Object masks)
  - tum_desk:   TUM RGB-D freiburg1_desk (Kinect v1 mm GT + handheld moving-camera parallax)

Models evaluated (8 systems):
  Nano Banana 3 (3 prompting arms):
    - nb3_single:     1 frame input [frame_k]
    - nb3_multiref10: 10-frame video sheet context [frame_k, ref_sheet_10frames]
    - nb3_anchored10: 10-frame context + Frame-0 depth anchor (dexycb_s03, tum_desk)
  Professional SOTA Models (5 baselines):
    - moge2:          MoGe-2 ViT-L (single-frame metric)
    - depthpro:       Apple Depth Pro (single-frame sharp-edge metric)
    - da3_mono:       Depth Anything 3 Mono-Large (single-frame relative)
    - da3_l11_single: Depth Anything 3 Large v1.1 (single-frame)
    - da3_l11_mv10:   Depth Anything 3 Large v1.1 (10-frame Multi-View JOINT video!)
"""
import glob
import os
import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import stats as sp_stats
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ = Path(os.environ.get("BENCH_PROJ", Path(__file__).resolve().parent.parent))
BENCH = PROJ / "data" / "gt_bench"
SOTA_DIR = BENCH / "sota_outputs"
NB_DIR = BENCH / "nb3_outputs"
BRAIN_ROOT = Path(os.environ.get("NB3_RAW_DIR", str(PROJ / "data" / "gt_bench" / "nb3_raw")))
ART_FIGS = PROJ / "docs" / "assets" / "charts"
WEB_CHARTS = PROJ / "docs" / "assets" / "charts"
ART_FIGS.mkdir(parents=True, exist_ok=True)
WEB_CHARTS.mkdir(parents=True, exist_ok=True)

SEQS = ["dexycb_s03", "dexycb_s07", "tum_desk"]
ALL_MODELS = [
    "nb3_single",
    "nb3_multiref10",
    "nb3_anchored10",
    "moge2",
    "depthpro",
    "da3_mono",
    "da3_l11_single",
    "da3_l11_mv10",
]
MODEL_DIR_MAP = {
    "da3_l11_single": "da3_large11_single",
    "da3_l11_mv10": "da3_large11_multiview10",
}
MODEL_LABELS = {
    "nb3_single": "NB3 Single (1f)",
    "nb3_multiref10": "NB3 MultiRef (10f)",
    "nb3_anchored10": "NB3 MultiRef+Anchor",
    "moge2": "MoGe-2 (Metric)",
    "depthpro": "Depth Pro (Metric)",
    "da3_mono": "DA3 Mono-L (1f)",
    "da3_l11_single": "DA3-L v1.1 (1f)",
    "da3_l11_mv10": "DA3-L v1.1 (10f MV)",
}


def collect_nb3_outputs():
    """Gather all generated gt_*.jpg files across brain subagent folders into data/gt_bench/nb3_outputs."""
    NB_DIR.mkdir(parents=True, exist_ok=True)
    # Search in current conversation and recent subagent dirs
    found = {}
    for p in sorted(BRAIN_ROOT.glob("*/gt_*.jpg")):
        # filename pattern: gt_<mode>_<seq>_f<kk>_<ts>.jpg
        stem = p.stem
        parts = stem.split("_")
        # e.g. ['gt', 'single', 'dexycb', 's03', 'f00', '17968...'] or ['gt', 'single', 'tum', 'desk', 'f00', '17968...']
        if len(parts) < 6:
            continue
        mode_raw = parts[1]
        seq = f"{parts[2]}_{parts[3]}"
        fstr = parts[4]
        mode_map = {"single": "nb3_single", "multiref10": "nb3_multiref10", "anchored10": "nb3_anchored10"}
        if mode_raw not in mode_map or seq not in SEQS:
            continue
        mode = mode_map[mode_raw]
        key = (mode, seq, fstr)
        # Keep newest timestamp if duplicates
        if key not in found or p.stat().st_mtime > found[key].stat().st_mtime:
            found[key] = p

    # Copy cleanly into NB_DIR/<mode>/<seq>/<fstr>.jpg
    counts = {}
    for (mode, seq, fstr), src in sorted(found.items()):
        dst = NB_DIR / mode / seq / f"frame_{fstr[1:]}.jpg"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        counts[(mode, seq)] = counts.get((mode, seq), 0) + 1

    # For anchored10, Frame 00 IS the anchor (multiref10 f00)
    for seq in SEQS:
        anc0 = NB_DIR / "nb3_multiref10" / seq / "frame_00.jpg"
        dst0 = NB_DIR / "nb3_anchored10" / seq / "frame_00.jpg"
        if anc0.exists():
            dst0.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(anc0, dst0)
            counts[("nb3_anchored10", seq)] = len(list((NB_DIR / "nb3_anchored10" / seq).glob("frame_*.jpg")))

    print("=== Collected NB3 Generated Depth Maps ===")
    for k, v in sorted(counts.items()):
        print(f"  {k[0]:16s} / {k[1]:12s}: {v}/10 frames")
    return counts


def load_raw_prediction(model, seq, k, H, W):
    """Returns raw scalar field oriented as disparity-like (larger = closer) or metric depth."""
    if model.startswith("nb3_"):
        p = NB_DIR / model / seq / f"frame_{k:02d}.jpg"
        if not p.exists():
            return None, None
        im = Image.open(p).convert("L")
        arr = np.array(im.resize((W, H), Image.BILINEAR), dtype=np.float32) / 255.0
        return arr, "disp_gray"  # higher = closer
    else:
        mdir = MODEL_DIR_MAP.get(model, model)
        p = SOTA_DIR / mdir / seq / f"frame_{k:02d}.npz"
        if not p.exists():
            return None, None
        d = np.load(p)["depth"].astype(np.float32)
        if d.shape != (H, W):
            d = cv2.resize(d, (W, H), interpolation=cv2.INTER_LINEAR)
        # Replace non-finite with median valid
        fin = np.isfinite(d) & (d > 1e-4)
        if not fin.all():
            d = np.where(fin, d, np.median(d[fin]) if fin.any() else 2.0)
        return d, "depth_m"


def fit_affine_disp(x_disp, gt_m, mask):
    """Least-squares affine fit: a * x_disp + b ≈ 1 / gt_m."""
    xv = x_disp[mask].astype(np.float64)
    yv = 1.0 / np.maximum(gt_m[mask].astype(np.float64), 0.1)
    A = np.stack([xv, np.ones_like(xv)], axis=1)
    a, b = np.linalg.lstsq(A, yv, rcond=None)[0]
    inv_lo = max(1.0 / 12.0, float(np.percentile(yv, 0.2)) * 0.6)
    inv_hi = float(np.percentile(yv, 99.8)) * 1.4
    pred_inv = np.clip(a * x_disp.astype(np.float64) + b, inv_lo, inv_hi)
    pred_m = (1.0 / pred_inv).astype(np.float32)
    return pred_m, float(a), float(b)


def fit_gamma_disp(x_gray, gt_m, mask):
    """Optimal gamma-power disparity calibration: a * g^gamma + b ≈ 1 / gt_m."""
    xv = np.clip(x_gray[mask][::8].astype(np.float64), 1e-4, 1.0)
    yv = 1.0 / np.maximum(gt_m[mask][::8].astype(np.float64), 0.1)

    def neg_r2(gam):
        xg = np.power(xv, gam)
        A = np.stack([xg, np.ones_like(xg)], axis=1)
        c = np.linalg.lstsq(A, yv, rcond=None)[0]
        pred = c[0] * xg + c[1]
        return float(np.sum((yv - pred) ** 2))

    res = minimize_scalar(neg_r2, bounds=(0.3, 4.5), method="bounded")
    gam = float(res.x)
    xg_full = np.power(np.clip(x_gray.astype(np.float64), 1e-4, 1.0), gam)
    pred_m, a, b = fit_affine_disp(xg_full, gt_m, mask)
    return pred_m, gam


def calc_depth_metrics(pred_m, gt_m, mask):
    if mask.sum() < 50:
        return None
    p = np.maximum(pred_m[mask].astype(np.float64), 1e-3)
    g = np.maximum(gt_m[mask].astype(np.float64), 1e-3)
    absrel = float(np.mean(np.abs(p - g) / g))
    medrel = float(np.median(np.abs(p - g) / g))
    rmse = float(np.sqrt(np.mean((p - g) ** 2)))
    ratio = np.maximum(p / g, g / p)
    d1 = float(np.mean(ratio < 1.25))
    d2 = float(np.mean(ratio < 1.25 ** 2))
    ld = np.log(p) - np.log(g)
    silog = float(np.sqrt(max(0.0, np.mean(ld ** 2) - np.mean(ld) ** 2)) * 100.0)
    step = max(1, len(p) // 15000)
    rho = float(sp_stats.spearmanr(p[::step], g[::step]).statistic)
    return {
        "absrel": round(absrel, 4),
        "medrel": round(medrel, 4),
        "rmse_m": round(rmse, 4),
        "delta1": round(d1, 4),
        "delta2": round(d2, 4),
        "silog": round(silog, 2),
        "spearman": round(rho, 4),
    }


def measure_shift_and_edge_f1(rgb_img, disp_map, mask):
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    g_rgb = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    lo, hi = np.percentile(disp_map[mask], [2, 98])
    dn = np.clip((disp_map - lo) / (hi - lo + 1e-6), 0, 1).astype(np.float32)
    g_d = np.hypot(cv2.Sobel(dn, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(dn, cv2.CV_32F, 0, 1, ksize=3))

    # Best integer shift (-12..12)
    H, W = gray.shape
    pad = 16
    ref = g_rgb[pad:H-pad, pad:W-pad]
    ref_n = (ref - ref.mean()) / (ref.std() + 1e-6)
    best_v, bdx, bdy = -1.0, 0, 0
    for dy in range(-12, 13, 2):
        for dx in range(-12, 13, 2):
            c = g_d[pad+dy:H-pad+dy, pad+dx:W-pad+dx]
            v = float(np.mean(ref_n * (c - c.mean()) / (c.std() + 1e-6)))
            if v > best_v:
                best_v, bdx, bdy = v, dx, dy
    for dy in range(bdy-2, bdy+3):
        for dx in range(bdx-2, bdx+3):
            if abs(dx) > 12 or abs(dy) > 12: continue
            c = g_d[pad+dy:H-pad+dy, pad+dx:W-pad+dx]
            v = float(np.mean(ref_n * (c - c.mean()) / (c.std() + 1e-6)))
            if v > best_v:
                best_v, bdx, bdy = v, dx, dy

    # Edge F1
    e_rgb = (g_rgb > np.percentile(g_rgb[mask], 88)) & mask
    e_d = (g_d > np.percentile(g_d[mask], 88)) & mask
    k = np.ones((5, 5), np.uint8)
    prec = float(np.sum(e_d & cv2.dilate(e_rgb.astype(np.uint8), k).astype(bool)) / (np.sum(e_d) + 1e-6))
    rec = float(np.sum(e_rgb & cv2.dilate(e_d.astype(np.uint8), k).astype(bool)) / (np.sum(e_rgb) + 1e-6))
    f1 = 2 * prec * rec / (prec + rec + 1e-6)
    return math.hypot(bdx, bdy), round(f1, 4)


def compute_opw_temporal_flicker(rgbs, depths_global, valid_masks):
    """
    Optical-Flow Warped Temporal Consistency (OPW-Rel):
    Warps frame t's globally-aligned depth to frame t+1 using DIS dense optical flow
    with forward-backward consistency masking; measures relative depth flicker!
    """
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    H, W = rgbs[0].shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    opw_list = []
    for t in range(len(rgbs) - 1):
        g0 = cv2.cvtColor(rgbs[t], cv2.COLOR_RGB2GRAY)
        g1 = cv2.cvtColor(rgbs[t + 1], cv2.COLOR_RGB2GRAY)
        # Flow from t+1 -> t (backward flow lets us remap frame t onto frame t+1 directly!)
        flow_10 = dis.calc(g1, g0, None)
        flow_01 = dis.calc(g0, g1, None)
        map_x = grid_x + flow_10[:, :, 0]
        map_y = grid_y + flow_10[:, :, 1]
        # Warp depth_t and flow_01 into frame t+1 coordinates
        d0_warped = cv2.remap(depths_global[t], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        f01_warped_x = cv2.remap(flow_01[:, :, 0], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=100)
        f01_warped_y = cv2.remap(flow_01[:, :, 1], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=100)
        fb_err = np.hypot(flow_10[:, :, 0] + f01_warped_x, flow_10[:, :, 1] + f01_warped_y)
        in_bounds = (map_x >= 1) & (map_x < W - 2) & (map_y >= 1) & (map_y < H - 2)
        m = in_bounds & (fb_err < 1.5) & valid_masks[t + 1] & (d0_warped > 0.15) & (depths_global[t + 1] > 0.15)
        if m.sum() > 200:
            rel_diff = np.abs(depths_global[t + 1][m] - d0_warped[m]) / np.maximum(depths_global[t + 1][m], 0.15)
            opw_list.append(float(np.mean(rel_diff)))
    return round(float(np.mean(opw_list)), 4) if opw_list else None


def main():
    collect_nb3_outputs()

    results = {"by_seq": {}, "summary": {}}
    # Also store sample frames for visual strip
    vis_cache = {}

    for seq in SEQS:
        sdir = BENCH / seq
        rgbs = [np.array(Image.open(sdir / "rgb" / f"frame_{k:02d}.jpg").convert("RGB")) for k in range(10)]
        gts = [cv2.imread(str(sdir / "depth_mm" / f"frame_{k:02d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0 for k in range(10)]
        segs = None
        if (sdir / "seg").exists():
            segs = [cv2.imread(str(sdir / "seg" / f"frame_{k:02d}.png"), cv2.IMREAD_UNCHANGED) for k in range(10)]
        H, W = gts[0].shape
        valids = [(g > 0.20) & (g < 8.0) for g in gts]

        # Sensor GT OPW baseline (true physical motion/depth change noise floor)
        gt_opw = compute_opw_temporal_flicker(rgbs, gts, valids)
        print(f"\n================ SEQUENCE: {seq} ({W}x{H}, GT OPW floor={gt_opw:.4f}) ================")
        seq_res = {"gt_opw_floor": gt_opw, "models": {}}

        for model in ALL_MODELS:
            raws = []
            kind = None
            ok = True
            for k in range(10):
                arr, knd = load_raw_prediction(model, seq, k, H, W)
                if arr is None:
                    ok = False
                    break
                raws.append(arr)
                kind = knd
            if not ok:
                continue

            # Verify raw sign orientation against true GT depth (detect any disparity vs depth convention)
            raw_rhos = []
            for k in range(10):
                vm = valids[k]
                rv = raws[k][vm][::16]
                gv = gts[k][vm][::16]
                r_expected = -rv if kind == "disp_gray" else rv
                raw_rhos.append(float(sp_stats.spearmanr(r_expected, gv).statistic))
            mean_raw_rho = float(np.mean(raw_rhos))
            if kind == "depth_m" and mean_raw_rho < -0.2:
                print(f"  [SIGN WARNING] {model} on {seq} has raw Spearman(raw, gt_m)={mean_raw_rho:.3f} -> treating raw as inverse depth!")
                disps = [r.astype(np.float32) for r in raws]
            else:
                disps = [r if kind == "disp_gray" else (1.0 / np.maximum(r, 0.05)) for r in raws]

            # 1. Per-frame affine fit + gamma fit (for NB3) + raw metric (for MoGe-2 / DepthPro)
            pf_metrics, pf_gamma_metrics, pf_metric_raw = [], [], []
            pf_hand_absrel, pf_obj_absrel, pf_ho_absrel, pf_bg_absrel = [], [], [], []
            scales_a, shifts_px, edge_f1s = [], [], []
            pf_preds = []

            for k in range(10):
                pred_m, a, b = fit_affine_disp(disps[k], gts[k], valids[k])
                pf_preds.append(pred_m)
                scales_a.append(a)
                m_pf = calc_depth_metrics(pred_m, gts[k], valids[k])
                pf_metrics.append(m_pf)

                if model.startswith("nb3_"):
                    pred_g, _ = fit_gamma_disp(disps[k], gts[k], valids[k])
                    pf_gamma_metrics.append(calc_depth_metrics(pred_g, gts[k], valids[k]))
                if model in ("moge2", "depthpro"):
                    pf_metric_raw.append(calc_depth_metrics(raws[k], gts[k], valids[k]))

                if segs is not None:
                    mh = valids[k] & (segs[k] == 255)
                    mo = valids[k] & (segs[k] > 0) & (segs[k] < 255)
                    mho = valids[k] & (segs[k] > 0)
                    mbg = valids[k] & (segs[k] == 0)
                    if mh.sum() > 100: pf_hand_absrel.append(calc_depth_metrics(pred_m, gts[k], mh)["absrel"])
                    if mo.sum() > 100: pf_obj_absrel.append(calc_depth_metrics(pred_m, gts[k], mo)["absrel"])
                    if mho.sum() > 100: pf_ho_absrel.append(calc_depth_metrics(pred_m, gts[k], mho)["absrel"])
                    if mbg.sum() > 100: pf_bg_absrel.append(calc_depth_metrics(pred_m, gts[k], mbg)["absrel"])

                sh, ef1 = measure_shift_and_edge_f1(rgbs[k], disps[k], valids[k])
                shifts_px.append(sh)
                edge_f1s.append(ef1)

            # 2. VIDEO-LEVEL GLOBAL SCALE+SHIFT FIT (ONE shared a, b across ALL 10 frames!)
            x_all = np.concatenate([disps[k][valids[k]][::4] for k in range(10)]).astype(np.float64)
            y_all = np.concatenate([1.0 / np.maximum(gts[k][valids[k]][::4], 0.1) for k in range(10)]).astype(np.float64)
            A_all = np.stack([x_all, np.ones_like(x_all)], axis=1)
            a_glob, b_glob = np.linalg.lstsq(A_all, y_all, rcond=None)[0]
            inv_lo = max(1.0 / 12.0, float(np.percentile(y_all, 0.2)) * 0.6)
            inv_hi = float(np.percentile(y_all, 99.8)) * 1.4
            glob_preds = [(1.0 / np.clip(a_glob * disps[k].astype(np.float64) + b_glob, inv_lo, inv_hi)).astype(np.float32) for k in range(10)]
            glob_metrics = [calc_depth_metrics(glob_preds[k], gts[k], valids[k]) for k in range(10)]

            # Temporal consistency (OPW on globally-aligned depths!)
            opw = compute_opw_temporal_flicker(rgbs, glob_preds, valids)
            # Static background temporal std (on DexYCB where camera is static!)
            static_bg_std_mm = None
            if segs is not None:
                bg_all = np.ones((H, W), dtype=bool)
                for k in range(10):
                    bg_all &= valids[k] & (segs[k] == 0)
                if bg_all.sum() > 500:
                    stack_bg = np.stack([glob_preds[k][bg_all] for k in range(10)], axis=0)
                    static_bg_std_mm = round(float(np.mean(np.std(stack_bg, axis=0)) * 1000.0), 1)

            # Cross-frame scale CV (%)
            sc_arr = np.array(scales_a, dtype=np.float64)
            scale_cv = round(float(np.std(sc_arr) / (abs(np.mean(sc_arr)) + 1e-8) * 100.0), 2)

            agg = {
                "pf_absrel": round(float(np.mean([m["absrel"] for m in pf_metrics])), 4),
                "pf_medrel": round(float(np.mean([m["medrel"] for m in pf_metrics])), 4),
                "pf_rmse_m": round(float(np.mean([m["rmse_m"] for m in pf_metrics])), 4),
                "pf_delta1": round(float(np.mean([m["delta1"] for m in pf_metrics])), 4),
                "pf_delta2": round(float(np.mean([m["delta2"] for m in pf_metrics])), 4),
                "pf_silog": round(float(np.mean([m["silog"] for m in pf_metrics])), 2),
                "pf_spearman": round(float(np.mean([m["spearman"] for m in pf_metrics])), 4),
                "raw_spearman": round(mean_raw_rho, 4),
                "pf_gamma_absrel": round(float(np.mean([m["absrel"] for m in pf_gamma_metrics])), 4) if pf_gamma_metrics else None,
                "pf_gamma_delta1": round(float(np.mean([m["delta1"] for m in pf_gamma_metrics])), 4) if pf_gamma_metrics else None,
                "raw_metric_absrel": round(float(np.mean([m["absrel"] for m in pf_metric_raw])), 4) if pf_metric_raw else None,
                "raw_metric_delta1": round(float(np.mean([m["delta1"] for m in pf_metric_raw])), 4) if pf_metric_raw else None,
                "glob_absrel": round(float(np.mean([m["absrel"] for m in glob_metrics])), 4),
                "glob_delta1": round(float(np.mean([m["delta1"] for m in glob_metrics])), 4),
                "opw_flicker": opw,
                "static_bg_std_mm": static_bg_std_mm,
                "scale_cv_pct": scale_cv,
                "scales_per_frame": [round(float(x), 4) for x in scales_a],
                "shift_px_mean": round(float(np.mean(shifts_px)), 2),
                "edge_f1": round(float(np.mean(edge_f1s)), 4),
                "hand_absrel": round(float(np.mean(pf_hand_absrel)), 4) if pf_hand_absrel else None,
                "obj_absrel": round(float(np.mean(pf_obj_absrel)), 4) if pf_obj_absrel else None,
                "ho_absrel": round(float(np.mean(pf_ho_absrel)), 4) if pf_ho_absrel else None,
                "bg_absrel": round(float(np.mean(pf_bg_absrel)), 4) if pf_bg_absrel else None,
            }
            seq_res["models"][model] = agg

            # Save representative frame k=5 for visual strip
            vis_cache[(seq, model)] = glob_preds[5]

            ho_s = f" | Hand+Obj={agg['ho_absrel']:.3f} (Hand={agg['hand_absrel']:.3f})" if agg["ho_absrel"] is not None else ""
            gam_s = f" (γ:{agg['pf_gamma_absrel']:.3f})" if agg["pf_gamma_absrel"] is not None else ""
            bg_s = f" | BgStd={static_bg_std_mm}mm" if static_bg_std_mm is not None else ""
            print(f"  {model:16s} | PF AbsRel={agg['pf_absrel']:.4f}{gam_s} δ1={agg['pf_delta1']*100:5.1f}% ρ={agg['pf_spearman']:.3f} | GlobAbsRel={agg['glob_absrel']:.4f} δ1={agg['glob_delta1']*100:5.1f}% | OPW={opw:.4f} CV={scale_cv:5.1f}%{bg_s}{ho_s} | sh={agg['shift_px_mean']:.1f}px EF1={agg['edge_f1']:.3f}")

        vis_cache[(seq, "rgb")] = rgbs[5]
        vis_cache[(seq, "gt")] = gts[5]
        vis_cache[(seq, "valid")] = valids[5]
        results["by_seq"][seq] = seq_res

    # Overall summary across all 3 sequences (and separately across the 2 sequences with anchored10!)
    overall = {}
    for model in ALL_MODELS:
        seqs_avail = [s for s in SEQS if model in results["by_seq"][s]["models"]]
        if not seqs_avail:
            continue
        def avg(key):
            vs = [results["by_seq"][s]["models"][model][key] for s in seqs_avail if results["by_seq"][s]["models"][model][key] is not None]
            return round(float(np.mean(vs)), 4) if vs else None
        overall[model] = {
            "seqs": seqs_avail,
            "pf_absrel": avg("pf_absrel"),
            "pf_medrel": avg("pf_medrel"),
            "pf_gamma_absrel": avg("pf_gamma_absrel"),
            "pf_delta1": avg("pf_delta1"),
            "pf_spearman": avg("pf_spearman"),
            "glob_absrel": avg("glob_absrel"),
            "glob_delta1": avg("glob_delta1"),
            "opw_flicker": avg("opw_flicker"),
            "scale_cv_pct": avg("scale_cv_pct"),
            "static_bg_std_mm": avg("static_bg_std_mm"),
            "ho_absrel": avg("ho_absrel"),
            "hand_absrel": avg("hand_absrel"),
            "bg_absrel": avg("bg_absrel"),
            "shift_px_mean": avg("shift_px_mean"),
            "edge_f1": avg("edge_f1"),
        }
    results["summary"] = overall

    with open(BENCH / "gt_benchmark_results.json", "w") as fp:
        json.dump(results, fp, indent=2, ensure_ascii=False)
    web_data_dir = PROJ / "docs" / "data"
    web_data_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(BENCH / "gt_benchmark_results.json", web_data_dir / "gt_benchmark_results.json")

    # ======================== PUBLICATION-GRADE DARK CHARTS ========================
    plt.rcParams.update({
        "figure.facecolor": "#0c1018",
        "axes.facecolor": "#121826",
        "axes.edgecolor": "#2c3852",
        "axes.labelcolor": "#dce4f7",
        "xtick.color": "#9fb0cf",
        "ytick.color": "#9fb0cf",
        "text.color": "#eef2ff",
        "grid.color": "#232d42",
        "font.size": 9.5,
    })

    # Chart 1: True Sensor-GT Accuracy Leaderboard (All 8 Models across DexYCB & TUM Desk)
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6), dpi=170)
    m_order = ["nb3_single", "nb3_multiref10", "nb3_anchored10", "moge2", "depthpro", "da3_mono", "da3_l11_single", "da3_l11_mv10"]
    labels_short = [MODEL_LABELS[m] for m in m_order]
    y = np.arange(len(m_order))

    # Panel A: Per-Frame AbsRel (DexYCB avg vs TUM Desk)
    ax = axes[0]
    dex_abs = [np.mean([results["by_seq"][s]["models"][m]["pf_absrel"] for s in ["dexycb_s03", "dexycb_s07"] if m in results["by_seq"][s]["models"]]) for m in m_order]
    tum_abs = [results["by_seq"]["tum_desk"]["models"][m]["pf_absrel"] for m in m_order]
    b1 = ax.barh(y - 0.18, dex_abs, 0.34, label="DexYCB Manipulation (RealSense D415, 20f)", color="#f472b6")
    b2 = ax.barh(y + 0.18, tum_abs, 0.34, label="TUM freiburg1_desk (Kinect v1, 10f)", color="#38bdf8")
    for i, (dv, tv) in enumerate(zip(dex_abs, tum_abs)):
        ax.text(dv + 0.006, i - 0.18, f"{dv:.3f}", va="center", fontsize=8)
        ax.text(tv + 0.006, i + 0.18, f"{tv:.3f}", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels(labels_short)
    ax.invert_yaxis(); ax.set_xlim(0, max(dex_abs) * 1.18); ax.set_xlabel("Per-Frame Affine AbsRel ↓")
    ax.set_title("Per-Frame Depth Error vs True Sensor GT ↓", fontweight="bold")
    ax.grid(axis="x", alpha=0.35)

    # Panel B: Global Video-Aligned δ1 (<1.25) ↑
    ax = axes[1]
    dex_d1 = [np.mean([results["by_seq"][s]["models"][m]["glob_delta1"]*100 for s in ["dexycb_s03", "dexycb_s07"] if m in results["by_seq"][s]["models"]]) for m in m_order]
    tum_d1 = [results["by_seq"]["tum_desk"]["models"][m]["glob_delta1"]*100 for m in m_order]
    ax.barh(y - 0.18, dex_d1, 0.34, color="#f472b6")
    ax.barh(y + 0.18, tum_d1, 0.34, color="#38bdf8")
    for i, (dv, tv) in enumerate(zip(dex_d1, tum_d1)):
        ax.text(dv + 1.0, i - 0.18, f"{dv:.1f}%", va="center", fontsize=8)
        ax.text(tv + 1.0, i + 0.18, f"{tv:.1f}%", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels([])
    ax.invert_yaxis(); ax.set_xlim(0, 118); ax.set_xlabel("Global Video-Aligned δ1 (<1.25) ↑ (%)")
    ax.set_title("Video-Wide Depth Accuracy (Global δ1 ↑)", fontweight="bold")
    ax.grid(axis="x", alpha=0.35)

    # Panel C: Optical-Flow Temporal Flicker (OPW ↓)
    ax = axes[2]
    dex_opw = [np.mean([results["by_seq"][s]["models"][m]["opw_flicker"] for s in ["dexycb_s03", "dexycb_s07"] if m in results["by_seq"][s]["models"]]) for m in m_order]
    tum_opw = [results["by_seq"]["tum_desk"]["models"][m]["opw_flicker"] for m in m_order]
    ax.barh(y - 0.18, dex_opw, 0.34, color="#f472b6")
    ax.barh(y + 0.18, tum_opw, 0.34, color="#38bdf8")
    for i, (dv, tv) in enumerate(zip(dex_opw, tum_opw)):
        ax.text(dv + 0.003, i - 0.18, f"{dv:.3f}", va="center", fontsize=8)
        ax.text(tv + 0.003, i + 0.18, f"{tv:.3f}", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels([])
    ax.invert_yaxis(); ax.set_xlim(0, max(max(dex_opw), max(tum_opw)) * 1.18); ax.set_xlabel("Optical-Flow Warped Temporal Flicker (OPW ↓)")
    ax.set_title("Temporal Depth Consistency (OPW ↓)", fontweight="bold")
    ax.grid(axis="x", alpha=0.35)

    fig.legend([b1, b2], ["DexYCB Manipulation (RealSense D415, 20f)", "TUM freiburg1_desk (Kinect v1, 10f)"],
               loc="upper center", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.99))
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(ART_FIGS / "gt_chart1_accuracy_leaderboard.png", dpi=170)
    plt.savefig(WEB_CHARTS / "gt_chart1_accuracy_leaderboard.png", dpi=170)
    plt.close()

    # Chart 2: Direct Controlled Ablation — Does 10-Frame Reference Help Nano Banana 3? (vs DA3 Single -> MultiView-10!)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=170)
    ab_models = ["nb3_single", "nb3_multiref10", "nb3_anchored10", "da3_l11_single", "da3_l11_mv10"]
    ab_lbls = ["NB3\nSingle (1f)", "NB3\nMultiRef (10f)", "NB3\n10f+Anchor", "DA3 v1.1\nSingle (1f)", "DA3 v1.1\nMultiView (10f)"]
    ab_cols = ["#fb923c", "#f59e0b", "#fbbf24", "#818cf8", "#34d399"]
    ax_x = np.arange(len(ab_models))

    # Evaluated across ALL 3 sequences (30 frames) when available, else common intersection
    s_common = [s for s in SEQS if all(m in results["by_seq"][s]["models"] for m in ab_models)]
    s_tag = "All 3 Seqs, 30f" if len(s_common) == 3 else " + ".join(s_common)
    for idx_p, (metric_k, title, ylabel) in enumerate([
        ("pf_absrel", f"Per-Frame AbsRel ↓ ({s_tag})", "AbsRel ↓"),
        ("glob_absrel", f"Global Video-Wide AbsRel ↓ ({s_tag})", "Global AbsRel ↓"),
        ("opw_flicker", f"Temporal Flicker OPW ↓ ({s_tag})", "OPW Rel Flicker ↓"),
    ]):
        ax = axes[idx_p]
        vals = [float(np.mean([results["by_seq"][s]["models"][m][metric_k] for s in s_common])) for m in ab_models]
        bars = ax.bar(ax_x, vals, color=ab_cols, width=0.58)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + max(vals)*0.025, f"{v:.3f}", ha="center", fontsize=9, fontweight="bold")
        ax.set_xticks(ax_x); ax.set_xticklabels(ab_lbls, fontsize=8.5)
        ax.set_ylim(0, max(vals) * 1.22); ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.35)
    plt.tight_layout()
    plt.savefig(ART_FIGS / "gt_chart2_single_vs_multiref10.png", dpi=170)
    plt.savefig(WEB_CHARTS / "gt_chart2_single_vs_multiref10.png", dpi=170)
    plt.close()

    # Chart 3: DexYCB Foreground Hand+Object Accuracy & Frame-by-Frame Scale Stability
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 4.8), dpi=170)
    ax = axes[0]
    m_ho = ["nb3_single", "nb3_multiref10", "nb3_anchored10", "moge2", "depthpro", "da3_mono", "da3_l11_mv10"]
    xh = np.arange(len(m_ho))
    w = 0.26
    h_vals = [results["by_seq"]["dexycb_s03"]["models"][m]["hand_absrel"] for m in m_ho]
    o_vals = [results["by_seq"]["dexycb_s03"]["models"][m]["obj_absrel"] for m in m_ho]
    b_vals = [results["by_seq"]["dexycb_s03"]["models"][m]["bg_absrel"] for m in m_ho]
    ax.bar(xh - w, h_vals, w, label="Hand Only (seg=255)", color="#f472b6")
    ax.bar(xh,     o_vals, w, label="YCB Objects", color="#fbbf24")
    ax.bar(xh + w, b_vals, w, label="Room Background", color="#38bdf8")
    ax.set_xticks(xh); ax.set_xticklabels([MODEL_LABELS[m].replace(" ", "\n") for m in m_ho], fontsize=8)
    ax.set_ylabel("AbsRel Error vs RealSense D415 GT ↓")
    ax.set_title("DexYCB s03: Hand vs Object vs Background Depth Error", fontweight="bold")
    ax.grid(axis="y", alpha=0.35); ax.legend(fontsize=8.5, frameon=False)

    ax = axes[1]
    ts = np.arange(10)
    for m, col, mk in [
        ("nb3_single", "#fb923c", "o-"),
        ("nb3_multiref10", "#f59e0b", "s--"),
        ("nb3_anchored10", "#fbbf24", "D-"),
        ("moge2", "#38bdf8", "^-"),
        ("da3_l11_mv10", "#34d399", "v-"),
    ]:
        sc = np.array(results["by_seq"]["dexycb_s03"]["models"][m]["scales_per_frame"])
        sc_norm = sc / (np.mean(sc) + 1e-8)
        ax.plot(ts, sc_norm, mk, color=col, lw=2, label=f"{MODEL_LABELS[m]} (CV={results['by_seq']['dexycb_s03']['models'][m]['scale_cv_pct']:.1f}%)")
    ax.axhline(1.0, color="#64748b", ls=":", lw=1)
    ax.set_xticks(ts); ax.set_xticklabels([f"f{k:02d}" for k in ts])
    ax.set_ylabel("Normalized Per-Frame Scale Factor (a_t / mean)")
    ax.set_title("Cross-Frame Depth Scale Stability on DexYCB s03", fontweight="bold")
    ax.grid(alpha=0.35); ax.legend(fontsize=8, frameon=False)
    plt.tight_layout()
    plt.savefig(ART_FIGS / "gt_chart3_hoi_foreground_and_scale.png", dpi=170)
    plt.savefig(WEB_CHARTS / "gt_chart3_hoi_foreground_and_scale.png", dpi=170)
    plt.close()

    # Chart 4: Visual Side-by-Side Strip (Frame 05 of DexYCB s03, DexYCB s07, TUM Desk on SHARED Turbo Scale!)
    cols_v = [
        ("RGB (f05)", "rgb"),
        ("True Sensor GT", "gt"),
        ("NB3 Single (1f)", "nb3_single"),
        ("NB3 MultiRef (10f)", "nb3_multiref10"),
        ("NB3 10f+Anchor", "nb3_anchored10"),
        ("MoGe-2", "moge2"),
        ("Depth Pro", "depthpro"),
        ("DA3-L v1.1 (10f MV)", "da3_l11_mv10"),
    ]
    fig, axes = plt.subplots(len(SEQS), len(cols_v), figsize=(19, 6.4), dpi=150)
    for r, seq in enumerate(SEQS):
        gt = vis_cache[(seq, "gt")]
        vm = vis_cache[(seq, "valid")]
        inv_gt = 1.0 / np.maximum(gt[vm], 0.15)
        lo, hi = np.percentile(inv_gt, [2, 98])
        for c, (ctitle, key) in enumerate(cols_v):
            ax = axes[r, c]
            if key == "rgb":
                ax.imshow(vis_cache[(seq, "rgb")])
            elif (seq, key) in vis_cache:
                d = vis_cache[(seq, key)]
                inv_d = 1.0 / np.maximum(d, 0.15)
                norm = np.clip((inv_d - lo) / (hi - lo + 1e-6), 0, 1)
                rgba = plt.get_cmap("turbo")(norm)[:, :, :3]
                if key == "gt":
                    rgba[~vm] = 0.05  # dark missing sensor holes
                ax.imshow(rgba)
            else:
                ax.text(0.5, 0.5, "N/A\n(not run)", ha="center", va="center", color="#64748b", fontsize=9)
                ax.set_facecolor("#0a0d14")
            ax.axis("off")
            if r == 0:
                ax.set_title(ctitle, fontsize=9.5, fontweight="bold", pad=5)
            if c == 0:
                ax.text(8, 30, seq, color="white", fontsize=9.5, fontweight="bold",
                        bbox=dict(facecolor="black", alpha=0.65, pad=2, edgecolor="none"))
    plt.tight_layout(pad=0.35)
    plt.savefig(ART_FIGS / "gt_chart4_visual_strip.png", dpi=150)
    plt.savefig(WEB_CHARTS / "gt_chart4_visual_strip.png", dpi=150)
    plt.close()

    print("\n================ OVERALL SUMMARY ================")
    print(json.dumps(overall, indent=2))
    print("Saved gt_benchmark_results.json and 4 GT charts!")


if __name__ == "__main__":
    main()
