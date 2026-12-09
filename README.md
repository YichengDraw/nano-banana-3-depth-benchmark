# Can Nano Banana 3 Replace Specialized Depth & Normal SOTA Models?

<p align="center">
  <strong>An Empirical Benchmark of Generative Image Priors vs. Specialized 3D Vision Models (MoGe-2, Apple Depth Pro, Depth Anything 3, Marigold v1.1, DSINE)</strong><br/>
  <em>Including Real Hardware-Sensor Video Depth Ground Truth (DexYCB RealSense D415 &amp; TUM RGB-D Kinect v1) + Single-Frame vs. 10-Frame Multi-Reference Ablation</em>
</p>

<p align="center">
  <a href="https://yichengdraw.github.io/nano-banana-3-depth-benchmark/"><strong>Live Interactive 3D Showcase &amp; Dashboard</strong></a> ·
  <a href="./README_zh.md"><strong>中文版 README</strong></a> ·
  <a href="./results/gt_benchmark_results.json"><strong>Raw Benchmark JSON</strong></a>
</p>

---

## TL;DR — Executive Verdict

Generative multimodal image models like **Nano Banana 3** can draw shockingly sharp depth maps, surface normals, and semantic segmentations on demand. **Can they actually replace specialized 3D geometry models in a reconstruction or robotics pipeline? And does feeding 10 frames from the same video as reference make video depth better?**

We ran a two-part quantitative benchmark — **30 real hardware-sensor RGB-D video frames** (DexYCB RealSense D415 + TUM RGB-D Kinect v1) plus **real-world architectural/campus scenes** — comparing Nano Banana 3 against **5 specialized depth models** (`MoGe-2`, `Apple Depth Pro`, `Depth Anything 3 Mono-L`, `DA3-Large v1.1 Single`, and `DA3-Large v1.1 10-Frame Joint Multi-View`) and **2 specialized normal models** (`Marigold Normals v1.1`, `DSINE`).

> **Note on Architecture**: Unlike Nano Banana 3 (a unified multimodal generative model), **all 5 specialized depth SOTA baselines tested here are deterministic, single-pass feed-forward ViTs (DINOv2-style backbones + DPT heads)** predicting continuous `float32` geometry in 30–70 ms/frame — **not** diffusion/DiT models.

### Headline Findings

1. **No — Nano Banana 3 cannot replace specialized metric/multi-view 3D models as a reconstruction backbone.**
   - On clean moving-camera indoor ground truth (**TUM `freiburg1_desk`**, Kinect v1), specialized 10-frame multi-view **`DA3-L v1.1 (10f MV)`** runs all 10 frames jointly in **0.62 s** on an RTX 4090 and achieves **`1.91%` per-frame AbsRel / `2.20%` global video AbsRel (`99.4%` δ1)**; single-frame metric **`MoGe-2`** achieves **`2.23%` AbsRel (`99.1%` global δ1)**.
   - Nano Banana 3 achieves **`5.32%–5.68%` linear AbsRel** (`3.12%` after nonlinear gamma calibration `g^γ`), while its **video-wide global AbsRel (`9.61%`) remains 4.4× worse than `DA3-L v1.1 (10f MV)`**, with no metric scale, no camera intrinsics/extrinsics, `40.5°` depth–normal 3D self-inconsistency (vs. `15.7°` for `MoGe-2`), and ~200× slower throughput.
2. **Yes — feeding 10 video frames as reference genuinely improves Nano Banana 3, with a sharp division of labor:**
   - **10-Frame RGB Reference (`NB3 MultiRef-10` vs. `NB3 Single`)** improves 3D spatial comprehension and dynamic foreground geometry: overall outlier-robust median error (`MedRel`) drops **-13.6%** (`10.54% → 9.11%`), **DexYCB hand depth error drops -19.3%** (`-33.8%` on `s03`: `0.198 → 0.131`), and moving-camera **TUM Desk global δ1 jumps `+5.2%` (`90.9% → 96.1%`)** with optical-flow flicker (`OPW`) cut by **-37.0%**. However, RGB reference alone cannot lock per-frame grayscale exposure on static-camera manipulation videos.
   - **10-Frame RGB + Frame-0 Depth Scale Anchor (`NB3 MultiRef+Anchor`)** crushes temporal flicker by **-68.9%** overall (`OPW: 0.149 → 0.0463` — **matching 10-frame joint `DA3-L v1.1 MV` `0.0448` and beating `MoGe-2` `0.0566` & `Depth Pro` `0.0562`**) and cuts static background jitter by **66%–71%**. The catch: locking an 8-bit grayscale scale causes **8-bit near-range highlight saturation** whenever a lifted hand or moving camera gets closer than the anchor frame.
3. **Where Nano Banana 3 genuinely beats specialized SOTA:**
   - **Extreme edge & thin-structure sharpness (`Edge F1 = 0.692–0.701` vs. `0.519–0.564` across all 5 SOTA)** — razor-sharp cables, thin aluminum rigs, finger gaps, and pens in a mug, cleaner even than RealSense D415 hardware stereo depth (no stereo bleed halos), and **`0.00 px` pixel drift** when generated as a standalone depth map (eliminating the `7.7–24 px` panel drift seen in 2×2 quad infographics).
   - **Semantic & optical reasoning in SOTA failure modes**: sees cleanly *through* reflective glass windows (Scene `#223`, where `MoGe-2` and `Depth Pro` latch onto the glass pane) and outperforms all 3 DA3 variants on static-camera dynamic hand-object foregrounds (`DexYCB Hand+Obj: 0.109` vs. `DA3-L v1.1 10f MV: 0.170`, which breaks down when camera baseline is zero and foreground hands move).

---

## Interactive 3D WebGL Showcase & Benchmark Dashboard

Explore the 9 public architectural/campus 3D reconstructions (free orbit/pan/zoom/WASD fly-around, live depth-source switching across `NB3` / `MoGe-2` / `Depth Pro` / `DA3`, real-time normal relighting, 2D wipe comparator, and the complete 30-frame DexYCB/TUM GT video dashboard) directly in your browser:

👉 **[https://yichengdraw.github.io/nano-banana-3-depth-benchmark/](https://yichengdraw.github.io/nano-banana-3-depth-benchmark/)**

*(Note: 5 personal desktop close-up photos from our initial single-image study are omitted from the public gallery for privacy; full public hand-object manipulation evaluation is provided on DexYCB with real RealSense D415 hardware ground truth.)*

---

## Part 1: Real Hardware-Sensor Video Depth Benchmark (DexYCB & TUM RGB-D)

### Experimental Setup (30 Real RGB-D Frames × 8 Models = 240 Evaluations)

| Sequence | Dataset & Sensor | Motion Regime | Ground Truth |
| :--- | :--- | :--- | :--- |
| **`dexycb_s03`** | DexYCB (`subject-03 / 20200820_135545`) · RealSense D415 | Static camera + dynamic hand grasping & lifting Cheez-It box | 16-bit mm hardware depth + pixel-wise Hand / Object / BG masks |
| **`dexycb_s07`** | DexYCB (`subject-07 / 20200928_143425`) · RealSense D415 | Static camera + empty desk (`f00–f01`) then hand entering to grasp coffee can | 16-bit mm hardware depth + pixel-wise Hand / Object / BG masks |
| **`tum_desk`** | TUM RGB-D (`freiburg1_desk`) · Microsoft Kinect v1 | Handheld moving camera orbiting cluttered desk (strong 3D parallax) | Clean dense 16-bit mm structured-light depth (0 stereo-bleed halos) |

**Controlled Multi-Reference Protocol for Nano Banana 3** (all 87 standalone 4:3 depth maps verified: 0 aspect anomalies, 0 depth inversions, `0.00 px` mean shift):
- **`NB3 Single (1f)`**: Target RGB frame `[frame_k]` only.
- **`NB3 MultiRef (10f)`**: `[frame_k, ref_sheet_10frames]` — full-res target frame paired with a crisp `2560×824` 2×5 labeled sheet of all 10 consecutive video frames (`512×384` per frame).
- **`NB3 MultiRef+Anchor`**: `[frame_k, ref_sheet_10frames, depth_f00]` — adds Frame 00's generated depth map as an explicit grayscale intensity/scale anchor.

![True Sensor-GT Accuracy & Temporal Consistency Leaderboard](./docs/assets/charts/gt_chart1_accuracy_leaderboard.png)

### 1.1 Overall 30-Frame Summary (All 3 Sequences)

| Model | PF AbsRel ↓ | PF MedRel ↓ | γ-AbsRel ↓ | PF ρ ↑ | Global AbsRel ↓ | Global δ1 ↑ | OPW Flicker ↓ | Static BG Std (mm) ↓ | DexYCB Hand+Obj ↓ | Edge F1 ↑ | Shift (px) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NB3 Single (1f)`** | 0.2405 | 0.1054 | 0.1821 | 0.9449 | 0.2717 | 73.6% | 0.1488 | 633.4 | 0.1259 | 0.692 | **0.00** |
| **`NB3 MultiRef (10f)`** | 0.2319 | 0.0911 | 0.1824 | 0.9460 | 0.2761 | 73.2% | 0.1493 | 915.4 | 0.1092 | 0.694 | **0.00** |
| **`NB3 MultiRef+Anchor`** | 0.2458 | 0.0925 | 0.1870 | 0.9447 | 0.2599 | **75.9%** | 0.0463 | 198.8 | 0.1321 | **0.701** | **0.00** |
| **`MoGe-2 (Metric)`** | **0.1687** | **0.0715** | — | **0.9546** | **0.1760** | 75.7% | 0.0566 | 139.3 | 0.0783 | 0.533 | 0.30 |
| **`Depth Pro (Metric)`** | 0.1802 | 0.0755 | — | 0.9508 | 0.1885 | 74.7% | 0.0562 | 128.6 | **0.0759** | 0.564 | 0.12 |
| **`DA3 Mono-L (1f)`** | 0.1929 | 0.0951 | — | 0.9527 | 0.2141 | 70.8% | **0.0376** | **107.5** | 0.1103 | 0.523 | 0.73 |
| **`DA3-L v1.1 (1f)`** | 0.1877 | 0.0914 | — | 0.9466 | 0.2768 | 57.4% | 0.1134 | 339.4 | 0.1226 | 0.553 | 0.45 |
| **`DA3-L v1.1 (10f MV)`** | 0.2109 | 0.1302 | — | 0.9392 | 0.2138 | 68.8% | 0.0448 | 150.2 | 0.1699 | 0.519 | 0.84 |

*Why is full-frame DexYCB AbsRel ~0.24–0.34 even for MoGe-2/DepthPro while MedRel is only 0.07–0.11? RealSense D415 stereo block-matching produces foreground depth bleed halos (`~1.2 m`) around the thin aluminum gantry bars in front of the `5.8 m` far lab wall (`p95` error `166%–213%`). Clean dense **TUM Desk** and segmented **DexYCB Hand+Obj** isolate true geometric accuracy cleanly.*

### 1.2 Clean Moving-Camera Benchmark: TUM RGB-D `freiburg1_desk` (Kinect v1)

| Model | PF AbsRel ↓ | PF MedRel ↓ | γ-AbsRel ↓ | RMSE (m) ↓ | PF ρ ↑ | Global AbsRel ↓ | Global δ1 ↑ | OPW Flicker ↓ | Scale CV ↓ | Edge F1 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DA3-L v1.1 (10f MV)`** | **0.0191** | **0.0117** | — | **0.0658** | **0.990** | **0.0220** | **99.4%** | 0.0559 | **3.4%** | 0.533 |
| **`MoGe-2 (Metric)`** | 0.0223 | 0.0119 | — | 0.0741 | 0.985 | 0.0361 | 99.1% | 0.0799 | 7.5% | 0.566 |
| **`DA3-L v1.1 (1f)`** | 0.0287 | 0.0177 | — | 0.0863 | 0.982 | 0.1349 | 82.5% | 0.0592 | 16.8% | 0.611 |
| **`Depth Pro (Metric)`** | 0.0290 | 0.0181 | — | 0.0853 | 0.979 | 0.0472 | 98.9% | 0.0907 | 6.4% | 0.613 |
| **`DA3 Mono-L (1f)`** | 0.0497 | 0.0366 | — | 0.1567 | 0.989 | 0.1053 | 93.0% | 0.0535 | 5.9% | 0.586 |
| **`NB3 Single (1f)`** | 0.0568 | 0.0429 | **0.0312** | 0.1586 | 0.978 | 0.1146 | 90.9% | 0.0759 | 11.7% | 0.679 |
| **`NB3 MultiRef (10f)`** | 0.0532 | 0.0398 | 0.0319 | 0.1410 | 0.978 | 0.0963 | 96.1% | **0.0478** | 13.9% | 0.688 |
| **`NB3 MultiRef+Anchor`** | 0.0541 | 0.0404 | 0.0344 | 0.1561 | 0.961 | 0.0961 | 96.9% | 0.0664 | 20.9% | **0.691** |

### 1.3 Controlled 10-Frame Ablation & Visual Comparison

![Controlled 10-Frame Reference Ablation](./docs/assets/charts/gt_chart2_single_vs_multiref10.png)

![DexYCB Hand/Object Foreground Error & Cross-Frame Scale Stability](./docs/assets/charts/gt_chart3_hoi_foreground_and_scale.png)

![Shared-Scale Visual Comparison across DexYCB s03, DexYCB s07, and TUM Desk](./docs/assets/charts/gt_chart4_visual_strip.png)

---

## Part 2: Single-Image Depth, Surface Normals & 3D Physics Self-Consistency

We also evaluated Nano Banana 3's 2×2 quad infographics (RGB / Normals / Depth / Semantic Segmentation, 2K vs. 8K upscaled) against `MoGe-2`, `Depth Pro`, `DA3 Mono-L`, `Marigold Normals v1.1`, and `DSINE`:

- **Nonlinear Gamma Depth Encoding**: NB3 grayscale depth is *not* linear `Z` (`R² = 0.782`) or linear disparity `1/Z` (`R² = 0.680`), but follows a perceptually tone-mapped gamma disparity curve (`γ ≈ 3.63`, `R² = 0.810`).
- **3D Depth–Normal Self-Inconsistency**: Computing surface normals directly from the depth map and comparing them against the model's own normal map (a GT-free 3D physics law) exposes **`40.5°` internal disagreement for NB3** vs. **`15.7°` for `MoGe-2`**.
- **2×2 Quad Drift vs. Standalone Generation**: Generating 2×2 quad infographics introduces `7.7 px` median raw-to-panel drift and up to `24 px` inter-panel misalignment; generating a **standalone single-panel depth map** (Part 1) eliminates this completely (`0.00 px`).
- **8K Upscaling Adds Zero Geometric Accuracy**: 8K upscaled panels yielded `Δρ = +0.0001` and `ΔNormal = +0.7°` over 2K.

![Public Visual Gallery: #230 Glass Staircase, #228 Library Corridor, #223 Through-Glass Window](./docs/assets/charts/chart4_visual_gallery.png)

<details>
<summary><strong>Click to expand Part 2 quantitative charts (Depth, Normals, 3D Physics &amp; Drift)</strong></summary>

![Depth Benchmark](./docs/assets/charts/chart1_depth_benchmark.png)
![Normal Benchmark](./docs/assets/charts/chart2_normal_benchmark.png)
![3D Physics Self-Consistency & Pixel Drift](./docs/assets/charts/chart3_physics_and_drift.png)

</details>

---

## Practical Engineering Recommendations

| Use Case | Recommended Backbone | Role of Nano Banana 3 |
| :--- | :--- | :--- |
| **Moving-camera 3D reconstruction (SLAM / 3DGS / Mesh)** | **`DA3-L v1.1 (Multi-View)`** + **`MoGe-2`** | Do **not** use as geometry backbone (4.4× higher video error, no poses/intrinsics, 200× slower) |
| **Static-camera tabletop manipulation (HOI / Robotics)** | **`MoGe-2`** + **`Depth Pro`** | Avoid rigid multi-view (`DA3-MV` degrades on dynamic hands); use `MoGe-2` / `Depth Pro` for metric 3D |
| **Thin structures, glass/transparent surfaces, boundary refinement** | **`MoGe-2` low-freq metric base + NB3 standalone high-freq prior** | High-value auxiliary tool: generate standalone (never 2×2 quad) and gamma-calibrate onto metric depth |
| **If running video depth with NB3** | **`MultiRef-10 + Max-Range Keyframe Anchor`** | Pick the frame spanning the **widest min–max physical depth** (not blindly Frame 0) to get `OPW ~0.036` stability without 8-bit near-field saturation |

---

## Repository Structure

```text
.
├── docs/                       # Live GitHub Pages interactive 3D WebGL showcase & dashboard
├── results/
│   └── gt_benchmark_results.json
├── scripts/
│   ├── evaluate_gt_video_bench.py
│   └── run_gt_bench_sota.py
├── README.md
├── README_zh.md
└── LICENSE
```

## License

Code, evaluation scripts, and benchmark results are released under the [MIT License](./LICENSE). DexYCB and TUM RGB-D sample frames are used strictly for academic evaluation under their respective dataset licenses.
