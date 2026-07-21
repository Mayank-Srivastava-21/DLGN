# UAV-Centric Decentralized Latent Graph Navigation (DLGN) for Air-Ground Coordination in GPS-Denied Environments

Official repository for the paper **"UAV-Centric Decentralized Latent Graph Navigation for Air-Ground Coordination in GPS-Denied Environments."**

**Authors:** Mayank Srivastava, Pragati Nayak, Rachit Bakshi, Gaurav Kumar Jha
**Affiliation:** Indian Institute of Science Education and Research Bhopal (IISER Bhopal), India
**Contact:** mayanks23@iiserb.ac.in, pragati23@iiserb.ac.in, rachit23@iiserb.ac.in, gaurav23@iiserb.ac.in

---

## Abstract

Collaboration between unmanned aerial vehicles (UAVs) and unmanned ground vehicles (UGVs) in GPS-denied, communication-constrained environments is challenging. Existing approaches either rely on high-bandwidth image transmission, continuous inter-robot communication, or additional sensors. We propose **Decentralized Latent Graph Navigation (DLGN)**, a framework that enables resilient UAV–UGV collaboration using only onboard RGB cameras and low-bandwidth communication. DLGN converts raw visual observations into semantic graphs, where nodes represent detected objects and edges encode spatial relationships, and encodes them into compact latent anchors using a Graph Convolutional Network (GCN) trained with a combined contrastive and semantic loss. A blackout-resilient communication protocol models packet loss as a Bernoulli process, allowing the UGV to perform sparse drift correction whenever an aerial anchor is successfully received, falling back to wheel odometry otherwise. Experiments in a simulated 100 m × 100 m Gazebo environment under 60%–90% packet loss show that DLGN achieves an Absolute Trajectory Error (ATE) of 1.5–4.2 m, a success rate of 76%–92%, and requires only 5 KB per transmission — outperforming dead reckoning, ORB-SLAM3, and image-based matching across all metrics while reducing computational cost by up to 37.4%.

**Keywords:** UAV–UGV coordination · GPS-denied navigation · semantic graphs · graph convolutional networks · contrastive learning · communication-constrained systems

---

## Key Contributions

1. **Semantic Graph Abstraction** — Converts raw RGB observations into object-level semantic graphs that are robust to viewpoint, scale, and partial observability, overcoming the limits of geometry-only methods.
2. **GCN-Based Latent Anchor Compression** — Encodes semantic graphs into compact, cross-view-consistent latent vectors, with contrastive learning aligning embeddings of the same location across viewpoints.
3. **Blackout-Resilient Communication Protocol** — Models aerial-to-ground communication as a Bernoulli packet-loss process and performs bounded, sparse drift correction on the UGV whenever an anchor is received.

---

## Method Overview

- **Object Detection:** YOLOv11n is trained on a self-collected dataset (902 images; 70/15/15 train/val/test split) and deployed on both UAV and UGV, achieving mAP50 = 0.98, mAP50-95 = 0.95, recall = 0.94, precision = 0.98.
- **Graph Construction:** Each detection becomes a node (one-hot semantic class + confidence score); edges use k-nearest neighbors (k=3) encoding Euclidean distance and relative bearing angle. Graphs are generated at 2 Hz.
- **GCN Encoder:** Learns an embedding function mapping semantic graphs to latent vectors, with a permutation-invariant global mean-pooling readout producing the final semantic anchor.
- **Loss Function:** `L = L_contrastive + λ · L_semantic`
  - `L_contrastive` separates matching/non-matching location embeddings via a margin-based contrastive loss.
  - `L_semantic` penalizes mismatched embeddings of nodes sharing the same class label across UAV/UGV views, enforcing viewpoint-invariant representations.
- **Blackout Protocol:** Each UAV→UGV message is received with probability `P_receive = 1 − p_loss`, `p_loss ∈ {0.6, 0.7, 0.8, 0.9}`. On receipt, the UGV relocalizes via nearest-neighbor search over candidate pose hypotheses and applies a **bounded** pose correction (clipped to `Δ_max`) to the dead-reckoning estimate.

---

## Repository Structure

```
DLGN/
├── communication/
│   ├── comm_manager.py
│   └── relocalizer.py
├── disaster_world/
│   ├── launch/
│   ├── worlds/
│   ├── CMakeLists.txt
│   └── package.xml
├── dlg_network/
│   └── model.py
├── models/
│   └── yolo11n.pt
├── perception/
│   ├── detector.py
│   └── graph_builder.py
├── scripts/
│   ├── ablation_study.py
│   ├── batch_experiment.py
│   ├── generate_paper_figures.py
│   ├── high_scale_experiment.py
│   ├── offline_experiment.py
│   ├── parallel_ablation_study.py
│   ├── plot_comparison.py
│   ├── plot_comprehensive_results.py
│   ├── plot_highscale_results.py
│   ├── plot_results.py
│   ├── run_2000s_experiment.py
│   └── run_experiment.py
├── README.md
├── details.txt
├── install_dependencies.sh
├── minimal_test.py
├── test_environment.py
└── yolo11n.pt
```

### File-by-file description

| Path | What it does |
|---|---|
| `communication/comm_manager.py` | Implements the blackout-resilient communication link (Section 4). Models each UAV→UGV transmission as a Bernoulli trial with `P_receive = 1 − p_loss`, and handles packaging/sending the compact latent anchor `z_UAV`. |
| `communication/relocalizer.py` | Runs on the UGV side. Generates candidate semantic graphs `G_UGV(y)` over a sliding spatial window, encodes them, finds the best pose hypothesis `ŷ = argmin‖z_UGV(y) − z_UAV‖`, computes the correction `Δ = ŷ − y_dead_reckoning`, and applies the **bounded** update (clipped to `Δ_max`). |
| `disaster_world/launch/` | ROS 2 launch files that spawn the UAV (Iris) and UGV (Husky), start Gazebo, and bring up the perception/communication nodes for a trial. |
| `disaster_world/worlds/` | Gazebo world definition files (`.sdf`/`.world`) for the two simulated 100 m × 100 m test arenas — **Environment A** and **Environment B** (see table below). |
| `disaster_world/CMakeLists.txt` | Build configuration for the `disaster_world` ROS 2/colcon package. |
| `disaster_world/package.xml` | ROS 2 package manifest — declares dependencies (Gazebo, ROS 2 packages) and package metadata. |
| `dlg_network/model.py` | Core DLGN network: the GCN encoder `f(·)` (message-passing update rule + permutation-invariant readout), and the combined loss `L = L_contrastive + λ·L_semantic` used to train cross-view-consistent latent anchors. |
| `models/yolo11n.pt` | Trained YOLOv11n object-detector weights (mAP50 = 0.98, mAP50-95 = 0.95, recall = 0.94, precision = 0.98) deployed identically on both UAV and UGV. |
| `perception/detector.py` | Runs YOLOv11n inference on onboard RGB frames; filters detections below 0.5 confidence or smaller than 20×20 px. |
| `perception/graph_builder.py` | Converts YOLO detections into the semantic graph: builds nodes (one-hot class + confidence) and k-NN (k=3) edges encoding Euclidean distance and relative bearing, regenerated at 2 Hz. |
| `scripts/run_experiment.py` | Main entry point — runs a single end-to-end DLGN mission trial (detection → graph → GCN → comms → relocalization) in Gazebo. |
| `scripts/run_2000s_experiment.py` | Runs a single long-duration (~2000 s) mission trial, useful for stress-testing drift/recovery over extended runs. |
| `scripts/batch_experiment.py` | Automates running many trials across all packet-loss conditions (60/70/80/90%) for statistical evaluation (mean ± std over 50 trials). |
| `scripts/high_scale_experiment.py` | Runs experiments at a larger/more demanding scale (e.g., bigger map, more objects) to test scalability. |
| `scripts/offline_experiment.py` | Replays/evaluates the pipeline on pre-recorded data rather than a live Gazebo session — used for faster iteration. |
| `scripts/ablation_study.py` | Runs the ablation experiments from Section 6.2: bounded vs. unbounded pose correction, and full loss vs. contrastive-only loss. |
| `scripts/parallel_ablation_study.py` | Parallelized (multi-process) version of `ablation_study.py` for running many ablation conditions faster. |
| `scripts/plot_results.py` | General-purpose plotting utility for core metrics (ATE, success rate, recovery time) vs. packet-loss rate. |
| `scripts/plot_comparison.py` | Generates the DLGN-vs-baseline comparison plots (dead reckoning, ORB-SLAM3, image matching). |
| `scripts/plot_comprehensive_results.py` | Produces the combined/aggregate results figures spanning both environments (e.g., Figs. 6–7 in the paper). |
| `scripts/plot_highscale_results.py` | Plots results produced by `high_scale_experiment.py`. |
| `scripts/generate_paper_figures.py` | Regenerates all figures used in the paper (Figs. 1–8) from saved experiment logs. |
| `details.txt` | Supplementary notes on the project/experiment configuration. |
| `install_dependencies.sh` | Shell script to install required dependencies (ROS 2, Gazebo Harmonic, Python packages such as PyTorch/PyTorch-Geometric, Ultralytics YOLO, etc.). |
| `test_environment.py` | Sanity-checks that the simulation environment (ROS 2 + Gazebo + world files) is correctly installed and launchable. |
| `minimal_test.py` | Lightweight smoke test that runs a minimal version of the pipeline to confirm the codebase imports and executes correctly. |
| `yolo11n.pt` (root copy) | Same YOLOv11n weights as `models/yolo11n.pt`, kept at the repo root for convenience/backward-compatible script paths. |

> Note: `__pycache__/` folders under `communication/`, `perception/`, and `dlg_network/` are auto-generated Python bytecode caches — not source files, and safe to delete/ignore (add to `.gitignore`).

---

## Tested Environments

The paper evaluates DLGN in two structurally distinct Gazebo simulation worlds, both defined under `disaster_world/worlds/`:

| Environment | Description | Robots | Packet Loss Rates | Role in Paper |
|---|---|---|---|---|
| **Environment A** (Env-A) | 100 m × 100 m primary test arena — the main environment used for the core results (Figs. 1, 2, 3). | UAV: Iris (downward RGB cam, 10 m altitude) · UGV: Husky (forward RGB cam) | 60%, 70%, 80%, 90% | Primary benchmark: ATE 1.5–4.2 m, success rate 92%→76%, recovery time 1.8–5.8 s |
| **Environment B** (Env-B) | 100 m × 100 m secondary arena with a **different building layout, obstacle density, and sandy ground texture** — used to test generalization without retraining (Fig. 4–5, Section 6.1). | Same UAV/UGV setup | 60%, 70%, 80%, 90% | Generalization check: ATE 1.7–4.8 m, success rate degrading similarly (92%→91% at 60%, 76%→73% at 90%) |

Both environments share the same simulator/version (Gazebo Harmonic v8.11.0 + ROS 2 Jazzy), robot models, sensor configuration (RGB-only, no LiDAR/GPS), and evaluation protocol (50 trials/condition, mean ± std, paired t-tests at p < 0.05) — isolating environment structure as the only variable between them.

---

## Experimental Setup

- **Simulator:** Gazebo Harmonic v8.11.0 + ROS 2 (Jazzy)
- **Environment:** 100 m × 100 m (two distinct scenes: Env-A and Env-B, differing in building layout, obstacle density, and ground texture)
- **Platforms:** UAV — Iris (downward-facing RGB camera, 10 m altitude); UGV — Husky (forward-facing RGB camera)
- **Baselines:** Dead Reckoning, ORB-SLAM3, Image-based Matching
- **Metrics:** Absolute Trajectory Error (ATE), Recovery Time, Success Rate (goal reached within 2 m tolerance), Bandwidth Usage
- **Trials:** 50 independent trials per condition; results reported as mean ± standard deviation with paired t-tests (p < 0.05)

---

## Headline Results

| Metric | DLGN (Ours) | ORB-SLAM3 | Image Matching | Dead Reckoning |
|---|---|---|---|---|
| ATE (m, across 60–90% loss) | **1.5 – 4.2** | up to ~19 | up to ~14 | ~18 (flat, unbounded drift) |
| Success Rate (%) | **92 → 76** | 65 → 38 | 78 → 48 | ~33 → ~28 |
| Bandwidth per transmission | **5 KB** | — | 12 KB (semantic map) / 240 KB (raw images) | — |
| Processing time (ms/frame) | **28.3 ± 3.1** | 45.2 ± 5.2 | 38.5 ± 4.8 | 2.5 |
| Recovery Time (s, 60% → 90% loss) | **1.8 → 5.8** | higher, more variance | higher, more variance | N/A |

DLGN reduces computation by **37.4%** vs. ORB-SLAM3 and **26.5%** vs. Image Matching, while using roughly **48× less bandwidth** than raw image transmission.

### Generalization (Environment B)
DLGN's advantage holds in a second, structurally different environment without retraining: ATE rises only slightly (1.5–4.2 m → 1.7–4.8 m), and success rate remains ~30 percentage points above ORB-SLAM3 and above Image Matching in both scenes — indicating that robustness stems from semantic graph abstraction rather than scene-specific features.

### Ablations
- **Bounded vs. unbounded pose correction:** At high packet loss (90%), unbounded correction reaches ~10.1 m ATE vs. ~4.9 m for the bounded variant — clipping is critical for stability under severe blackout.
- **Semantic loss:** Removing `L_semantic` (contrastive-only) increases ATE and decreases success rate at every packet-loss level, with the gap widening as loss increases — confirming semantic alignment (not contrastive separation alone) is key to cross-view embedding consistency.

---

## Limitations

- Evaluated only in **static** environments (no dynamic obstacles or moving landmarks).
- The blackout model assumes **i.i.d. Bernoulli** packet loss, not the bursty/correlated loss of real wireless channels (e.g., a Gilbert–Elliott model would be more realistic).
- Evaluation restricted to a **single UAV–UGV pair**; no multi-robot coordination tested.
- Simulation-only (Gazebo); no physical hardware deployment.

## Future Work

- Extend to dynamic environments with moving obstacles and non-stationary landmarks.
- Validate on physical UAV–UGV platforms.
- Explore multi-UGV coordination under the same communication constraints.
- Model bursty/correlated (non-i.i.d.) packet loss.

---

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{srivastava2026dlgn,
  title     = {UAV-Centric Decentralized Latent Graph Navigation for Air-Ground Coordination in GPS-Denied Environments},
  author    = {Srivastava, Mayank and Nayak, Pragati and Bakshi, Rachit and Jha, Gaurav Kumar},
  booktitle = {Proceedings of [Conference/Venue Name]},
  year      = {2026}
}
```

---

## Acknowledgements

This work was conducted at the Indian Institute of Science Education and Research Bhopal (IISER Bhopal), Department of Data Science and Engineering, and Department of Electrical Engineering and Computer Science.

## License

Add your preferred license here (e.g., MIT, Apache 2.0) before public release.
