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
