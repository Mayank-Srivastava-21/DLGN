<div align="center">

# Decentralized Latent Graph Navigation (DLGN)
### GPS-Denied Multi-Robot Scene Matching via Graph-Structured Latent Representations

[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-DeepLearning-red)](https://pytorch.org/)
[![ROS2](https://img.shields.io/badge/ROS2-Jazzy-green)](https://docs.ros.org/en/jazzy/)
[![Status](https://img.shields.io/badge/Status-Active-success)](#)
[![License](https://img.shields.io/badge/License-MIT-yellow)](#-license)

**A UAV–UGV multi-robot system that navigates and matches scenes without GPS, by exchanging compact graph-based latent vectors instead of raw images.**

[Overview](#-abstract) • [Method](#-method) • [Setup](#-environment-setup) • [Results](#-results) • [Installation](#-installation) • [Citation](#-citation)

</div>

---

## 📄 Abstract

Multi-robot coordination in GPS-denied environments — disaster zones, underground infrastructure, dense urban canyons — is fundamentally limited by two factors: the absence of a reliable global reference frame, and the heterogeneity of viewpoints across robot platforms (e.g., an aerial top-down view vs. a ground-level forward view). Classical approaches such as SLAM or dead reckoning either accumulate drift over time or depend on continuous, bandwidth-heavy communication.

We propose **Decentralized Latent Graph Navigation (DLGN)**, a framework that reframes cross-robot scene understanding as a problem of *structural* rather than *metric* correspondence. Each robot detects objects in its surroundings, encodes them as a scene graph (objects as nodes, spatial relations as edges), and compresses this graph into a ~5KB latent vector via a Graph Neural Network. Robots exchange only these latent vectors, enabling scene matching and relative localization that is robust to viewpoint change, communication loss, and the absence of a shared coordinate system.

**TL;DR:** Instead of asking *"where am I?"*, each robot asks *"what does this place look like, structurally?"* — and shares only a compact answer.

---

## 🎯 Motivation

Working on multi-robot navigation surfaces a few recurring failure modes:

| Problem | Why it matters |
|---|---|
| **No GPS** | No reliable global position estimate |
| **Communication loss** | Robots cannot continuously share data |
| **Heterogeneous viewpoints** | The same place looks structurally different to a UAV vs. a UGV |

Classical SLAM and dead-reckoning pipelines either drift over long horizons or require sustained, high-bandwidth communication to stay synchronized. DLGN targets both limitations directly by shifting the representation from *where things are* to *what the environment looks like structurally*.

---

## 💡 Core Idea

Each robot independently:

1. Detects objects in its surroundings
2. Converts detections into a **graph structure** (objects → nodes, spatial relations → edges)
3. Encodes the graph into a compact **latent vector (~5KB)** using a GNN encoder
4. Shares only this vector — not raw images or point clouds

**Consequences:**
- Communication payload drops by orders of magnitude
- Scene matching becomes viewpoint-invariant (top-down vs. ground-level)
- The system degrades gracefully under poor or intermittent connectivity

---

## 🧠 Method

```
Image → YOLO → Scene Graph → GNN Encoder → Latent Vector → Cross-Robot Matching
```

- **Nodes** — detected objects
- **Edges** — spatial relationships between objects
- **Encoder** — a Graph Neural Network jointly learns structure and semantics

Rather than comparing raw pixels between UAV and UGV frames, DLGN compares **semantic, structural representations**, which is significantly more robust to viewpoint and appearance changes.

---

## 🏗️ Environment Setup

Built and evaluated in a simulated multi-robot setting.

### 🔧 Stack

| Component | Version |
|---|---|
| ROS2 | Jazzy |
| Gazebo | Harmonic (v8.11.0) |
| PyTorch | with CUDA |
| YOLO | YOLOv11 |
| OpenCV | — |

### ⚙️ Simulation Design

- A custom Gazebo world was designed for evaluation
- Two robots operate in the same environment, independently:
  - **UAV** — downward-facing camera, top-down view, no GPS
  - **UGV** — forward-facing camera, ground-level view, no GPS
- Neither robot has access to a shared coordinate system
- ROS2 handles inter-module communication and simulates real-world degradation (e.g., packet loss)

A verification script checks the full pipeline before experiments run: PyTorch + CUDA, YOLO model loading, OpenCV, ROS2 topics/nodes, and custom modules.

---

## 📸 Environment Preview

<p align="center">
<img width="807" height="456" alt="DLGN simulation environment — UAV top view and UGV ground view" src="https://github.com/user-attachments/assets/6456fbc3-7bc0-4765-b5e8-54f7085cdeba" />
</p>

<p align="center"><em>Simulation environment showing UAV (top view), UGV (ground view), and the shared scene layout used for navigation.</em></p>

---

## 📊 Results

| Metric | DLGN | Notes |
|---|---|---|
| Object detection mAP | **up to 0.94** | YOLOv11 |
| Navigation success rate | **~81%** | — |
| Localization error | **~3.8 m** | after latent-based correction |
| Communication payload | **~5 KB** | vs. ~240 KB for raw images |
| Robustness | **stable at ~75% packet loss** | — |

DLGN outperforms traditional baselines such as ORB-SLAM and direct image matching under these conditions, primarily due to its reduced dependence on continuous, high-fidelity communication.

---

## 🔄 Blackout Recovery

A key property of DLGN is graceful degradation under communication failure:

1. On communication loss, the UGV continues navigating using its own local estimate
2. Once communication resumes, it matches latent vectors against the UAV's most recent scene representation
3. Position is corrected automatically from this match

This makes the system considerably more practical for real-world, intermittent-connectivity deployments than approaches that require continuous synchronization.

---

## ⚠️ Limitations

- Performance is tightly coupled to object detection quality
- Degrades in sparse-object environments (few landmarks → weak graphs)
- Requires labeled data for training the detector and GNN encoder

---

## 🔮 Future Work

- [ ] Validation on physical UAV/UGV hardware (beyond simulation)
- [ ] Extension to multi-UAV / multi-UGV swarms
- [ ] Handling dynamic (non-static) environments
- [ ] Stronger backbones (transformer-based encoders, improved YOLO variants)

---

## 🛠️ Installation

```bash
git clone https://github.com/Mayank-Srivastava-21/DLGN.git
cd DLGN
bash install_dependencies.sh
```

## ▶️ Run

```bash
cd scripts
python run_experiments.py
```

## 📚 Citation

If you use this work, please cite it as:

```bibtex
@misc{dlgn2026,
  title        = {Decentralized Latent Graph Navigation: GPS-Denied Multi-Robot Scene Matching via Graph-Structured Latent Representations},
  author       = {Mayank Srivastava, Pragati Nayak, Rachit Bakshi, Gaurav Kumar Jha},
  year         = {2026},
  howpublished = {\url{https://github.com/Mayank-Srivastava-21/DLGN}},
}
```


## 📝 License

Released under the [MIT License](#).
