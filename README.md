# ActionGuard AI — Real-Time Human Action Recognition & Fall Alert System

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)
![YOLOv8-Pose](https://img.shields.io/badge/YOLOv8--Pose-8.3.40-00FFFF?logo=yolo&logoColor=black)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.32_CPU-005CED?logo=onnx&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40.1-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

🌐 English | [Vietnamese](README.vi.md)

An end-to-end 8-class human action recognition and 3-tier fall safety monitoring system (`Walk`, `Eat`, `Drink`, `Sit_Down`, `Stand_Up`, `Lying`, `Crouching`, `Fall`) powered by **YOLOv8n-pose** (`17` COCO keypoints) and a **Dual-Specialist Spatial-Temporal Graph Convolutional Network (`ST-GCN v4`)**, achieving **81.63% video-level accuracy** (`0.8062` Macro-F1, **0.80% RED false alarm rate**) across 147 held-out test clips and **77.53% video-level accuracy** (**84.62% fall clip recall**, **0.00% RED false alarm rate**) on 89 completely unseen-subject sealed clips. Designed for real-time CPU deployment (`10.8–12.9 FPS` via dynamic **ONNX Runtime**) through an interactive **Streamlit** monitoring console with multi-stage temporal stabilization, upper-ROI object context disambiguation, latched safety alerts, and automated QA verification.

## 📋 Table of Contents

- [✨ Key Features](#-key-features)
- [🧠 Model Architecture and Benchmarks](#-model-architecture-and-benchmarks)
- [💻 System Requirements](#-system-requirements)
- [🚀 Installation](#-installation)
- [⚡ CPU Acceleration (ONNX Runtime)](#-cpu-acceleration-onnx-runtime)
- [📦 Model Weights and Dataset](#-model-weights-and-dataset)
- [📖 Usage](#-usage)
- [🧪 Quality Assurance](#-quality-assurance)
- [📁 Project Structure](#-project-structure)
- [🔧 Troubleshooting](#-troubleshooting)
- [🤝 Contributing](#-contributing)
- [📝 License](#-license)
- [📧 Contact](#-contact)
- [🌟 Acknowledgments](#-acknowledgments)

## ✨ Key Features

- **8-Class Activity & Fall Safety Monitoring**: Classifies `Walk`, `Eat`, `Drink`, `Sit_Down`, `Stand_Up` (`GREEN` + stationary `Idle`), `Lying` and `Crouching` (`YELLOW`), and `Fall` (`RED`) in real time from continuous video streams.
- **Dual-Specialist ST-GCN v4 Fusion**: Combines two complementary graph networks — `ST-GCN v4-C` (Lower-Body Kinematics) and `ST-GCN v4-B` (Wrist-to-Head Features) — using per-class weighted fusion and a **Max Fall Safety Gate**, alongside selectable `LSTM` (`ActionLSTM`) and `Ensemble (ST-GCN + LSTM)` modes.
- **Multi-Stage Stabilization & Context Filtering**: Integrates hysteresis subject pose tracking (`0.50 -> 0.30`), hip-centered torso-length normalization with Virtual Hip fallback (`conf=0.25`), lower-body occlusion blending (`40% ST-GCN + 60% LSTM`), conditional upper-ROI `YOLOv8n` object context (`Eat` vs. `Drink`), a physical Seated-vs-Lying guard, and Fast-Attack Fall passthrough (`>= 0.70`).
- **Latched 3-Tier Alert State Machine (`GREEN` / `YELLOW` / `RED`)**: Triggers `YELLOW` after 3 consecutive warning frames (`>= 0.50`), triggers `RED` after 3 consecutive critical frames (`>= 0.75`) or a single high-confidence spike (`>= 0.90`), and holds `RED` until operator acknowledgment (`Acknowledge RED Alert`) followed by 5 consecutive normal recovery frames.
- **Interactive Streamlit Console & CPU-Ready Execution**: Provides live HUD skeleton overlay, safety banner, probability bars, and CSV incident export (`logs/events.csv`), accelerated `1.34x–1.86x` on CPU-only laptops via dynamic FP32 **ONNX Runtime** with decoupled display/inference scheduling.
- **Automated QA & Headless Benchmark Suite**: Ships with 30 unit, equivalence, boundary, and integration tests (`tests/test_pipeline_units.py`) and a headless CLI latency/accuracy profiler (`scripts/cli_pipeline_test.py`).

## 🧠 Model Architecture and Benchmarks

### Inference Pipeline Summary

- **Stage 1 — Pose Extraction & Tracking**: Frames are timestamp-resampled to `10 FPS` and fed to `YOLOv8n-pose` (`imgsz=640`) with `SubjectPoseTracker` hysteresis locking (`CONF_THRESHOLD = 0.50`, `TRACK_CONF_THRESHOLD = 0.30`), hip-centered torso normalization (`17` COCO keypoints × `(x_norm, y_norm, conf)`), and Virtual Hip fallback (`conf=0.25`) for upper-body-only views into a `16`-frame (`1.6 s`) sliding window (`SequenceBuffer`).
- **Stage 2 — Dual-Specialist ST-GCN v4 & Baseline LSTM**:
  - **`ST-GCN v4 Dual-Specialist` (`280,999 × 2` trainable parameters)**: Each branch builds an `11`-channel per-joint kinematic representation (`9` shared channels for coordinates, anatomical bone vectors/lengths, and temporal velocity/speed + `2` specialist channels) across 4 residual ST-GCN blocks (`64 -> 64 -> 128 -> 128`) with a `3 × 17 × 17` partitioned + adaptive graph adjacency, multi-scale temporal convolutions (`k=3`, `k=5`), and a `416 -> 8` Hybrid Temporal Pyramid + geometric branch head.
  - **`ActionLSTM` (`582,664` trainable parameters, `1.402 ms` CPU)**: Lightweight 2-layer bidirectional LSTM selectable standalone or as an occlusion fallback (`40% ST-GCN + 60% LSTM`).
  - **Dataset V4 Curation**: Trained on `5,197` temporally cleaned training windows where all `189/189` `Fall` clips were boundary-verified via `fall_timestamps.csv`, pruning pre-fall upright frames and harvesting motionless post-fall floor windows into `Lying`.
- **Stage 2B & Stage 3 — Context, Stabilization & Alert FSM**: Runs conditional upper-ROI `YOLOv8n` (`imgsz=320`) on `Eat`/`Drink` candidates when `Fall < 0.40`, applies Exponential Moving Average smoothing + Idle/Seated-vs-Lying guards, and updates `AlertStateMachine`.

### Held-Out Test Set Benchmarks

Evaluated across `ALL_TEST` (`147` independent clips / `906` pure windows) and `SEALED_GROUP_TEST` (`89` clips / `645` pure windows across 3 completely unseen performer/recording groups: `avi:P002`, `avi:P045`, `mp4:S0`):

| Model | `ALL_TEST` Video Acc (`147c`) | `ALL_TEST` Macro-F1 | `ALL_TEST` Window Acc (`906w`) | `ALL_TEST` RED FPR (`125c`) | `SEALED` Video Acc (`89c`) | `SEALED` Macro-F1 | `SEALED` Window Acc (`645w`) | `SEALED` Fall Recall (`13c`) | `SEALED` RED FPR (`76c`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ActionLSTM` (Baseline) | — | — | `46.03%` | — | `32.58%` | `0.3548` | `28.99%` | `61.54%` (`8/13`) | `21.05%` (`16/76`) |
| `ST-GCN v3.1-C` (Single) | `72.79%` | `0.7254` | `61.81%` | `3.20%` (`4/125`) | `70.79%` | `0.5994` | `57.21%` | `84.62%` (`11/13`) | `11.84%` (`9/76`) |
| `ST-GCN v4-C` (Lower-Body) | `75.51%` | `0.7518` | `64.24%` | `1.60%` (`2/125`) | `76.40%` | `0.7138` | `65.12%` | `84.62%` (`11/13`) | `2.63%` (`2/76`) |
| `ST-GCN v4-B` (Wrist-Head) | `77.55%` | `0.7655` | `72.85%` | `1.60%` (`2/125`) | **`77.53%`** | **`0.7613`** | **`70.70%`** | `84.62%` (`11/13`) | **`0.00%` (`0/76`)** |
| **`ST-GCN v4 Dual-Specialist` (Default)** | **`81.63%`** | **`0.8062`** | **`74.06%`** | **`0.80%` (`1/125`)** | **`77.53%`** | `0.7495` | `70.39%` | **`84.62%` (`11/13`)** | **`0.00%` (`0/76`)** |

#### Sealed Group (`n = 89`) Key Class Gains (`v3.1-C` vs. `v4 Dual-Specialist`)

| Metric (`SEALED_GROUP_TEST`) | `ST-GCN v3.1-C` | `ST-GCN v4 Dual-Specialist` | Delta |
| :--- | :---: | :---: | :---: |
| Video-Level `Lying` F1-Score | `0.0000` | **`0.6667`** | `+0.6667` |
| Video-Level `Fall` F1-Score | `0.5517` | **`0.6429`** | `+0.0912` |
| 10-FPS RED False Positive Rate (`FP/76`) | `11.84%` (`9/76`) | **`0.00%` (`0/76`)** | `-11.84 pp` (Zero false alarms) |
| 10-FPS Fall Clip Recall (Rule 1, `TP/13`) | `84.62%` (`11/13`) | **`84.62%` (`11/13`)** | Maintained |

For full confusion matrices, ablation studies, and methodology notes, see [STGCN_MODEL_CARD.md](models/STGCN_MODEL_CARD.md), [LSTM_MODEL_CARD.md](models/LSTM_MODEL_CARD.md), [ACTION_MODEL_CARD_COMPARISON.md](models/ACTION_MODEL_CARD_COMPARISON.md), and [YOLO_POSE_NOTE.md](models/YOLO_POSE_NOTE.md).

## 💻 System Requirements

- **Python**: `3.11+`
- **Package Manager**: `pip`
- **Hardware**: Runs on standard **CPU-only** laptops (benchmarked on Intel Core i5-10300H `4C/8T`; CUDA GPU is optional and automatically utilized by PyTorch if available)

## 🚀 Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/Hieu-Techie/ActionGuard_AI.git
   cd ActionGuard_AI
   ```

2. **Create and activate a virtual environment**

   ```powershell
   # Create virtual environment
   python -m venv .venv

   # Activate on Windows (PowerShell)
   .\.venv\Scripts\Activate.ps1
   ```

   ```bash
   # Activate on Linux / macOS (Bash)
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

## ⚡ CPU Acceleration (ONNX Runtime)

ActionGuard AI runs out of the box using PyTorch `.pt` YOLO weights, and optionally supports **dynamic FP32 ONNX Runtime** acceleration (`1.34×–1.86×` faster Stage-1 pose inference on CPU with identical predicted action labels and probabilities).

1. **Install ONNX export and runtime packages**

   ```bash
   pip install onnx==1.16.1 onnxruntime
   ```

2. **Export local `.onnx` models from the included `.pt` checkpoints**

   ```bash
   python scripts/export_onnx.py
   ```

   This creates `models/yolo_pose_pretrained.onnx` (`~12.6 MB`) and `models/yolo_obj_pretrained.onnx` (`~12.1 MB`) with dynamic spatial shapes (`dynamic=True`). At startup, `src/utils/skeleton_utils.py` automatically detects these `.onnx` files and configures `onnxruntime.CPUExecutionProvider` (`ORT_ENABLE_ALL`, physical CPU core thread count), falling back transparently to `.pt` if `.onnx` files or `onnxruntime` are absent.

## 📦 Model Weights and Dataset

### Pre-trained Weights (Included in Repository)

All runtime model checkpoints are compact (`~17.3 MB` combined) and tracked directly in `models/` so the web application and QA tests run immediately after cloning:

| File | Role | Architecture / Size |
| :--- | :--- | :--- |
| `models/action_stgcn.pth` | Primary Stage-2 action classifier (`v4-C` Lower-Body) | `280,999` params (`1.12 MB`) |
| `models/action_stgcn_v4_b.pth` | Dual-Specialist partner (`v4-B` Wrist-to-Head) | `280,999` params (`1.12 MB`) |
| `models/stgcn_adjacency.npy` | COCO-17 3-subset partitioned spatial graph matrix | `(3, 17, 17)` (`< 0.01 MB`) |
| `models/action_lstm.pth` | Baseline & lower-body occlusion fallback classifier | `582,664` params (`2.23 MB`) |
| `models/yolo_pose_pretrained.pt` | Stage-1 17-keypoint human pose detector (`YOLOv8n-pose`) | `6.52 MB` |
| `models/yolo_obj_pretrained.pt` | Stage-2B upper-ROI object context detector (`YOLOv8n`) | `6.25 MB` |

### Dataset Layout (Required Only for Retraining)

Raw video clips and extracted `.npy` skeleton tensors are excluded from Git tracking due to file size. To extract skeletons and rebuild/retrain Dataset V4 locally, place your videos under `data/raw_videos/` using this directory structure:

```text
data/
├── raw_videos/
│   └── {Walk, Eat, Drink, Fall, Lying, Sit_Down, Stand_Up, Crouching}/
└── skeleton_dataset/
    ├── fall_timestamps.csv             # Frame-accurate fall interval annotations
    ├── per_frame/                      # Extracted (T, 17, 3) normalized skeletons
    ├── windowed/                       # X_train_v4.npy, X_val.npy, X_test.npy, split_manifest.json
    └── sealed/                         # X_sealed.npy, y_sealed.npy (unseen-subject test groups)
```

Then run extraction, Dataset V4 curation, and training:

```bash
python scripts/run_extraction.py
python scripts/build_dataset_v4.py
python scripts/train_stgcn_v4.py
```

## 📖 Usage

### Interactive Streamlit Web Application

1. Start the Streamlit server from the project root:

   ```bash
   streamlit run src/app.py
   ```

2. Open your browser at `http://localhost:8501`.
3. Upload a video clip (`.mp4`, `.avi`, `.mov`, or `.mkv`) using the sidebar uploader.
4. Choose the action model (`ST-GCN` default Dual-Specialist, `LSTM`, or `Ensemble (ST-GCN + LSTM)`), adjust processing speed (`Real-time sync` or `Fast`), and click **Start / Run**.
5. Monitor the live annotated video HUD, probability breakdown, `GREEN` / `YELLOW` / `RED` safety banner, use **Acknowledge RED Alert** to clear latched fall alerts once safe, and inspect or export `logs/events.csv`.

### Headless CLI Pipeline & Latency Profiler

Run the end-to-end pipeline without Streamlit to inspect per-tick predictions, alert transitions, and stage-by-stage CPU latency:

```bash
python scripts/cli_pipeline_test.py --video path/to/video.mp4 --model stgcn --maxframes 150
```

## 🧪 Quality Assurance

### Unit, Equivalence, Boundary & Integration Test Suite

Run all **30** automated tests covering coordinate normalization, Virtual Hip fallback, sliding-window buffering, ST-GCN Dual-Specialist / LSTM inference parity, stabilizer physical guards, `YOLO` upper-ROI context logic, `AlertStateMachine` latch/recovery transitions, CSV incident logging, and temporal fall-boundary helpers:

```bash
python tests/test_pipeline_units.py
```

Expected final output:
```text
ALL 30 UNIT, EQUIVALENCE, BOUNDARY & INTEGRATION TESTS PASSED
```

### Runtime CPU Latency Check

When dynamic ONNX weights are exported (`scripts/export_onnx.py`), steady-state end-to-end headless throughput on Intel Core i5-10300H (`CPU`, `imgsz=640`) measures **`77.2–92.4 ms/tick` (`10.8–12.9 FPS`)**, representing a **`1.34×–1.86×` speedup** over PyTorch `.pt` inference (`123.5–143.7 ms/tick`) with 100% identical alert transitions and predicted action classes.

## 📁 Project Structure

```text
.
├── .gitignore                          # Git ignore rules for local data, logs, caches, and docs
├── LICENSE                             # MIT License
├── README.md                           # English documentation (primary)
├── README.vi.md                        # Vietnamese documentation
├── requirements.txt                    # Python dependencies
├── models/
│   ├── ACTION_MODEL_CARD_COMPARISON.md # Cross-model benchmark comparison
│   ├── LSTM_MODEL_CARD.md              # ActionLSTM baseline documentation
│   ├── STGCN_MODEL_CARD.md             # ST-GCN v4 Dual-Specialist & v3.1-C model card
│   ├── YOLO_POSE_NOTE.md               # Stage-1 YOLOv8n-pose keypoint notes
│   ├── action_lstm.pth                 # Baseline Bi-LSTM weights (582,664 params)
│   ├── action_stgcn.pth                # Primary ST-GCN v4-C Lower-Body weights
│   ├── action_stgcn_v4_b.pth           # ST-GCN v4-B Wrist-to-Head specialist weights
│   ├── stgcn_adjacency.npy             # COCO-17 spatial graph adjacency matrix
│   ├── yolo_obj_pretrained.pt          # Stage-2B YOLOv8n hand-object context weights
│   └── yolo_pose_pretrained.pt         # Stage-1 YOLOv8n-pose keypoint detector weights
├── notebooks/
│   ├── 01_data_preparation.ipynb       # Exploratory dataset preparation notebook
│   ├── 02_action_model_training_lstm.ipynb   # ActionLSTM training notebook
│   └── 03_action_model_training_stgcn.ipynb  # ActionSTGCN training notebook
├── scripts/
│   ├── annotate_fall_timestamps.py     # Keypoint-based fall interval estimation helper
│   ├── build_dataset_v4.py             # Temporally cleaned Dataset V4 builder
│   ├── cli_pipeline_test.py            # Headless end-to-end CLI test & latency profiler
│   ├── export_onnx.py                  # Dynamic FP32 ONNX export utility for CPU speedup
│   ├── run_extraction.py               # Leak-free clip extraction & split pipeline
│   └── train_stgcn_v4.py               # Dual-Specialist ST-GCN v4 training & eval script
├── src/
│   ├── app.py                          # Streamlit web application entry point
│   ├── pipeline/
│   │   ├── action_classifier.py        # ActionSTGCN, ActionLSTM & Dual-Specialist fusion
│   │   ├── alert_state.py              # Latched GREEN / YELLOW / RED Finite State Machine
│   │   ├── detector.py                 # Stage-1 YOLO-Pose wrapper & SubjectPoseTracker
│   │   ├── object_context.py           # Conditional upper-ROI YOLOv8n object detector
│   │   ├── sequence_buffer.py          # Fixed 16-frame sliding window buffer
│   │   └── stabilizer.py               # EMA, occlusion fallback & Seated-vs-Lying guards
│   ├── ui/
│   │   ├── overlay.py                  # Live OpenCV HUD skeleton & status rendering
│   │   └── sidebar.py                  # Streamlit controls, threshold & info sidebar
│   └── utils/
│       ├── config.py                   # Paths, thresholds, COCO-17 joints & class mappings
│       ├── logger.py                   # Thread-safe CSV event logger (logs/events.csv)
│       └── skeleton_utils.py           # ONNX/PyTorch loaders, normalization & augmentation
└── tests/
    └── test_pipeline_units.py          # 30 automated unit, equivalence & integration tests
```

## 🔧 Troubleshooting

- **Missing packages or wrong interpreter**: Confirm your `.venv` is activated before running `streamlit run src/app.py` or `python tests/test_pipeline_units.py`.
- **Slow video playback or CPU lag**: Run `python scripts/export_onnx.py` once (after installing `onnxruntime` and `onnx==1.16.1`) to enable `1.34×–1.86×` faster dynamic ONNX CPU inference, or switch the sidebar speed option to `Fast`.
- **Ultralytics configuration directory permissions on Windows**: Both `src/utils/skeleton_utils.py` and `scripts/export_onnx.py` automatically fall back `YOLO_CONFIG_DIR` to the system temporary directory if the default `%APPDATA%` folder is restricted.
- **Incident log file missing**: `logs/events.csv` is generated automatically by `src/utils/logger.py` the first time an alert transition is recorded or the app initializes the event logger.

## 🤝 Contributing

Direct pull requests are currently closed to keep the release branch stable.

You can still contribute by:
- Opening an Issue to report bugs or propose improvements.
- Providing clear reproduction steps, sample logs, and environment details when reporting an issue.
- Following repository updates for future contribution guidelines.

## 📝 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for full details.

## 📧 Contact

For questions, feedback, or bug reports, please open an issue at:
- [GitHub Issues](https://github.com/Hieu-Techie/ActionGuard_AI/issues)

## 🌟 Acknowledgments

- [Spatial Temporal Graph Convolutional Networks (ST-GCN)](https://arxiv.org/abs/1801.07455) — Yan et al., AAAI 2018
- [Ultralytics YOLOv8 Documentation](https://docs.ultralytics.com/)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [ONNX Runtime Documentation](https://onnxruntime.ai/docs/)
- [Streamlit Documentation](https://docs.streamlit.io/)
