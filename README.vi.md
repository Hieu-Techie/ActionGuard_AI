# ActionGuard AI — Hệ Thống Nhận Diện Hành Động & Cảnh Báo Té Ngã Thời Gian Thực

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)
![YOLOv8-Pose](https://img.shields.io/badge/YOLOv8--Pose-8.3.40-00FFFF?logo=yolo&logoColor=black)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.32_CPU-005CED?logo=onnx&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40.1-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

🌐 [Tiếng Anh](README.md) | Tiếng Việt

Hệ thống nhận diện 8 lớp hành động của con người và cảnh báo an toàn 3 cấp độ (`Walk`, `Eat`, `Drink`, `Sit_Down`, `Stand_Up`, `Lying`, `Crouching`, `Fall`) xây dựng từ đầu đến cuối trên **YOLOv8n-pose** (`17` điểm khớp COCO) và kiến trúc **Mạng Tích Chập Đồ Thị Không Gian–Thời Gian Chuyên Biệt Kép (`ST-GCN v4 Dual-Specialist`)**. Mô hình đạt độ chính xác theo video **81.63%** (`Macro-F1 0.8062`, tỷ lệ báo động giả `RED` chỉ **0.80%**) trên 147 video kiểm thử độc lập và **77.53%** (**tỷ lệ phát hiện clip té ngã 84.62%**, **0.00% báo động giả `RED`**) trên 89 video kiểm thử niêm phong của những người thực hiện hoàn toàn chưa từng xuất hiện trong tập huấn luyện. Hệ thống được tối ưu để chạy thời gian thực trên **CPU** (**10.8–12.9 FPS** nhờ **ONNX Runtime** động) kèm giao diện web **Streamlit** trực quan, bộ ổn định đa tầng, ngữ cảnh vật thể vùng thân trên, máy trạng thái cảnh báo có chốt an toàn và bộ kiểm thử QA tự động.

## 📋 Mục lục

- [✨ Tính năng chính](#-tính-năng-chính)
- [🧠 Kiến trúc mô hình và Đánh giá hiệu năng](#-kiến-trúc-mô-hình-và-đánh-giá-hiệu-năng)
- [💻 Yêu cầu hệ thống](#-yêu-cầu-hệ-thống)
- [🚀 Cài đặt](#-cài-đặt)
- [⚡ Tăng tốc CPU (ONNX Runtime)](#-tăng-tốc-cpu-onnx-runtime)
- [📦 Trọng số mô hình và Tập dữ liệu](#-trọng-số-mô-hình-và-tập-dữ-liệu)
- [📖 Hướng dẫn sử dụng](#-hướng-dẫn-sử-dụng)
- [🧪 Đảm bảo chất lượng (QA)](#-đảm-bảo-chất-lượng-qa)
- [📁 Cấu trúc dự án](#-cấu-trúc-dự-án)
- [🔧 Khắc phục sự cố](#-khắc-phục-sự-cố)
- [🤝 Đóng góp](#-đóng-góp)
- [📝 Giấy phép](#-giấy-phép)
- [📧 Liên hệ](#-liên-hệ)
- [🌟 Lời cảm ơn](#-lời-cảm-ơn)

## ✨ Tính năng chính

- **Nhận diện 8 lớp sinh hoạt & cảnh báo té ngã**: Phân loại theo thời gian thực các hành động `Walk`, `Eat`, `Drink`, `Sit_Down`, `Stand_Up` (`GREEN` + trạng thái tĩnh `Idle`), `Lying` và `Crouching` (`YELLOW`), cùng `Fall` (`RED`) từ luồng video liên tục.
- **Kiến trúc ST-GCN v4 Chuyên biệt kép (Dual-Specialist)**: Kết hợp hai mạng đồ thị bổ trợ — `ST-GCN v4-C` (động học chi dưới) và `ST-GCN v4-B` (đặc trưng cổ tay–đầu) — bằng trọng số chuyên biệt theo từng lớp kết hợp **Cổng An toàn Té ngã (`Max Fall Safety Gate`)**, đồng thời hỗ trợ chọn nhanh chế độ `LSTM` (`ActionLSTM`) hoặc `Ensemble (ST-GCN + LSTM)`.
- **Ổn định đa tầng & Phân tích ngữ cảnh vật thể**: Tích hợp theo dõi đối tượng có độ trễ (`0.50 -> 0.30`), chuẩn hóa tọa độ lấy gốc hông theo chiều dài thân kèm **Hông Ảo (`Virtual Hip`, `conf=0.25`)** khi bị che khuất nửa dưới, trộn dự phòng khi khuất chân (`40% ST-GCN + 60% LSTM`), kiểm tra vật thể vùng đầu–tay bằng `YOLOv8n` (`Eat` vs. `Drink`), bộ chắn hình học Ngồi-vs-Nằm, và cơ chế ưu tiên xung `Fall` nhanh (`>= 0.70`).
- **Máy trạng thái cảnh báo 3 cấp độ có chốt an toàn (`GREEN` / `YELLOW` / `RED`)**: Bật `YELLOW` sau 3 khung hình cảnh báo liên tiếp (`>= 0.50`), bật `RED` sau 3 khung hình nguy cấp liên tiếp (`>= 0.75`) hoặc 1 khung hình vượt ngưỡng khẩn cấp tức thì (`>= 0.90`), và giữ trạng thái `RED` cho đến khi người vận hành bấm xác nhận (`Acknowledge RED Alert`) kèm 5 khung hình an toàn liên tiếp.
- **Giao diện Streamlit trực quan & Chạy mượt trên CPU**: Hiển thị khung xương HUD, bảng xác suất, biểu ngữ an toàn 3 cấp và xuất nhật ký sự cố CSV (`logs/events.csv`), đạt tốc độ xử lý nhanh hơn `1.34×–1.86×` trên laptop chỉ có CPU nhờ **ONNX Runtime** FP32 động và cơ chế tách luồng hiển thị/suy luận.
- **Bộ kiểm thử tự động & Đánh giá dòng lệnh (CLI)**: Bao gồm 30 bài kiểm thử đơn vị, tương đương, biên và tích hợp (`tests/test_pipeline_units.py`) cùng công cụ đo độ trễ từng tầng qua CLI (`scripts/cli_pipeline_test.py`).

## 🧠 Kiến trúc mô hình và Đánh giá hiệu năng

### Tóm tắt luồng suy luận

- **Tầng 1 — Trích xuất khung xương & Theo dõi đối tượng**: Video được lấy mẫu lại theo dấu thời gian về chuẩn `10 FPS` và đưa qua `YOLOv8n-pose` (`imgsz=640`) kết hợp `SubjectPoseTracker` (`CONF_THRESHOLD = 0.50`, `TRACK_CONF_THRESHOLD = 0.30`), chuẩn hóa 17 điểm khớp COCO theo tâm hông và chiều dài thân (có cơ chế `Virtual Hip` `conf=0.25` khi chỉ thấy phần thân trên), sau đó tích lũy vào cửa sổ trượt `16` khung hình (`1.6 giây` trong `SequenceBuffer`).
- **Tầng 2 — ST-GCN v4 Chuyên biệt kép & LSTM cơ sở**:
  - **`ST-GCN v4 Dual-Specialist` (`280,999 × 2` tham số huấn luyện)**: Mỗi nhánh xây dựng `11` kênh đặc trưng trên từng khớp (`9` kênh cơ bản gồm tọa độ chuẩn hóa, vectơ/độ dài xương giải phẫu, vận tốc/tốc độ thời gian + `2` kênh chuyên biệt theo nhánh) qua 4 khối ST-GCN dư thừa (`64 -> 64 -> 128 -> 128`) với ma trận kề phân vùng `3 × 17 × 17` + ma trận thích nghi học được, tích chập thời gian đa tỷ lệ (`k=3`, `k=5`) và đầu ra kim tự tháp thời gian + nhánh hình học (`416 -> 8`).
  - **`ActionLSTM` (`582,664` tham số, `1.402 ms` trên CPU)**: Mạng Bi-LSTM 2 tầng gọn nhẹ có thể chọn chạy độc lập hoặc tự động hỗ trợ khi đối tượng bị che khuất chi dưới (`40% ST-GCN + 60% LSTM`).
  - **Làm sạch tập dữ liệu V4**: Huấn luyện trên `5,197` cửa sổ đã làm sạch ranh giới thời gian từ `189/189` video `Fall` được kiểm duyệt thủ công qua `fall_timestamps.csv`, loại bỏ các khung hình đứng bình thường trước khi ngã và chuyển các đoạn nằm bất động sau khi ngã về đúng lớp `Lying`.
- **Tầng 2B & Tầng 3 — Ngữ cảnh vật thể, Bộ ổn định & Máy trạng thái cảnh báo**: Kích hoạt có điều kiện `YOLOv8n` (`imgsz=320`) trên vùng đầu–tay khi `Fall < 0.40` và xuất hiện ứng viên `Eat`/`Drink`, áp dụng làm mượt EMA + bộ chắn `Idle`/Ngồi-vs-Nằm, và cập nhật `AlertStateMachine`.

### Đánh giá trên tập kiểm thử độc lập

Đánh giá trên `ALL_TEST` (`147` clip độc lập / `906` cửa sổ thuần) và `SEALED_GROUP_TEST` (`89` clip / `645` cửa sổ thuần từ 3 nhóm người thực hiện hoàn toàn tách biệt: `avi:P002`, `avi:P045`, `mp4:S0`):

| Mô hình | `ALL_TEST` Độ chính xác Video (`147c`) | `ALL_TEST` Macro-F1 | `ALL_TEST` Độ chính xác Cửa sổ (`906w`) | `ALL_TEST` Báo giả `RED` (`125c`) | `SEALED` Độ chính xác Video (`89c`) | `SEALED` Macro-F1 | `SEALED` Độ chính xác Cửa sổ (`645w`) | `SEALED` Recall Té ngã (`13c`) | `SEALED` Báo giả `RED` (`76c`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ActionLSTM` (Cơ sở) | — | — | `46.03%` | — | `32.58%` | `0.3548` | `28.99%` | `61.54%` (`8/13`) | `21.05%` (`16/76`) |
| `ST-GCN v3.1-C` (Đơn mô hình) | `72.79%` | `0.7254` | `61.81%` | `3.20%` (`4/125`) | `70.79%` | `0.5994` | `57.21%` | `84.62%` (`11/13`) | `11.84%` (`9/76`) |
| `ST-GCN v4-C` (Chi dưới) | `75.51%` | `0.7518` | `64.24%` | `1.60%` (`2/125`) | `76.40%` | `0.7138` | `65.12%` | `84.62%` (`11/13`) | `2.63%` (`2/76`) |
| `ST-GCN v4-B` (Cổ tay–Đầu) | `77.55%` | `0.7655` | `72.85%` | `1.60%` (`2/125`) | **`77.53%`** | **`0.7613`** | **`70.70%`** | `84.62%` (`11/13`) | **`0.00%` (`0/76`)** |
| **`ST-GCN v4 Dual-Specialist` (Mặc định)** | **`81.63%`** | **`0.8062`** | **`74.06%`** | **`0.80%` (`1/125`)** | **`77.53%`** | `0.7495` | `70.39%` | **`84.62%` (`11/13`)** | **`0.00%` (`0/76`)** |

#### Cải thiện nổi bật trên nhóm kiểm thử niêm phong `SEALED_GROUP_TEST` (`n = 89`)

| Chỉ số (`SEALED_GROUP_TEST`) | `ST-GCN v3.1-C` | `ST-GCN v4 Dual-Specialist` | Chênh lệch |
| :--- | :---: | :---: | :---: |
| F1-Score lớp `Lying` (cấp Video) | `0.0000` | **`0.6667`** | `+0.6667` |
| F1-Score lớp `Fall` (cấp Video) | `0.5517` | **`0.6429`** | `+0.0912` |
| Tỷ lệ báo động giả `RED` ở 10 FPS (`FP/76`) | `11.84%` (`9/76`) | **`0.00%` (`0/76`)** | `-11.84 đpt` (Không báo giả) |
| Tỷ lệ nhận diện clip `Fall` ở 10 FPS (Rule 1, `TP/13`) | `84.62%` (`11/13`) | **`84.62%` (`11/13`)** | Giữ nguyên |

Xem chi tiết ma trận nhầm lẫn, thử nghiệm loại bỏ thành phần (ablation) và phương pháp đánh giá tại [STGCN_MODEL_CARD.md](models/STGCN_MODEL_CARD.md), [LSTM_MODEL_CARD.md](models/LSTM_MODEL_CARD.md), [ACTION_MODEL_CARD_COMPARISON.md](models/ACTION_MODEL_CARD_COMPARISON.md) và [YOLO_POSE_NOTE.md](models/YOLO_POSE_NOTE.md).

## 💻 Yêu cầu hệ thống

- **Python**: `3.11+`
- **Trình quản lý gói**: `pip`
- **Phần cứng**: Chạy trực tiếp trên laptop **chỉ có CPU** (đã kiểm thử trên Intel Core i5-10300H `4 nhân / 8 luồng`; nếu có GPU CUDA, PyTorch sẽ tự động tận dụng)

## 🚀 Cài đặt

1. **Sao chép mã nguồn (Clone repository)**

   ```bash
   git clone https://github.com/Hieu-Techie/ActionGuard_AI.git
   cd ActionGuard_AI
   ```

2. **Tạo và kích hoạt môi trường ảo**

   ```powershell
   # Tạo môi trường ảo
   python -m venv .venv

   # Kích hoạt trên Windows (PowerShell)
   .\.venv\Scripts\Activate.ps1
   ```

   ```bash
   # Kích hoạt trên Linux / macOS (Bash)
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Cài đặt các thư viện phụ thuộc**

   ```bash
   pip install -r requirements.txt
   ```

## ⚡ Tăng tốc CPU (ONNX Runtime)

ActionGuard AI có thể chạy ngay bằng trọng số `.pt` của PyTorch, và hỗ trợ thêm chế độ tăng tốc **ONNX Runtime FP32 động** (nhanh hơn `1.34×–1.86×` ở Tầng 1 trên CPU mà vẫn giữ kết quả phân loại và xác suất hoàn toàn giống hệt).

1. **Cài đặt gói xuất và chạy ONNX**

   ```bash
   pip install onnx==1.16.1 onnxruntime
   ```

2. **Xuất tệp `.onnx` cục bộ từ các trọng số `.pt` có sẵn**

   ```bash
   python scripts/export_onnx.py
   ```

   Lệnh này tạo `models/yolo_pose_pretrained.onnx` (`~12.6 MB`) và `models/yolo_obj_pretrained.onnx` (`~12.1 MB`) với kích thước đầu vào động (`dynamic=True`). Khi khởi động, `src/utils/skeleton_utils.py` sẽ tự động phát hiện tệp `.onnx`, cấu hình `onnxruntime.CPUExecutionProvider` (`ORT_ENABLE_ALL`, giới hạn theo số nhân CPU vật lý) và tự động quay về `.pt` nếu thiếu tệp `.onnx` hoặc `onnxruntime`.

## 📦 Trọng số mô hình và Tập dữ liệu

### Trọng số huấn luyện sẵn (Đã kèm trong Repository)

Các tệp trọng số vận hành đều gọn nhẹ (tổng cộng `~17.3 MB`) và đã được theo dõi sẵn trong `models/`, giúp bạn chạy ứng dụng web và bộ kiểm thử QA ngay sau khi clone mà không cần tải rời:

| Tệp | Vai trò | Kiến trúc / Dung lượng |
| :--- | :--- | :--- |
| `models/action_stgcn.pth` | Mô hình chính Tầng 2 (`v4-C` Động học chi dưới) | `280,999` tham số (`1.12 MB`) |
| `models/action_stgcn_v4_b.pth` | Nhánh song hành Chuyên biệt kép (`v4-B` Cổ tay–Đầu) | `280,999` tham số (`1.12 MB`) |
| `models/stgcn_adjacency.npy` | Ma trận kề đồ thị COCO-17 phân tách 3 tập con | `(3, 17, 17)` (`< 0.01 MB`) |
| `models/action_lstm.pth` | Mô hình Bi-LSTM cơ sở & dự phòng khi khuất chi dưới | `582,664` tham số (`2.23 MB`) |
| `models/yolo_pose_pretrained.pt` | Mô hình phát hiện 17 khớp xương Tầng 1 (`YOLOv8n-pose`) | `6.52 MB` |
| `models/yolo_obj_pretrained.pt` | Mô hình nhận diện vật thể vùng đầu–tay Tầng 2B (`YOLOv8n`) | `6.25 MB` |

### Cấu trúc dữ liệu (Chỉ cần khi trích xuất hoặc huấn luyện lại)

Video gốc và các tệp tensor `.npy` không được đưa lên Git để giữ kho mã nhẹ. Nếu muốn trích xuất khung xương và xây dựng/huấn luyện lại Dataset V4 trên máy cá nhân, hãy đặt dữ liệu theo cấu trúc sau:

```text
data/
├── raw_videos/
│   └── {Walk, Eat, Drink, Fall, Lying, Sit_Down, Stand_Up, Crouching}/
└── skeleton_dataset/
    ├── fall_timestamps.csv             # Nhãn mốc thời gian pha ngã chính xác từng khung hình
    ├── per_frame/                      # Khung xương chuẩn hóa (T, 17, 3) theo từng clip
    ├── windowed/                       # X_train_v4.npy, X_val.npy, X_test.npy, split_manifest.json
    └── sealed/                         # X_sealed.npy, y_sealed.npy (nhóm kiểm thử niêm phong)
```

Sau đó chạy tuần tự các bước trích xuất, tạo Dataset V4 và huấn luyện:

```bash
python scripts/run_extraction.py
python scripts/build_dataset_v4.py
python scripts/train_stgcn_v4.py
```

## 📖 Hướng dẫn sử dụng

### Ứng dụng Web tương tác (Streamlit)

1. Khởi chạy máy chủ Streamlit từ thư mục gốc dự án:

   ```bash
   streamlit run src/app.py
   ```

2. Mở trình duyệt tại `http://localhost:8501`.
3. Tải lên video (`.mp4`, `.avi`, `.mov` hoặc `.mkv`) ở thanh điều khiển bên trái.
4. Chọn mô hình hành động (`ST-GCN` mặc định Chuyên biệt kép, `LSTM`, hoặc `Ensemble (ST-GCN + LSTM)`), chọn tốc độ phát (`Real-time sync` hoặc `Fast`), rồi nhấn **Start / Run**.
5. Quan sát khung xương HUD trực tiếp, biểu đồ xác suất và biểu ngữ an toàn `GREEN` / `YELLOW` / `RED`; dùng nút **Acknowledge RED Alert** để gỡ chốt cảnh báo sau khi đã kiểm tra an toàn, và tải xuống nhật ký sự cố `logs/events.csv`.

### Kiểm thử & Đo độ trễ qua dòng lệnh (CLI)

Chạy toàn bộ pipeline không cần Streamlit để kiểm tra nhãn dự đoán từng bước, thời điểm chuyển trạng thái cảnh báo và độ trễ CPU chi tiết của từng tầng:

```bash
python scripts/cli_pipeline_test.py --video path/to/video.mp4 --model stgcn --maxframes 150
```

## 🧪 Đảm bảo chất lượng (QA)

### Bộ kiểm thử Đơn vị, Tương đương, Biên và Tích hợp

Chạy toàn bộ **30** kịch bản kiểm thử tự động bao phủ chuẩn hóa tọa độ, `Virtual Hip`, bộ đệm cửa sổ trượt 16 khung hình, đối chiếu đầu ra `ST-GCN Dual-Specialist` / `LSTM`, bộ lọc vật lý ổn định, ngữ cảnh vật thể `YOLO`, chuyển đổi/chốt trạng thái `AlertStateMachine`, ghi nhật ký CSV và xử lý mốc thời gian pha ngã:

```bash
python tests/test_pipeline_units.py
```

Kết quả mong đợi:
```text
ALL 30 UNIT, EQUIVALENCE, BOUNDARY & INTEGRATION TESTS PASSED
```

### Kiểm tra tốc độ thực thi trên CPU

Sau khi xuất ONNX động (`scripts/export_onnx.py`), thông lượng ổn định toàn pipeline trên Intel Core i5-10300H (`CPU`, `imgsz=640`) đạt **`77.2–92.4 ms/tick` (`10.8–12.9 FPS`)**, nhanh hơn **`1.34×–1.86×`** so với suy luận `.pt` thuần (`123.5–143.7 ms/tick`) và giữ nguyên 100% nhãn hành động cũng như thời điểm kích hoạt cảnh báo.

## 📁 Cấu trúc dự án

```text
.
├── .gitignore                          # Quy tắc loại trừ dữ liệu, nhật ký, cache và tài liệu nội bộ
├── LICENSE                             # Giấy phép MIT
├── README.md                           # Tài liệu tiếng Anh (chính)
├── README.vi.md                        # Tài liệu tiếng Việt
├── requirements.txt                    # Danh sách thư viện Python cần thiết
├── models/
│   ├── ACTION_MODEL_CARD_COMPARISON.md # Báo cáo so sánh hiệu năng giữa các mô hình
│   ├── LSTM_MODEL_CARD.md              # Tài liệu mô hình cơ sở ActionLSTM
│   ├── STGCN_MODEL_CARD.md             # Tài liệu mô hình ST-GCN v4 Dual-Specialist & v3.1-C
│   ├── YOLO_POSE_NOTE.md               # Ghi chú kỹ thuật Tầng 1 YOLOv8n-pose
│   ├── action_lstm.pth                 # Trọng số Bi-LSTM cơ sở (582,664 tham số)
│   ├── action_stgcn.pth                # Trọng số chính ST-GCN v4-C (chi dưới)
│   ├── action_stgcn_v4_b.pth           # Trọng số nhánh ST-GCN v4-B (cổ tay–đầu)
│   ├── stgcn_adjacency.npy             # Ma trận kề đồ thị không gian COCO-17
│   ├── yolo_obj_pretrained.pt          # Trọng số YOLOv8n nhận diện vật thể Tầng 2B
│   └── yolo_pose_pretrained.pt         # Trọng số YOLOv8n-pose phát hiện khớp xương Tầng 1
├── notebooks/
│   ├── 01_data_preparation.ipynb       # Notebook khám phá và chuẩn bị dữ liệu
│   ├── 02_action_model_training_lstm.ipynb   # Notebook huấn luyện ActionLSTM
│   └── 03_action_model_training_stgcn.ipynb  # Notebook huấn luyện ActionSTGCN
├── scripts/
│   ├── annotate_fall_timestamps.py     # Công cụ ước lượng khoảng thời gian ngã từ keypoints
│   ├── build_dataset_v4.py             # Script làm sạch thời gian & tạo Dataset V4
│   ├── cli_pipeline_test.py            # Công cụ kiểm thử toàn pipeline & đo độ trễ qua CLI
│   ├── export_onnx.py                  # Tiện ích xuất mô hình ONNX động tăng tốc CPU
│   ├── run_extraction.py               # Pipeline trích xuất keypoints & chia tập không rò rỉ
│   └── train_stgcn_v4.py               # Script huấn luyện & đánh giá ST-GCN v4 Dual-Specialist
├── src/
│   ├── app.py                          # Điểm khởi chạy ứng dụng web Streamlit
│   ├── pipeline/
│   │   ├── action_classifier.py        # ActionSTGCN, ActionLSTM & hợp nhất Dual-Specialist
│   │   ├── alert_state.py              # Máy trạng thái GREEN / YELLOW / RED có chốt an toàn
│   │   ├── detector.py                 # Bộ bọc YOLO-Pose Tầng 1 & SubjectPoseTracker
│   │   ├── object_context.py           # Bộ dò vật thể YOLOv8n vùng đầu–tay có điều kiện
│   │   ├── sequence_buffer.py          # Bộ đệm cửa sổ trượt cố định 16 khung hình
│   │   └── stabilizer.py               # Bộ lọc EMA, bù khuất chân & chặn Ngồi-vs-Nằm
│   ├── ui/
│   │   ├── overlay.py                  # Vẽ HUD khung xương & trạng thái lên khung hình OpenCV
│   │   └── sidebar.py                  # Thanh điều khiển, ngưỡng và thông tin trên Streamlit
│   └── utils/
│       ├── config.py                   # Đường dẫn, ngưỡng, thứ tự 17 khớp & ánh xạ lớp
│       ├── logger.py                   # Bộ ghi nhật ký CSV an toàn luồng (logs/events.csv)
│       └── skeleton_utils.py           # Bộ nạp ONNX/PyTorch, chuẩn hóa & tăng cường dữ liệu
└── tests/
    └── test_pipeline_units.py          # 30 bài kiểm thử đơn vị, tương đương & tích hợp tự động
```

## 🔧 Khắc phục sự cố

- **Thiếu thư viện hoặc sai môi trường Python**: Đảm bảo bạn đã kích hoạt `.venv` trước khi chạy `streamlit run src/app.py` hoặc `python tests/test_pipeline_units.py`.
- **Video bị chậm hoặc giật trên máy chỉ có CPU**: Hãy cài `onnxruntime` và chạy `python scripts/export_onnx.py` một lần để bật tăng tốc ONNX CPU (`1.34×–1.86×` nhanh hơn), hoặc chuyển chế độ tốc độ trên thanh bên sang `Fast`.
- **Lỗi quyền ghi thư mục cấu hình Ultralytics trên Windows**: Cả `src/utils/skeleton_utils.py` và `scripts/export_onnx.py` đã tự động chuyển `YOLO_CONFIG_DIR` sang thư mục tạm hệ thống nếu `%APPDATA%` bị hạn chế quyền truy cập.
- **Không thấy tệp nhật ký sự cố**: `logs/events.csv` sẽ được `src/utils/logger.py` tự động tạo mới ngay lần đầu ứng dụng khởi tạo bộ ghi hoặc có chuyển đổi cảnh báo.

## 🤝 Đóng góp

Hiện tại kho mã tạm đóng nhận pull request trực tiếp để giữ ổn định nhánh phát hành.

Bạn vẫn có thể đóng góp bằng cách:
- Mở một Issue để báo lỗi hoặc đề xuất cải tiến.
- Cung cấp rõ các bước tái hiện lỗi, nhật ký liên quan và thông tin môi trường khi báo cáo.
- Theo dõi các bản cập nhật tiếp theo để nắm hướng dẫn đóng góp mới.

## 📝 Giấy phép

Dự án được phát hành theo giấy phép MIT. Xem chi tiết tại tệp [LICENSE](LICENSE).

## 📧 Liên hệ

Nếu có câu hỏi, góp ý hoặc cần báo lỗi, vui lòng mở Issue tại:
- [GitHub Issues](https://github.com/Hieu-Techie/ActionGuard_AI/issues)

## 🌟 Lời cảm ơn

- [Spatial Temporal Graph Convolutional Networks (ST-GCN)](https://arxiv.org/abs/1801.07455) — Yan et al., AAAI 2018
- [Tài liệu Ultralytics YOLOv8](https://docs.ultralytics.com/)
- [Tài liệu PyTorch](https://pytorch.org/docs/stable/index.html)
- [Tài liệu ONNX Runtime](https://onnxruntime.ai/docs/)
- [Tài liệu Streamlit](https://docs.streamlit.io/)
