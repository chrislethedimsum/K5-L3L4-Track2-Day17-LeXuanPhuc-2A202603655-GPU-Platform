# Thử thách Bonus · YOLOX-tiny trên Tesla T4 (+6đ)

Tài liệu tái lập đầy đủ phần cài đặt, tối ưu inference và export ONNX Runtime GPU cho **YOLOX-tiny** ([docs/yolox-challenge.md](../../docs/yolox-challenge.md)).  
Script benchmark: [bench_yolox.py](bench_yolox.py) · Kết quả raw: [yolox.json](../../results/bonus/yolox.json).

---

## 1. Môi trường, nguồn tải và phiên bản thực tế (+2đ Setup)

- **Phần cứng & Runtime (Google Colab):**
  - GPU: `NVIDIA Tesla T4` (`15360 MiB`, `sm_75`) · CPU: `2 vCPU` (`x86_64`, `Linux 6.6.159+`)
  - Driver: `580.82.07` · CUDA: `13.0` · cuDNN: `92800`
  - `Python 3.13.16` · `PyTorch 2.14.1+cu130` · `OpenCV 4.14.0` · `onnx 1.23.2` · `onnxruntime-gpu 1.32.0` · `thop 0.1.1`
- **Nguồn tải chính thức (lưu trong `data/yolox/`, không commit vào git):**
  - Source YOLOX: `https://github.com/Megvii-BaseDetection/YOLOX.git` (tag **`0.3.0`**) → `data/yolox/YOLOX`
  - Checkpoint: `https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.pth` (`0.1.1rc0`, ~41 MB) → `data/yolox/yolox_tiny.pth`
  - Ảnh mẫu: `data/yolox/YOLOX/assets/dog.jpg` (cùng tag `0.3.0`)

### Các lỗi thực tế gặp phải & cách xử lý

1. **Tránh `pip install -e .` và `requirements.txt` của YOLOX trên Python 3.13 + PyTorch 2.14:**
   - `requirements.txt` của YOLOX 0.3.0 ép các gói phục vụ training/build cũ (`torch`, `pycocotools`, `onnx==1.8.1`, `onnxruntime==1.8.0`, `protobuf==3.20`...) không tương thích Python `3.13` và sẽ cố build từ source hoặc hạ cấp runtime GPU.
   - **Cách sửa:** Không chạy `pip install -e .` mà thêm trực tiếp `data/yolox/YOLOX` vào `sys.path`, chỉ cài đúng các gói tối thiểu cho inference & ONNX GPU:
     ```bash
     pip install -q loguru tabulate thop onnx onnxruntime-gpu
     ```
2. **Lỗi `ModuleNotFoundError: No module named 'thop'` khi import `ValTransform`:**
   - Dù chỉ chạy inference, `yolox/data/__init__.py` → `data_augment.py` → `yolox/utils/__init__.py` → `yolox/utils/model_utils.py:11` gọi `from thop import profile` ngay ở mức top-level.
   - **Cách sửa:** Cài thêm `thop` (`0.1.1`, pure-Python nhẹ).
3. **`torch.load` thay đổi mặc định trên PyTorch ≥ 2.6 (`weights_only=True`):**
   - Checkpoint `yolox_tiny.pth` phát hành từ `0.1.1rc0` chứa dictionary và metadata cũ nên cần truyền `weights_only=False` khi gọi `torch.load(weights_path, map_location="cpu", weights_only=False)`.
4. **Lỗi `RuntimeError: Input type (torch.FloatTensor) and weight type (torch.HalfTensor) should be the same` khi export ONNX:**
   - Hàm `exp.get_model()` trong YOLOX cache `self.model` trên object `exp`, nên sau khi chạy variant `fp16` và `channels_last`, gọi lại `exp.get_model()` vẫn trả về cùng instance đã đổi sang `HalfTensor`.
   - **Cách sửa:** Khởi tạo `get_exp(None, "yolox-tiny").get_model()` mới cho mỗi cấu hình độc lập.
5. **ONNX exporter mặc định trên PyTorch 2.14 (`dynamo=True`):**
   - Truyền `dynamo=False` (`opset_version=17`) trong `torch.onnx.export` để dùng legacy TorchScript exporter ổn định cho cấu trúc `Focus`/slice và dynamic `batch` axis của YOLOX.

### Lệnh tái lập đầy đủ (chạy tại root repo trên Colab T4)

```bash
pip install -q loguru tabulate thop onnx onnxruntime-gpu
python submission/yolox/bench_yolox.py
```

**Kết quả nhận diện kiểm chứng trên `dog.jpg` (416×416, `conf=0.25, nms=0.45`):**
- `bicycle`: score `0.8874`, bbox `[67.3, 70.6, 303.7, 226.8]`
- `car`: score `0.6990`, bbox `[254.9, 44.0, 372.8, 91.8]`
- `cat`: score `0.5552`, bbox `[71.0, 118.1, 168.0, 292.8]`

---

## 2. Baseline & Tối ưu PyTorch Inference + Vị trí nút thắt (+2đ)

Đo bằng cùng phương pháp với `lab/s1/bench.py`: **10 lần warmup**, **`torch.cuda.synchronize()`** trước và sau mỗi forward, lấy **median** và **p95** trên **50 lượt đo**.

| Cấu hình | Batch | Median (ms) | p95 (ms) | Throughput (img/s) | Speed-up vs `fp32_b1` |
|---|---:|---:|---:|---:|---:|
| `pytorch_fp32_b1` (baseline) | 1 | 10.49 | 12.63 | 95.3 | 1.00× |
| `pytorch_fp32_b16` (+batch) | 16 | 39.80 | 40.16 | 402.1 | 4.22× |
| `pytorch_fp16_b16` (+fp16 Tensor Core) | 16 | 23.78 | 24.01 | 672.7 | 7.06× |
| **`pytorch_fp16_cl_b16`** (+`channels_last` + `cudnn.benchmark`) | **16** | **18.79** | **19.02** | **851.5** | **8.94×** |

### Đo phân rã thời gian đầu-cuối (`batch = 16`, `fp16 + channels_last`) — Nút thắt nằm ở đâu?

| Công đoạn | Thời gian median / 16 ảnh (ms) | Tỷ lệ tổng thời gian | Thiết bị thực thi |
|---|---:|---:|---|
| Tiền xử lý (`ValTransform`: resize + pad + HWC→CHW) | **26.32 ms** | **32.2%** | CPU (2 vCPU) |
| Truyền H2D (`torch.from_numpy(...).to(cuda)`) | 7.81 ms | 9.5% | PCIe |
| GPU forward (`YOLOX-tiny` FP16 `channels_last`) | **17.02 ms** | **20.8%** | GPU Tesla T4 |
| Hậu xử lý & NMS (`postprocess` torchvision/CPU) | **30.71 ms** | **37.5%** | CPU (2 vCPU) |
| **Tổng pipeline đầu-cuối (16 ảnh)** | **81.86 ms** | **100%** | (~195.5 img/s thực tế) |

**Kết luận nút thắt:** Dù GPU forward đã tối ưu xuống còn **`17.02 ms` (chỉ chiếm 20.8%)**, toàn bộ pipeline bị chặn mạnh trên **2 vCPU của Colab** vì `ValTransform` (OpenCV resize/pad tuần tự từng ảnh) + `postprocess` NMS tốn tới **`57.04 ms` (~69.7%)**. Điều này khớp hoàn toàn với câu hỏi gợi ý: GPU chỉ bận ~21% thời gian vì CPU không cung cấp/hậu xử lý kịp.

---

## 3. Export ONNX & Chạy trên ONNX Runtime GPU (+2đ)

- **File ONNX:** `data/yolox/yolox_tiny.onnx` (**20.29 MB**, `opset_version=17`, dynamic batch axis).
- **Provider hoạt động thực tế:** `['CUDAExecutionProvider', 'CPUExecutionProvider']` (ONNX Runtime `1.32.0` chạy trực tiếp trên Tesla T4 qua CUDA 13.0).
- **Độ lệch output so với PyTorch FP32 (trước NMS trên `dog.jpg`):**
  - `max_abs_diff` = **`1.84 × 10⁻³`** (`0.001839`)
  - `mean_abs_diff` = **`2.06 × 10⁻⁶`**
  - **Kết quả detection sau NMS:** khớp **100%** cả 3 object (`bicycle 0.8874`, `car 0.6990`, `cat 0.5552`) tới 4 chữ số thập phân và tọa độ bbox trùng khít (`[67.3, 70.6, 303.7, 226.8]`, `[254.9, 44.0, 372.8, 91.8]`, `[71.0, 118.1, 168.0, 292.8]`).

| Runtime (`FP32`) | Batch | Median (ms) | p95 (ms) | Throughput (img/s) | So với PyTorch FP32 cùng batch |
|---|---:|---:|---:|---:|---:|
| PyTorch FP32 | 1 | 10.49 | 12.63 | 95.3 | 1.00× |
| **ONNX Runtime GPU (`CUDAExecutionProvider`)** | **1** | **5.54** | **10.96** | **180.6** | **1.90× (nhanh hơn gần gấp đôi)** |
| PyTorch FP32 (tensor đã trên GPU) | 16 | 39.80 | 40.16 | 402.1 | 1.00× |
| ONNX Runtime GPU (`sess.run` gồm copy H2D/D2H) | 16 | 49.99 | 51.77 | 320.1 | 0.80× |

**Nhận xét:** Ở **`batch = 1`**, ONNX Runtime GPU (`5.54 ms`) nhanh hơn PyTorch (`10.49 ms`) tới **1.90×** nhờ graph fusion và loại bỏ overhead dispatch Python cho hàng chục layer nhỏ của YOLOX-tiny. Ở `batch = 16`, cách gọi `sess.run` mặc định phải copy 16 ảnh float32 (`16 × 3 × 416 × 416 × 4 ≈ 33.2 MB`) từ NumPy CPU sang GPU mỗi lần gọi trong khi benchmark PyTorch giữ sẵn tensor trên GPU; để tối ưu `batch = 16` trong production cần dùng `ORT IOBinding` kết hợp ONNX FP16/TensorRT.
