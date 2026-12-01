# Tối ưu hóa Pipeline GPU · Section 1

Môi trường đo: **NVIDIA Tesla T4 (15,360 MiB, `sm_75`) · 2 vCPU** ([env.json](../../results/env.json)).  
Bộ dữ liệu: 10,000 ảnh train + 2,000 ảnh test từ `cifar10k.npz` (ảnh gốc 32×32 uint8, resize lên 64×64 cho ResNet-18).

## 1. Đo và chẩn đoán nút thắt trước khi sửa (`baseline`)

- **Số đo baseline** ([bench_baseline.json](../../results/s1/bench_baseline.json)):
  - Train: **760.4 img/s** (13.15 s/epoch, `loss_tail_mean = 1.8674`)
  - Infer (`batch = 16`): **1,732.7 img/s**, p50 **3.91 ms**, p95 **4.24 ms**, cold start **0.28 s**, agreement **1.0000**
- **Profile baseline** ([profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json)):
  - `waiting for data` (median/step): **5.96 ms** (~26.5%)
  - `move + compute` (median/step): **16.52 ms** (~73.5%)
- **Chẩn đoán:**
  1. `BATCH_SIZE = 16` và `INFER_BATCH = 16` quá nhỏ so với 15.3 GB VRAM của T4 → GPU thiếu độ song song, chi phí phóng kernel và sync `.item()` mỗi step chiếm tỷ trọng lớn trong 16.52 ms.
  2. CPU (chỉ có 2 vCPU) đang phải giải nén từng ảnh sang PIL, resize bilinear 64×64, chuyển sang `float32` và normalize trên CPU trong `Dataset.__getitem__`, khiến mỗi step chờ 5.96 ms và đẩy tensor `float32` 64×64 qua PCIe.
  3. Toàn bộ tính toán chạy FP32 NCHW, chưa dùng Tensor Core FP16 trên Turing (`sm_75`).

---

## 2. Nhật ký tối ưu (mỗi lượt chỉ sửa 1 yếu tố)

### Lượt 1 · `workers8` *(thay đổi không giúp ích)*
- **Nút thắt nhắm tới:** thấy `waiting for data = 5.96 ms` ở profile baseline nên thử tăng worker đọc/tiền xử lý song song trên CPU.
- **Thay đổi:** đặt `NUM_WORKERS = 8` (giữ nguyên mọi thứ khác so với `baseline`).
- **Số đo trước → sau** ([bench_workers8.json](../../results/s1/bench_workers8.json)):
  - Train: `760.4 → 778.2 img/s` (**1.02×**, `loss_tail_mean = 1.8803`)
  - Infer: `1,732.7 → 1,496.9 img/s` (**0.86× — chậm hơn baseline**)
  - p95 latency: `4.24 → 9.67 ms` · Cold start: `0.28 → 0.69 s` · Agreement: `1.0000`
- **Giải thích:** Colab chỉ có **2 vCPU**. Việc tạo 8 process DataLoader trên máy 2 core gây tranh chấp CPU, context switch và chi phí serialize/IPC qua pipe lớn hơn cả công việc resize từng ảnh 32×32; kết quả là cold start tăng hơn gấp đôi (`0.69 s`), throughput inference giảm xuống `0.86×` và train hầu như đứng yên. Vì vậy quay lại `NUM_WORKERS = 0`.

### Lượt 2 · `batch`
- **Nút thắt nhắm tới:** GPU T4 bị thiếu việc ở `batch = 16` (16.52 ms `move+compute` chứa nhiều overhead phóng kernel và vòng lặp Python per-batch).
- **Thay đổi:** giữ `NUM_WORKERS = 0`, tăng `BATCH_SIZE = 64` và `INFER_BATCH = 256`.
- **Số đo trước → sau** ([bench_batch.json](../../results/s1/bench_batch.json)):
  - Train: `760.4 → 1,391.1 img/s` (**1.83×**, `loss_tail_mean = 1.6406`)
  - Infer: `1,732.7 → 2,601.5 img/s` (**1.50×**)
  - p95 latency: `4.24 → 22.55 ms` · Cold start: `0.28 s` · Agreement: `1.0000`
- **Giải thích:** Tăng batch size giảm 4× số vòng lặp train và 16× số lần phóng batch inference trên GPU, tăng mức bão hòa SM. Tuy nhiên, mỗi batch inference lớn hơn nên p95 latency mỗi batch tăng lên `22.55 ms` — đồng thời lộ rõ nút thắt CPU PIL resize (`256` ảnh/batch vẫn phải chạy tuần tự trên CPU!).

### Lượt 3 · `gpu_preproc`
- **Nút thắt nhắm tới:** CPU `ParcelImages.__getitem__` phải chạy PIL resize 32×32 → 64×64, `ToTensor()`, `Normalize()` trên 2 vCPU và truyền `float32` 64×64×3 qua PCIe.
- **Thay đổi:** giữ `self.x` dạng tensor `uint8` 32×32×3 trong `ParcelImages`; chuyển `permute`, `/255.0`, `F.interpolate(..., 64x64, bilinear)` và `(x - mean)/std` thành phép toán vector hóa trên GPU trong `train_one_epoch` / `infer_step`.
- **Số đo trước → sau** ([bench_gpu_preproc.json](../../results/s1/bench_gpu_preproc.json)):
  - Train: `1,391.1 → 1,879.3 img/s` (**2.47×** so với baseline, `loss_tail_mean = 1.6289`)
  - Infer: `2,601.5 → 9,894.9 img/s` (**5.71×** so với baseline)
  - p95 latency: `22.55 → 24.20 ms` · Cold start: `0.20 s` · Agreement: `0.9980`
- **Giải thích:** Khối lượng dữ liệu đi qua PCIe giảm **16×** (`32×32×3 uint8` = 3,072 bytes/ảnh so với `64×64×3 float32` = 49,152 bytes/ảnh), và CPU không còn phải làm PIL/Python per-image nữa; toàn bộ batch được resize song song bằng CUDA kernel nên inference nhảy vọt từ `2,601` lên `9,895 img/s`. Sai lệch làm tròn bilinear giữa PIL và `F.interpolate` rất nhỏ, agreement vẫn đạt `0.9980` (≥ 0.98).

### Lượt 4 · `amp`
- **Nút thắt nhắm tới:** Tính toán ResNet-18 trên T4 vẫn chạy FP32 nên chưa dùng được FP16 Tensor Cores (`sm_75`), và vòng lặp train đang gọi `loss.item()` mỗi step ép CPU-GPU sync.
- **Thay đổi:** bật `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler` + `opt.zero_grad(set_to_none=True)` và gom `.detach()` để cuối epoch mới chuyển CPU (bỏ sync `.item()` từng step); inference chuyển `model.half()` và input `.half()`.
- **Số đo trước → sau** ([bench_amp.json](../../results/s1/bench_amp.json)):
  - Train: `1,879.3 → 3,203.7 img/s` (**4.21×** so với baseline, `loss_tail_mean = 1.6504`)
  - Infer: `9,894.9 → 22,442.4 img/s` (**12.95×** so với baseline)
  - p95 latency: `24.20 → 8.19 ms` · Cold start: `0.31 s` · Agreement: `0.9980`
- **Giải thích:** Tensor Core FP16 của Tesla T4 có thông lượng cao gấp nhiều lần FP32 và băng thông bộ nhớ giảm một nửa cho activation/weights. Nhờ đó thời gian tính mỗi batch inference giảm gần 3× (p95 từ `24.20 ms` xuống `8.19 ms`) và throughput inference vượt `22.4k img/s` mà không làm giảm chất lượng (`agreement = 0.9980`, `loss_tail_mean = 1.6504 < 1.8674`).

### Lượt 5 · `channels_last` *(lượt được export)*
- **Nút thắt nhắm tới:** Layout NCHW mặc định không tối ưu cho Tensor Core Conv2d trên cuDNN, và H2D transfer chưa dùng pinned memory / `non_blocking`.
- **Thay đổi:** bật `torch.channels_last` cho model + input (sau khi đã dùng FP16), bật `torch.backends.cudnn.benchmark = True`, thêm `pin_memory=True` cho DataLoader và `non_blocking=True` khi truyền H2D.
- **Số đo trước → sau** ([bench_channels_last.json](../../results/s1/bench_channels_last.json)):
  - Train: `3,203.7 → 3,342.6 img/s` (**4.40×** so với baseline, `loss_tail_mean = 1.6643`)
  - Infer: `22,442.4 → 29,024.7 img/s` (**16.75×** so với baseline)
  - p50 / p95 latency: `6.53 / 6.76 ms` · Cold start: `0.30 s` · Agreement: `0.9975`
- **Giải thích:** Layout NHWC (`channels_last`) khớp trực tiếp với cách Tensor Core và cuDNN đọc/ghi tensor 4D trong các lớp tích chập, loại bỏ bước transpose ngầm trong cuDNN; kết hợp `cudnn.benchmark` chọn kernel tốt nhất cho kích thước 64×64 và pinned H2D transfer giúp inference đạt đỉnh **29,024.7 img/s** (p95 giảm còn `6.76 ms`).

---

## 3. Tổng hợp & Giá trị xuất cho S2/S3

Từ [results/s1.json](../../results/s1.json) (export từ `channels_last`):
- **`X_gpu_img_s`:** `29,024.66 img/s` (`batch = 256`)
- **`p50_ms` / `p95_ms`:** `6.53 ms` / `6.76 ms`
- **`T_cold_s`:** `0.30 s`
