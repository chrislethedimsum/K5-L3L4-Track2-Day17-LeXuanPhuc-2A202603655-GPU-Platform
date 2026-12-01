# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Lê Xuân Phúc
- MSSV: `2A202603655` ([submission/student.txt](../../submission/student.txt))
- Lớp: `[Cập nhật trước khi nộp]`
- Email: `xuanphucchrisle@gmail.com`
- Link repo bài nộp: https://github.com/chrislethedimsum/K5-L3L4-Track2-Day17-LeXuanPhuc-2A202603655-GPU-Platform
- Ngày học Day17 theo lịch lớp: `[Cập nhật trước khi nộp]`
- Môi trường S1 và laptop S2:
  - **S1 (GPU):** Google Colab — `Tesla T4` (`15360 MiB`, `sm_75`), Driver `580.82.07`, CUDA `13.0`, PyTorch `2.14.1+cu130`, cuDNN `92800`, 2 vCPU `x86_64`, Python `3.13.16` ([env.json](../../results/env.json)).
  - **S2 (Laptop):** macOS `Darwin 24.6.0` (`arm64`, 14 CPU cores), Python `3.12.16` (`.venv`), start method `spawn` ([local.json](../../results/local.json)).
- Nguồn S1: **100% số đo trên GPU thật (Tesla T4 trên Google Colab)**, không dùng fixture dự phòng.

---

## 2. Tóm tắt cách làm

Bài lab đi xuyên suốt 3 phần, dùng số đo thực tế từ phần trước làm đầu vào cho phần sau:
1. **S1 (Một GPU):** Đo `baseline` và `profile` trên Tesla T4 trước khi sửa code, xác định nút thắt chờ dữ liệu CPU PIL (`5.96 ms/step`) và thiếu bão hòa GPU (`batch = 16`, FP32, `.item()` sync), thực hiện 5 lượt sửa độc lập (bao gồm 1 lượt phản tác dụng `workers8`) để nâng inference từ `1,732.7` lên **`29,024.7 img/s` (16.75×)** và train từ `760.4` lên **`3,342.6 img/s` (4.40×)** trong khi giữ `agreement = 0.9975`.
2. **S2 (Cụm worker trên laptop):** Lưu và commit dự đoán trước khi đo (`42d1c5e`), sửa lỗi `spawn`/pickle ở `demo_spawn.py` và `executors.py`, đo đủ 12/12 ô matrix và đường scaling W1 (`s = 0.0383`), sửa 2 lỗi lệch tải và hash không ổn định trong `shard.py` (`imbalance = 1.03×`), viết `policy_queue` giảm chi phí mô phỏng tới **90.1×** so với `policy_cpu` (`635.2` vs `57,220.6`).
3. **S3 (Thiết kế scale 100×):** Áp dụng các số liệu S1/S2 (`X_gpu = 29,024.66 img/s`, `T_cold = 0.3036 s`, `queue_policy p95 = 2.0 s`, Amdahl `s = 0.0383`, shard `1.03×`) để thiết kế hệ thống phân loại kiện hàng **LogiX-VN 100×** (600 camera, $\lambda_{\text{peak}} = 6{,}000\text{ req/s}$, SLO p95 `120 ms`) với 3 tầng, 3 manifest Kubernetes và phân tích chi phí/hỏng hóc.

**Tiến độ:** hoàn tất cả 5 checkpoint **CP1–CP5** (`14/14` trên `run.py status`, `22/22` trên `run.py s3 check`). Giới hạn bằng chứng: ở S2 chỉ chạy mô phỏng `autoscale_cpu_sim` / `autoscale_queue_sim` (chưa chạy cụm `--live` 60s), và chưa thực hiện các phần bonus (YOLOX, gloo all-reduce, Ray/3.14t).

---

## 3. Kết quả và bằng chứng

### S1 — GPU

- Phân tích stack & tối ưu: [STACK.md](../../submission/s1/STACK.md), [OPTIMISE.md](../../submission/s1/OPTIMISE.md) (commit `a3e6f9f`).
- Code pipeline tối ưu cuối: [lab/s1/pipeline.py](../../lab/s1/pipeline.py).
- Kết quả xuất cho S2/S3: [results/s1.json](../../results/s1.json) (`channels_last`, commit `94fb739`: `X_gpu_img_s = 29,024.66`, `batch = 256`, `p50 = 6.53 ms`, `p95 = 6.76 ms`, `T_cold_s = 0.3036 s`).
- Các tag đã đo và commit tương ứng:
  - `baseline` (`3f17dbc`): [bench_baseline.json](../../results/s1/bench_baseline.json), [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json) — train `760.4 img/s`, infer `1,732.7 img/s`, `data_wait = 5.96 ms`, `compute = 16.52 ms`.
  - `workers8` (`f6753c0`, *không giúp ích*): [bench_workers8.json](../../results/s1/bench_workers8.json) — `NUM_WORKERS = 8` trên 2 vCPU khiến infer giảm còn `1,496.9 img/s` (`0.86×`), cold start tăng lên `0.69 s`.
  - `batch` (`52dbd24`): [bench_batch.json](../../results/s1/bench_batch.json) — train `1,391.1 img/s` (`1.83×`), infer `2,601.5 img/s` (`1.50×`).
  - `gpu_preproc` (`bd97a3d`): [bench_gpu_preproc.json](../../results/s1/bench_gpu_preproc.json) — train `1,879.3 img/s` (`2.47×`), infer `9,894.9 img/s` (`5.71×`), `agreement = 0.9980`.
  - `amp` (`0cf127a`): [bench_amp.json](../../results/s1/bench_amp.json) — train `3,203.7 img/s` (`4.21×`), infer `22,442.4 img/s` (`12.95×`), p95 `8.19 ms`.
  - `channels_last` (`6b1ee75`, *exported*): [bench_channels_last.json](../../results/s1/bench_channels_last.json) — train `3,342.6 img/s` (`4.40×`), infer `29,024.7 img/s` (`16.75×`), p95 `6.76 ms`, `agreement = 0.9975`, `loss_tail_mean = 1.6643`.

### S2 — Cụm worker

- Dự đoán ban đầu (lưu và commit trước khi đo matrix): [predictions.yaml](../../submission/s2/predictions.yaml) (commit `42d1c5e`, `n_workers = 8`).
- Phân tích chi tiết: [FINDINGS.md](../../submission/s2/FINDINGS.md).
- Kết quả tổng hợp: [results/s2.json](../../results/s2.json) (commit `db5215e`).
- Bằng chứng từng bước:
  - Spawn & Executors (`5346f4e`): [demo_spawn.py](../../lab/s2/demo_spawn.py), [executors.py](../../lab/s2/executors.py).
  - Matrix 12/12 ô: [matrix.json](../../results/s2/matrix.json) (`w1 processes = 4.95×`, `w2 threads = 6.88×`, `w3 threads/async = 7.88× / 7.84×`).
  - Scaling W1 (`1, 2, 4, 8` processes): [scale_w1_processes.json](../../results/s2/scale_w1_processes.json) (`S(8) = 5.83×`, `eff = 72.9%`, Amdahl `s = 0.0383`).
  - Chia dữ liệu: [shard.py](../../lab/s2/shard.py), [shard.json](../../results/s2/shard.json) (`6,000/6,000` kiện xử lý đúng 1 lần, `imbalance = 1.03×`).
  - Autoscaler: [policy.py](../../lab/s2/policy.py), [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json) (`p95 = 226.0 s`, `cost = 57,220.6`) vs [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json) (`p95 = 2.0 s`, `cost = 635.2`).

### S3 — Thiết kế scale

- Ứng dụng chọn: **LogiX-VN Parcel Sorting Vision (100×)** — phân loại ảnh kiện hàng cho 100 trạm (600 camera, $\lambda_{\text{peak}} = 6{,}000\text{ req/s}$, SLO p95 `120 ms`).
- Đặc tả số liệu & trả lời đủ 8 câu hỏi: [design.yaml](../../submission/s3/design.yaml), [DESIGN.md](../../submission/s3/DESIGN.md).
- 3 Kubernetes manifest trong `submission/s3/manifests/`:
  - [01-gpu-classifier-deployment.yaml](../../submission/s3/manifests/01-gpu-classifier-deployment.yaml) (`Deployment` + `Service`, `nvidia.com/gpu: 1`, `readinessProbe /readyz`)
  - [02-gpu-classifier-keda-scaledobject.yaml](../../submission/s3/manifests/02-gpu-classifier-keda-scaledobject.yaml) (KEDA Kafka lag + cron pre-warm)
  - [03-kueue-gpu-quota.yaml](../../submission/s3/manifests/03-kueue-gpu-quota.yaml) (Kueue `ResourceFlavor`, `ClusterQueue`, 2 `LocalQueue` và `PodDisruptionBudget`)

---

## 4. Quyết định kỹ thuật

1. **Chuyển tiền xử lý ảnh lên GPU (`gpu_preproc`, commit `bd97a3d`) thay vì tăng worker CPU (`workers8`, commit `f6753c0`):** tăng `NUM_WORKERS=8` trên Colab 2 vCPU làm inference chậm đi `0.86×` (`1,496.9 img/s`), trong khi gửi `uint8` 32×32×3 giảm 16× băng thông PCIe và đẩy inference lên `9,894.9 img/s` (`5.71×` baseline).
2. **Thiết kế `policy_queue` dùng tốc độ đến EWMA + trừ tín dụng `starting` + cửa sổ ổn định (`db5215e`):** thay vì scale theo CPU (vốn bị trần `15%` ở workload IO-bound), `policy_queue` giữ `p95 wait = 2.0 s` trên seed cá nhân (`1753`) và đạt `0.70×–0.87×` chi phí tham chiếu trên cả 6 seed công khai (`11/10`..`13/40`).
3. **Chọn `per_replica_rps = 3,000 req/s` và `dedicated` T4 trong S3 thay vì lấy thẳng `29,024.7 img/s` hoặc `time-slicing`:** giữ micro-batch động ≤ 32 đảm bảo p95 toàn chuỗi dưới SLO `120 ms` của băng chuyền 1.5 m/s, đồng thời tránh chia sẻ GPU gây nhiễu latency (và T4 `sm_75` không hỗ trợ MIG).

**Con số chuẩn bị cho vấn đáp 2 phút:** **`X_gpu_img_s = 29,024.66 img/s`** (đơn vị: ảnh/giây) trong [results/s1.json](../../results/s1.json) và [bench_channels_last.json](../../results/s1/bench_channels_last.json). Con số này đo tổng 2,000 ảnh test qua `infer_loader` (`INFER_BATCH = 256`, FP16 `channels_last`, đã warmup ở pass 1) trên Tesla T4 chia cho tổng thời gian pass 2 có `torch.cuda.synchronize()`. Nếu giảm batch từ `256` xuống `32` (để giảm latency từng batch) thì p95 giảm nhưng `X_gpu_img_s` sẽ giảm theo do chi phí phóng kernel và thông lượng Tensor Core chưa bão hòa hết; ngược lại ở SLO `120 ms` trong S3, ta đặt công suất vận hành `3,000 req/s/replica` để giữ biên an toàn latency.

---

## 5. Khó khăn và cách xử lý

- **Tải dữ liệu CIFAR-10 trên Colab chậm (~42 phút) và `files.download()` không xuất hiện ở `~/Downloads`:** giữ nguyên `cifar10k.npz` đã tải trên Colab và trích xuất các file `results/*.json` bằng archive zip mã hóa base64 kèm kiểm tra SHA-256 khớp từng byte trước khi commit trên laptop.
- **Lỗi `spawn` và `pickle` khi chạy `s2 matrix` trên macOS:** hàm lambda và code top-level trong `demo_spawn.py` / `executors.py` làm process con `spawn` lặp vô hạn hoặc không pickle được; xử lý bằng `if __name__ == "__main__":` trong `demo_spawn.py` và hàm top-level `_call_star` trong `executors.py`.
- **Lỗi lệch tải và mất/trùng kiện trong `shard.py`:** `parcel_id.split("-")[0]` gom 70%+ kiện vào `HCM`/`HN` còn `hash()` thay đổi giữa các process `spawn`; sửa bằng khóa toàn bộ `parcel_id` và `hashlib.blake2b` giúp `6,000/6,000` kiện xử lý đúng 1 lần (`imbalance = 1.03×`).

---

## 6. Tự đánh giá

- **Đối chiếu CP1–CP5:** đã hoàn tất đủ 5 checkpoint (`run.py status`: **14/14**, `run.py s3 check`: **22/22**, `shasum -a 256 -c FROZEN.sha256`: **15/15 OK**).
- **Điểm tự kiểm script (`python run.py grade`):** ước tính **67/67 điểm phần script (D)** (`25/25` S1, `30/30` S2, `12/12` S3). Đây **không phải** điểm chính thức: bộ chấm chính thức chạy thêm seed ẩn cho `policy_queue`, chấm lại `demo_spawn`/`shard` trên máy sạch, và **33 điểm (J)** do TA chấm nội dung `STACK.md`, `OPTIMISE.md`, `FINDINGS.md`, `DESIGN.md`, manifests cùng vấn đáp 2 phút.
- **Công cụ AI đã dùng & kiểm chứng:** có sử dụng trợ lý AI (Antigravity / Gemini) để hỗ trợ thao tác chạy notebook trên Colab qua trình duyệt, gợi ý cấu trúc code tối ưu `pipeline.py`, `executors.py`, `shard.py`, `policy.py`, cấu trúc manifest/YAML S3 và rà soát công thức/số liệu. Toàn bộ số đo đã được kiểm chứng trực tiếp bằng các lệnh `run.py s1 bench/report`, `run.py s2 spawn/matrix/scale/shard/autoscale`, `run.py s3 check`, kiểm tra SHA-256 raw JSON và `run.py grade` không sửa file `FROZEN`.

---

## 7. Tài liệu tham khảo

- Tài liệu hướng dẫn và template trong repo đề bài: [docs/s1-gpu.md](../../docs/s1-gpu.md), [docs/s2-cluster.md](../../docs/s2-cluster.md), [docs/s3-design.md](../../docs/s3-design.md), [RUBRIC.md](../../RUBRIC.md), [RULES.md](../../RULES.md).
- PyTorch Automatic Mixed Precision (`torch.amp`) & Memory Formats (`channels_last`) documentation: https://pytorch.org/docs/stable/amp.html
- Python `multiprocessing` (`spawn` context) & `asyncio.Semaphore` standard library documentation: https://docs.python.org/3/library/multiprocessing.html
- KEDA ScaledObject & Kueue documentation (cho kiến trúc autoscaling hàng đợi và GPU quota trong S3): https://keda.sh/docs/ , https://kueue.sigs.k8s.io/docs/
