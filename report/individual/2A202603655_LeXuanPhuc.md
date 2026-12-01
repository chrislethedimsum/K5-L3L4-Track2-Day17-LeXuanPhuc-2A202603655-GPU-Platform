# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- **Họ và tên:** Lê Xuân Phúc
- **MSSV:** `2A202603655` (đã khai báo tại [submission/student.txt](../../submission/student.txt))
- **Lớp:** H201
- **Email:** `26ai.phuclx@vinuni.edu.vn`
- **Link repo bài nộp:** https://github.com/chrislethedimsum/K5-L3L4-Track2-Day17-LeXuanPhuc-2A202603655-GPU-Platform
- **Ngày học Day17 theo lịch lớp:** [Cập nhật trước khi nộp]
- **Môi trường S1 (GPU):** Google Colab — NVIDIA `Tesla T4` (`15360 MiB`, Compute Capability `[7, 5]` / `sm_75`), Driver `580.82.07`, CUDA `13.0`, cuDNN `92800`, PyTorch `2.14.1+cu130`, Python `3.13.16`, `Linux 6.6.159+`, `2 vCPU` ([env.json](../../results/env.json))
- **Môi trường S2/S3 (Laptop):** macOS `Darwin 24.6.0` (`arm64`, 14 CPU cores), Python `3.12.16` trong `.venv` (`numpy 2.5.5`, `PyYAML 6.0.4`), start method `spawn` ([local.json](../../results/local.json))
- **Nguồn S1:** 100% số đo thật chạy trực tiếp trên GPU Tesla T4 (không dùng fixture dự phòng); toàn bộ file JSON raw được trích xuất nguyên vẹn kèm kiểm tra SHA-256 từ Colab về repo cục bộ.

---

## 2. Tóm tắt cách làm

Bài lab đi theo mạch dữ liệu thực nghiệm xuyên suốt **CP1 → CP5**:

1. **CP1 (Chuẩn bị):** Khai báo MSSV `2A202603655`, kiểm tra môi trường GPU trên Colab và môi trường `spawn` + IO server trên laptop.
2. **CP2 / S1 (1 GPU):** Vẽ stack từ phần cứng T4 đến PyTorch, chạy `baseline` và `profile` để định vị nút thắt (`data_wait = 5.96 ms` vs `move+compute = 16.52 ms`), rồi thực hiện 5 lượt thay đổi tuần tự mỗi lần 1 yếu tố (gồm 1 thử nghiệm không giúp ích `workers8` và 4 lượt cải thiện `batch`, `gpu_preproc`, `amp`, `channels_last`), đưa inference từ `1,732.7 img/s` lên **`29,024.7 img/s`** (**16.75×**) và giữ `agreement = 0.9975`.
3. **CP3 / S2 (Song song trên laptop):** Lưu và commit dự đoán trước khi đo (`n_workers = 8`), sửa `demo_spawn.py` và `executors.py` (`spawn` + `asyncio`), đo đủ 12/12 ô matrix cho W1/W2/W3 và đường scaling W1 (`1, 2, 4, 8` process, fit Amdahl `s = 0.0383`).
4. **CP4 / S2 (Sharding & Autoscaler):** Sửa `shard.py` sang `blake2b(parcel_id)` (`imbalance = 1.03×`, `0` mất/trùng), cài đặt `policy_queue` dựa trên hàng đợi + EWMA + thời gian `T_cold`, giảm p95 wait từ `226.0 s` (`policy_cpu`) xuống **`2.0 s`** trên seed `1753`.
5. **CP5 / S3 (Scale 100×):** Thiết kế kiến trúc phân loại ảnh kiện hàng **LogiX-VN 100×** ($\lambda_{\text{peak}} = 6,000\text{ req/s}$, SLO `p95 ≤ 120 ms`) dẫn trực tiếp các số đo S1 và S2 vào `design.yaml`, `DESIGN.md` và 3 manifest Kubernetes (Deployment + KEDA ScaledObject + Kueue ClusterQueue).

Tất cả 5 checkpoint **CP1–CP5** đã hoàn thành đầy đủ.

---

## 3. Kết quả và bằng chứng

### S1 — GPU

- **Tài liệu phân tích:** [STACK.md](../../submission/s1/STACK.md) · [OPTIMISE.md](../../submission/s1/OPTIMISE.md)
- **Môi trường & Profile:** [env.json](../../results/env.json) · [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json) (`data_wait_ms = 5.96`, `compute_ms = 16.52`)
- **Export cho S2/S3:** [s1.json](../../results/s1.json) (từ tag `channels_last`, commit `94fb739`: `X_gpu_img_s = 29024.66`, `batch = 256`, `p50_ms = 6.53`, `p95_ms = 6.76`, `T_cold_s = 0.3036`)
- **Các lượt chạy & commit tương ứng:**
  - `baseline` (`3f17dbc`): [bench_baseline.json](../../results/s1/bench_baseline.json) — Train `760.4 img/s` (`loss_tail_mean = 1.8674`), Infer `1,732.7 img/s`, p95 `4.24 ms`, agreement `1.0000`.
  - `workers8` (`f6753c0`, **thay đổi không giúp ích**): [bench_workers8.json](../../results/s1/bench_workers8.json) — `NUM_WORKERS = 8` trên Colab 2 vCPU làm Infer giảm xuống `1,496.9 img/s` (**0.86×**), p95 tăng `9.67 ms`, cold start tăng `0.69 s` do tranh chấp 2 vCPU và chi phí spawn/IPC.
  - `batch` (`52dbd24`): [bench_batch.json](../../results/s1/bench_batch.json) — Train `1,391.1 img/s` (**1.83×**), Infer `2,601.5 img/s` (**1.50×**), p95 `22.55 ms`, `loss_tail_mean = 1.6406`.
  - `gpu_preproc` (`bd97a3d`): [bench_gpu_preproc.json](../../results/s1/bench_gpu_preproc.json) — Train `1,879.3 img/s` (**2.47×**), Infer `9,894.9 img/s` (**5.71×**), agreement `0.9980`.
  - `amp` (`0cf127a`): [bench_amp.json](../../results/s1/bench_amp.json) — Train `3,203.7 img/s` (**4.21×**), Infer `22,442.4 img/s` (**12.95×**), p95 `8.19 ms`, agreement `0.9980`.
  - `channels_last` (`6b1ee75`, **exported**): [bench_channels_last.json](../../results/s1/bench_channels_last.json) — Train **`3,342.6 img/s` (4.40×)**, Infer **`29,024.7 img/s` (16.75×)**, p95 `6.76 ms`, cold `0.30 s`, agreement `0.9975`, `loss_tail_mean = 1.6643`.

### S2 — Cụm worker

- **Dự đoán trước đo (commit `42d1c5e`):** [predictions.yaml](../../submission/s2/predictions.yaml) (`n_workers = 8`)
- **Phân tích chi tiết:** [FINDINGS.md](../../submission/s2/FINDINGS.md)
- **File tổng hợp:** [s2.json](../../results/s2.json) (commit `db5215e`)
- **Bằng chứng từng bậc (commits `5346f4e`, `db5215e`):**
  - **Spawn & Executors:** [demo_spawn.py](../../lab/s2/demo_spawn.py) (`✓ demo_spawn ran cleanly`), [executors.py](../../lab/s2/executors.py).
  - **Matrix 12/12 ô:** [matrix.json](../../results/s2/matrix.json) — W1 (`threads 1.02×`, `processes 4.95×`, `async 1.03×`); W2 (`threads 6.88×`, `processes 4.34×`, `async 1.00×`); W3 (`threads 7.88×`, `processes 7.02×`, `async 7.84×`).
  - **Scaling W1:** [scale_w1_processes.json](../../results/s2/scale_w1_processes.json) — `n = 1, 2, 4, 8` đạt `1.00×, 1.99×, 3.65×, 5.83×`, fit Amdahl **`s = 0.0383`** (~3.83% phần tuần tự dưới `spawn`).
  - **Sharding:** [shard.py](../../lab/s2/shard.py), [shard.json](../../results/s2/shard.json) — `6,000/6,000` kiện xử lý đúng 1 lần, `0` trùng, `0` mất, **`imbalance = 1.03×`**.
  - **Autoscaler (`policy_cpu` vs `policy_queue`):** [policy.py](../../lab/s2/policy.py), [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json), [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json) — trên seed `1753` (`T_cold = 0.3036 s`), `policy_queue` đạt `p95 wait = 2.0 s`, chi phí `635.2` so với `policy_cpu` `p95 wait = 226.0 s`, chi phí `57,220.6` (giảm **90.1×**). Trên 6 seed công khai (`11/10..13/40`), đạt **`0.70×–0.87×`** chi phí tham chiếu.

### S3 — Thiết kế scale

- **Ứng dụng chọn:** **LogiX-VN Parcel Sorting Vision (100×)** — mở rộng từ 1 trạm lên 100 trạm (600 camera, $\lambda_{\text{peak}} = 6,000\text{ req/s}$, SLO `p95 ≤ 120 ms`).
- **Tài liệu & cấu hình:** [design.yaml](../../submission/s3/design.yaml) · [DESIGN.md](../../submission/s3/DESIGN.md) (trả lời đầy đủ 8 câu hỏi)
- **Manifest Kubernetes (`submission/s3/manifests/`):**
  - [01-gpu-classifier-deployment.yaml](../../submission/s3/manifests/01-gpu-classifier-deployment.yaml) (`Deployment` + `Service`, `nvidia.com/gpu: 1`, `startupProbe`, `readinessProbe /readyz`)
  - [02-gpu-classifier-keda-scaledobject.yaml](../../submission/s3/manifests/02-gpu-classifier-keda-scaledobject.yaml) (KEDA `ScaledObject` theo Kafka `lagThreshold: "120"` + cron pre-warm `16:45`)
  - [03-kueue-gpu-quota.yaml](../../submission/s3/manifests/03-kueue-gpu-quota.yaml) (Kueue `ResourceFlavor`, `ClusterQueue` 6 GPU, `LocalQueue` `sorting-prod`/`retrain-batch`, `PodDisruptionBudget`)
- **Kết quả kiểm tra S3:** `.venv/bin/python run.py s3 check` đạt **22/22 checks pass**.

### Phần Bonus (thực hiện thêm 9/10 điểm theo RUBRIC.md)

- **YOLOX-tiny (+6đ: setup +2 / tối ưu +2 / ONNX Runtime GPU +2):** [SETUP-yolox.md](../../submission/yolox/SETUP-yolox.md) · [bench_yolox.py](../../submission/yolox/bench_yolox.py) · [yolox.json](../../results/bonus/yolox.json)
  - Dựng không cần `pip install -e .`, xử lý lỗi thiếu `thop` trong `model_utils.py`, `weights_only=False`, cache `exp.get_model()` và `dynamo=False` khi export ONNX.
  - Trên Tesla T4: `pytorch_fp32_b1 = 95.3 img/s` → `pytorch_fp16_cl_b16 = 851.5 img/s` (**8.94×**); đo phân rã `batch=16` chỉ ra nút thắt nằm trên 2 vCPU (`cpu_preproc 26.32 ms` + `cpu_postproc_nms 30.71 ms` = `69.7%`, còn GPU forward chỉ `17.02 ms` = `20.8%`).
  - Export ONNX (`20.29 MB`) chạy với `CUDAExecutionProvider` (`onnxruntime-gpu 1.32.0`): `ort_fp32_b1 = 5.54 ms` (`180.6 img/s`, nhanh hơn `1.90×` PyTorch `b1`), độ lệch `max_abs_diff = 1.84e-3` và khớp 100% detections trên `dog.jpg`.
- **`gloo` all-reduce (+2đ) & Ray local (+1đ):** [BONUS_S2.md](../../submission/bonus/BONUS_S2.md) · [bench_gloo_allreduce.py](../../submission/bonus/bench_gloo_allreduce.py) · [gloo_allreduce.json](../../results/bonus/gloo_allreduce.json) · [bench_ray_shard.py](../../submission/bonus/bench_ray_shard.py) · [ray_shard.json](../../results/bonus/ray_shard.json)
  - `gloo` all-reduce (`N = 2, 3, 4`; `S = 4, 16, 64 MB`) so với công thức ring $\frac{2(N-1)}{N}\frac{S}{B_{\text{ref}}}$ ($B_{\text{ref}} = 4,462.3\text{ MB/s}$): ở 64 MB tỷ lệ đo/lý thuyết là `1.00×` (`N=2`), `1.37×` (`N=3`), `1.80×` (`N=4`) do chia sẻ loopback `lo0` và memory bus.
  - Ray local (`ray 2.60.1`, 4 workers): cold total `4.591 s` (`ray.init = 4.036 s`), warm median **`0.545 s`** (nhanh hơn **2.01×** so với `multiprocessing` `spawn` `1.097 s`, giữ `imbalance = 1.03×`, `0` mất/trùng).
- *Lưu ý:* Mục bonus `+1đ` tự cài driver/CUDA trên GPU local không áp dụng do laptop cá nhân dùng Apple Silicon (không có GPU NVIDIA).

---

## 4. Quyết định kỹ thuật

1. **Giữ `NUM_WORKERS = 0` và chuyển tiền xử lý lên GPU (`bd97a3d`):** trên Colab 2 vCPU, tăng worker CPU phản tác dụng (`0.86×` infer ở `f6753c0`), trong khi đẩy `uint8` 32×32×3 qua PCIe (giảm 16× băng thông) rồi resize trên GPU tăng infer lên `5.71×` trước khi bật FP16 + `channels_last` (`16.75×`, commit `6b1ee75`).
2. **Thay thế CPU HPA bằng `policy_queue` + `blake2b(parcel_id)` (`db5215e`):** tải IO/GPU-bound khiến CPU bị bão hòa giả ở mức thấp (`15%`), nên scale theo độ dài hàng đợi kết hợp ước lượng tốc độ đến EWMA và credit cho pod `starting` mới tránh trễ 226 s.
3. **Con số bảo vệ trong vấn đáp 2 phút — `X_gpu_img_s = 29,024.66 img/s` (và `per_replica_rps = 3,000 req/s` ở S3):**
   - **Nguồn & đơn vị:** `29,024.66 img/s` đo trực tiếp từ `run.py s1 bench --tag channels_last` ([results/s1.json](../../results/s1.json)), tính bằng tổng `2,000` ảnh test chia cho thời gian pass 2 với `INFER_BATCH = 256` trên Tesla T4 (`p95 = 6.76 ms/batch`).
   - **Tác động khi điều kiện đầu vào đổi:** Trong S3, dịch vụ nhận ảnh từ 600 camera với SLO `p95 ≤ 120 ms`, không thể gom batch 256 mọi lúc nên giới hạn `MAX_MICRO_BATCH = 32` và đặt công suất bền vững thận trọng `X = 3,000 req/s/T4` → `replicas_peak = ceil(6000 / (3000 * 0.7)) = 3` GPU. Nếu hạ SLO xuống chặt hơn hoặc tăng kích thước ảnh lên `128×128` (tốn 4× FLOPs/VRAM băng thông), `X` giảm làm số replica đỉnh phải tăng tương ứng theo $\lceil \lambda / (X \cdot \rho) \rceil$.

---

## 5. Khó khăn và cách xử lý

- **Môi trường Python trên macOS:** Máy có Python `3.15` mặc định chưa cài gói và áp dụng PEP 668. Đã tạo `.venv` bằng Python `3.12.16`, cài `requirements.txt` và chạy lại `run.py check local` đạt đầy đủ.
- **Lấy bằng chứng nguyên vẹn từ Colab khi Chrome chặn `files.download`:** `files.download` trên tab Colab không tự ghi file ra `~/Downloads/`. Đã đóng gói zip trên Colab, in SHA-256 + base64 trong cell output và giải nén đối chiếu khớp từng byte trên máy cục bộ.
- **Lỗi `spawn` trong `demo_spawn.py` và `executors.py`:** Trên macOS start method `spawn` import lại module và yêu cầu hàm truyền vào `ProcessPoolExecutor` phải pickle được (không dùng `lambda`). Đã bảo vệ khối chạy bằng `if __name__ == "__main__":` và tách helper top-level `_call_star`.
- **Policy CPU không phản ứng với nghẽn IO:** `policy_cpu` đứng yên ở 1 worker vì `CPU_PER_BUSY = 0.15 < 0.60`. Đã thiết kế `policy_queue` dựa trên tốc độ đến, tồn đọng hàng đợi trừ phần worker `starting` sẽ xử lý và cửa sổ chống scale-down sớm.

---

## 6. Tự đánh giá

- **Đối chiếu CP1–CP5:** Đã hoàn tất 5/5 checkpoint: `run.py status` đạt **14/14**, `run.py s3 check` đạt **22/22**, `shasum -a 256 -c FROZEN.sha256` đạt **15/15 OK**.
- **Điểm tự kiểm script (`run.py grade`):** đạt **67/67 điểm phần script (ước tính công khai)** gồm `25/25` S1 + `30/30` S2 + `12/12` S3. Ngoài ra đã hoàn thành **9/10 điểm bonus** (YOLOX `+6đ`, `gloo` all-reduce `+2đ`, Ray local `+1đ`; mục tự cài driver CUDA local `+1đ` không áp dụng trên Apple Silicon Mac). Lưu ý đây chỉ là ước tính phần script (phần chấm chính thức còn có seed ẩn của `policy_queue`, ngưỡng S1 sẽ hiệu chuẩn sau và **33 điểm TA chấm nội dung + vấn đáp 2 phút**).
- **Sử dụng công cụ AI:** Đã sử dụng trợ lý AI (Antigravity) để kiểm tra môi trường, hỗ trợ tự động hóa chạy lệnh Colab/laptop, cài đặt khung code cho S1/S2/S3 và hệ thống hóa tài liệu; toàn bộ số liệu benchmark, profile, matrix, scaling, shard và mô phỏng autoscale đều được chạy thật từ `run.py` trên Tesla T4 và laptop cá nhân, giữ nguyên file JSON gốc và đã tự rà soát lại logic từng con số để sẵn sàng vấn đáp.

---

## 7. Tài liệu tham khảo

1. Đề bài & hướng dẫn Lab 17: [VinUni-AI20k/K5-L3L4-Track2-Day17-GPU-Platform](https://github.com/VinUni-AI20k/K5-L3L4-Track2-Day17-GPU-Platform) (`README.md`, `docs/s1-gpu.md`, `docs/s2-cluster.md`, `docs/s3-design.md`, `RUBRIC.md`).
2. PyTorch Documentation — Automatic Mixed Precision (`torch.amp`), `channels_last` Memory Format, và DataLoader `pin_memory`: https://pytorch.org/docs/stable/
3. Python 3.12 Standard Library — `multiprocessing` (`spawn` context), `concurrent.futures`, `asyncio.Semaphore`, `hashlib.blake2b`: https://docs.python.org/3.12/library/
4. KEDA Kafka Scaler & Cron Scaler: https://keda.sh/docs/
5. Kubernetes Kueue (`ClusterQueue`, `LocalQueue`, `ResourceFlavor`): https://kueue.sigs.k8s.io/docs/
