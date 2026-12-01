# Thiết kế Scale 100× · LogiX-VN Parcel Sorting Vision

Tài liệu đặc tả cho [design.yaml](design.yaml) và 3 file Kubernetes manifest trong [manifests/](manifests/). Các số liệu gốc lấy từ [results/s1.json](../../results/s1.json) và [results/s2.json](../../results/s2.json).

---

## 1. Ứng dụng và tải

- **Người dùng & bài toán:** Hệ thống camera tại **100 trạm phân loại** LogiX-VN (mỗi trạm **6 băng chuyền**, tổng **600 camera**). Khi kiện hàng đi qua camera, ảnh crop kích thước 32×32 (`uint8`) được gửi lên cụm trung tâm để ResNet-18 phân loại vào 1 trong 10 nhóm tuyến/hướng và điều khiển cần gạt băng chuyền (diverter).
- **Đường đi của 1 request:**
  1. Camera trạm gửi HTTP/gRPC payload ảnh `uint8` (3,072 bytes) qua WAN/VPN về `api-gateway`.
  2. `api-gateway` xác thực, gắn `parcel_id`, đẩy vào Kafka topic `parcel-images-uint8` phân mảnh theo `blake2b(parcel_id)` (và đợi phản hồi kết quả).
  3. `gpu-classifier` gom micro-batch động (`MAX_MICRO_BATCH = 32`, `MAX_QUEUE_WAIT_MS = 8 ms`), resize 64×64 + normalize + suy luận FP16 `channels_last` trên Tesla T4, trả nhãn dự đoán + độ tin cậy.
  4. `routing-writer` đối chiếu quy tắc tuyến (Python + DB/Redis) rồi đẩy lệnh đóng/mở cửa gạt về PLC trạm.
- **Giả định tải & SLO:**
  - Hệ thống ban đầu chạy 1 trạm (~60 req/s peak). Ở quy mô **100×**:
    $$\lambda_{\text{peak}} = 100 \text{ trạm} \times 6 \text{ băng chuyền} \times 10 \text{ kiện/s} = 6{,}000 \text{ req/s}$$
  - **Trung bình ngày:** ~1,500 req/s (`peak_to_avg = 4.0×`, cao điểm 17:00–21:00 khi xe tải về trạm).
  - **SLO p95 = 120 ms:** Băng chuyền chạy tốc độ 1.5 m/s, khoảng cách từ camera đến cần gạt là 0.40 m → quỹ thời gian vật lý tối đa là $0.40 / 1.5 = 266\text{ ms}$. Trừ 80 ms cho mạng WAN 2 chiều + cơ khí PLC, dịch vụ trên cụm phải đạt **p95 ≤ 120 ms**.
  - **Nếu giả định sai (cao điểm 11.11 tăng 2× lên 12,000 req/s):** `ClusterQueue` dự phòng 6 GPU (cho phép mượn thêm từ `retrain-batch` lên tối đa 6 replica ≈ 12,600 req/s ở 70% util) trước khi phải giảm độ phân giải hoặc fallback về luật mã vạch cục bộ ở trạm.

---

## 2. Nút thắt nằm ở đâu, và bạn biết bằng cách nào

| Bước xử lý | Loại nút thắt | Bằng chứng từ S1 & S2 |
|---|---|---|
| `api-gateway` (nhận ảnh, đẩy Kafka, chờ trả lời) | **IO-bound** | Từ S2 matrix (`w3`): async/threads đạt **7.84× / 7.88×** trên 8 worker; `policy_cpu` đo `CPU_PER_BUSY = 15%` dù hàng đợi ứ 1,884 req → CPU không bao giờ phản ánh được nghẽn IO. |
| Tiền xử lý ảnh (resize 32→64 + normalize) | **Đã chuyển sang GPU-bound** | Từ S1: chuyển từ CPU PIL sang GPU `uint8` (`gpu_preproc`) giảm 16× dữ liệu PCIe và tăng inference từ `2,601.5` lên `9,894.9 img/s` (**5.71×**). Dùng `NUM_WORKERS = 8` trên CPU ít core làm throughput **giảm còn 0.86×** (`1,496.9 img/s`). |
| `gpu-classifier` (ResNet-18 forward) | **GPU-bound** | Từ S1 (`channels_last`): 1 Tesla T4 đạt tối đa **`X_gpu = 29,024.66 img/s`** ở `batch = 256` (p95 `6.76 ms`, `T_cold = 0.3036 s`). |
| `routing-writer` (quy tắc tuyến + ghi DB) | **CPU-bound (Python)** + **IO DB** | Từ S2 `w1` scaling: code Python thuần giữ GIL nên phải scale bằng nhiều process (`processes` 4.95×), và Amdahl fit cho **`s = 0.0383`** (~3.83% chi phí `spawn`/IPC) nên không tăng số worker/pod quá cao mà scale ngang theo pod; chia shard theo `blake2b(parcel_id)` đạt `imbalance = 1.03×` thay vì chia theo mã kho bị dồn HCM/HN. |

**Điểm chọn `per_replica_rps = 3,000 req/s` cho 1 T4 (thay vì lấy thẳng `29,024.7`):**  
Con số `29,024.7 img/s` ở S1 đo khi toàn bộ 2,000 ảnh có sẵn trong RAM với `batch = 256`. Trong dịch vụ trực tuyến p95 ≤ 120 ms từ 600 camera, nếu đợi gom đủ 256 ảnh + xử lý tuần tự nhiều micro-batch lớn sẽ đội latency. Do đó ta giới hạn micro-batch động `MAX_MICRO_BATCH = 32` và `MAX_QUEUE_WAIT_MS = 8 ms` (xử lý 1 batch 32 ảnh + tiền xử lý trên T4 mất ~3–4 ms, tổng latency tier ~12 ms), cho công suất bền vững **`X = 3,000 req/s/replica`** ở mức an toàn latency (vẫn còn biên dự phòng > 9× công suất thô của S1 cho spike tức thời).

---

## 3. Sizing (3 tầng)

Công thức chuẩn hóa trong [design.yaml](design.yaml):
$$\text{replicas}_{\text{peak}} = \left\lceil \frac{\lambda_{\text{peak}} \cdot \text{share}}{X \cdot \rho} \right\rceil, \qquad L = \lambda \cdot W$$

| Tầng | `share` | $X$ (req/s) | $\rho$ | `replicas_peak` | `replicas_min` | $W$ (s) | $L = \lambda W$ (in-flight) | `cold_start` (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `api-gateway` (IO) | 1.0 | 1,200 | 0.70 | $\lceil 6000 / 840 \rceil = \mathbf{8}$ | 2 | 0.015 | **90.0** | 5 |
| `gpu-classifier` (GPU) | 1.0 | 3,000 | 0.70 | $\lceil 6000 / 2100 \rceil = \mathbf{3}$ | 2 | 0.012 | **72.0** | 25 |
| `routing-writer` (CPU) | 1.0 | 1,000 | 0.70 | $\lceil 6000 / 700 \rceil = \mathbf{9}$ | 3 | 0.020 | **120.0** | 8 |

- **Headroom cho Cold Start ($\lambda \cdot T_{\text{cold}}$):**
  - **Mức model warm-up (S1 đo được):** `T_cold_s = 0.3036 s` → lượng request đến trong lúc reload model là $6{,}000 \times 0.3036 \approx 1{,}822$ request.
  - **Mức khởi tạo pod Kubernetes đầy đủ:** `cold_start = 25 s` (pull/mount container + khởi tạo CUDA context + load weight + chạy warmup batch) → nếu pod mới phải gánh toàn bộ đỉnh thì lượng tồn đọng có thể tới $6{,}000 \times 25 = 150{,}000$ request.
  - **Cách xử lý:**
    1. Đặt `replicas_min = 2` (2 T4 chạy 24/7 = $2 \times 3{,}000 = 6{,}000\text{ req/s}$ ở 100% công suất hoặc `4,200 req/s` ở 70% $\rho$), đủ hấp thụ tải thường (1,500 req/s) và chịu được thời gian pod thứ 3 khởi động trong 25 s.
    2. Kết hợp trigger **cron pre-warm** trong KEDA lúc `16:45` (trước giờ cao điểm 17:00) lên sẵn 3 replica để không trả giá cold start như trường hợp `T_cold = 40 s` trong S2 (`p95 = 27–28 s`).

---

## 4. Kiến trúc

```mermaid
flowchart LR
  C["600 Camera<br/>(100 trạm)"] -->|uint8 32x32| GW["api-gateway<br/>Deployment · IO async<br/>2..8 pods"]
  GW -->|BLAKE2b parcel_id| K["Kafka Queue<br/>parcel-images-uint8"]
  K -->|micro-batch <= 32| GPU["gpu-classifier<br/>InferenceService · T4 FP16<br/>2..3 pods (max 6)"]
  KEDA["KEDA ScaledObject<br/>kafka lag + cron 16:45"] -.->|scale theo queue_depth| GPU
  GPU -->|label + conf| RW["routing-writer<br/>Deployment · CPU multi-proc<br/>3..9 pods"]
  RW -->|lệnh cần gạt| PLC["PLC Băng chuyền"]
  GPU -.->|conf < 0.65 / quá SLO| FB["Cửa ngoại lệ / Barcode"]
```

- **Lựa chọn loại workload:**
  - `api-gateway` và `routing-writer`: Kubernetes `Deployment` (stateless, scale nhanh 5–8 s).
  - `gpu-classifier`: `InferenceService` (hoặc `Deployment` + `Service` chuyên biệt GPU với dynamic micro-batching và readiness gate).
- **Tín hiệu scale — vì sao KHÔNG dùng CPU cho `api-gateway` và `gpu-classifier`:**
  - Theo kết quả S2, `policy_cpu` giữ nguyên 1 worker khiến **`p95 wait = 226.0 s`** trong khi `policy_queue` đạt **`2.0 s`**. `api-gateway` bị IO-bound (CPU thấp dù kết nối đầy), còn `gpu-classifier` bị GPU-bound (CPU host chỉ ~15–25% khi GPU T4 đang chạy 100%). Do đó phải scale theo **`concurrency`** (ở gateway) và **`queue_depth` (Kafka consumer lag)** qua KEDA (ở GPU và routing-writer), kèm `stabilizationWindowSeconds: 180` để tránh scale-down vội.

---

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào

- **Loại GPU & số lượng:** **NVIDIA Tesla T4 (`sm_75`, 16 GB VRAM)** — khớp đúng GPU đã đo ở S1 (`29,024.7 img/s`, FP16 Tensor Cores). Cụm cần **2 GPU thường trực (`replicas_min`)**, **3 GPU giờ cao điểm (`replicas_peak`)**, và đặt quota tối đa **6 GPU** trong pool.
- **Chế độ chia sẻ (`dedicated`):**
  - Chọn **dedicated (1 GPU nguyên / replica)**.
  - *Lý do:* Tesla T4 (Turing) **không hỗ trợ MIG** (chỉ Ampere A100/H100 trở lên mới có MIG). Nếu dùng `time-slicing` hay `MPS` để nhét nhiều pod vào 1 GPU khi đỉnh đạt 6,000 req/s (2–3 GPU vẫn rất nhỏ và rẻ), các pod sẽ tranh chấp băng thông bộ nhớ/cache làm dao động p95 latency vượt ngưỡng 120 ms của băng chuyền vật lý.
- **Chia sẻ đa team qua Kueue:**
  - `ClusterQueue` `gpu-pool` quản lý `nominalQuota: 6` GPU T4.
  - `LocalQueue` `sorting-prod` giữ ổn định 2–3 GPU cho sản xuất (có `PodDisruptionBudget minAvailable: 1`); ngoài giờ cao điểm (21:15–16:45), các GPU nhàn rỗi còn lại trong pool được `LocalQueue` `retrain-batch` (team ML huấn luyện lại ResNet-18 trên dữ liệu kiện hàng mới) mượn và trả lại khi `sorting-prod` cần.

---

## 6. Manifest (`submission/s3/manifests/`)

3 file Kubernetes YAML hợp lệ đã được kiểm tra cú pháp và toàn vẹn:
1. [01-gpu-classifier-deployment.yaml](manifests/01-gpu-classifier-deployment.yaml): `Deployment` + `Service` cho `gpu-classifier`, yêu cầu `nvidia.com/gpu: 1` (số nguyên), `topologySpreadConstraints` tách node, `startupProbe` (45 s) và **`readinessProbe` trên `/readyz`** chỉ pass sau khi model FP16 `channels_last` đã load và chạy xong warmup batch.
2. [02-gpu-classifier-keda-scaledobject.yaml](manifests/02-gpu-classifier-keda-scaledobject.yaml): KEDA `ScaledObject` scale theo Kafka `lagThreshold: "120"` (mỗi 5 s), kết hợp `cron` pre-warm `16:45–21:15` (3 replica) và `stabilizationWindowSeconds: 180` tránh thrashing.
3. [03-kueue-gpu-quota.yaml](manifests/03-kueue-gpu-quota.yaml): Kueue `ResourceFlavor` (`Tesla-T4`), `ClusterQueue` (`nominalQuota: 6`), 2 `LocalQueue` (`sorting-prod`, `retrain-batch`) và `PodDisruptionBudget` (`minAvailable: 1`).

---

## 7. Khi nó hỏng (4 tình huống đặc thù)

| # | Tình huống hỏng | Phát hiện bằng metric nào | Phản ứng & cô lập lỗi |
|---|---|---|---|
| 1 | **Lệch tải mega-hub (11.11 trạm HCM tăng đột biến)** làm 1 consumer partition nghẽn cục bộ | Kafka consumer lag từng partition > `200` msg hoặc shard imbalance > `1.25×` trong `10 s` | Phân mảnh theo `blake2b(parcel_id)` (imbalance `1.03×` từ S2) để mọi worker nhận tải đều nhau, không gắn cứng worker theo mã kho. |
| 2 | **Pod GPU `Running` nhưng chưa `Ready` trong lúc burst** (`T_cold = 25 s`) | `queue_depth > 120`, `ready < desired`, `/readyz` trả `503` | `readinessProbe` chặn Service gửi traffic tới pod đang khởi tạo; 2 pod thường trực + pre-warm 16:45 gánh tải trong lúc pod mới warmup. |
| 3 | **Sai lệch số học FP16 hoặc mờ ống kính camera** khiến phân loại sai cửa gạt | Canary shadow FP32 cho `agreement < 0.98` hoặc tỷ lệ dự đoán confidence < `0.65` vượt `3%` trong 1 phút | Đẩy các kiện confidence thấp sang cửa ngoại lệ (chụp lại/đọc barcode) và rollback bản model trên `InferenceService`. |
| 4 | **Tesla T4 quá nhiệt (thermal throttling) hoặc CUDA OOM** làm latency vọt qua SLO 120 ms | `p95 > 90 ms` liên tục `30 s` hoặc cảnh báo DCGM temp > `82 °C` / lỗi `Xid` OOM | Khóa `MAX_MICRO_BATCH = 32`, `cordon` node GPU lỗi, chuyển traffic sang replica khỏe còn lại và gọi node T4 dự phòng. |

---

## 8. Chi phí và phương án rẻ hơn

- **Chi phí hiện tại (Tesla T4 on-demand `$0.55 / GPU-giờ`):**
  - **Tối thiểu (`2` GPU × 24h):** `48 GPU-giờ/ngày` = `$26.40/ngày`.
  - **Đỉnh (`3` GPU × 24h):** `72 GPU-giờ/ngày` = `$39.60/ngày`.
  - **Thực tế theo lịch tải** (2 GPU trong 19.5h + 3 GPU trong 4.5h cao điểm ≈ `54.75`, làm tròn ~`52 GPU-giờ/ngày` hiệu dụng nếu tắt nhanh sau cao điểm): ~$28.60/ngày GPU + ~$12.00/ngày tầng CPU (`api-gateway`, `routing-writer`, Kafka) = **~$40.60/ngày**.
  - **Tổng request/ngày** (trung bình 1,500 req/s × 86,400 s = **129.6 triệu req/ngày**):
    $$\text{Chi phí} \approx \frac{\$40.60}{129{,}600 \text{ nghìn req}} \approx \mathbf{\$0.00031 / 1{,}000\text{ request}}$$

- **Phương án rẻ hơn (giảm ~45% chi phí GPU):**
  - Chuyển model sang **TensorRT INT8** (tăng thông lượng trên T4 thêm ~1.7–2× so với FP16, cho phép 1 GPU gánh được mức đỉnh thấp hơn) kết hợp chạy **`replicas_min = 1` on-demand + Spot/Preemptible T4 (`~$0.18/GPU-h`)** cho replica thứ 2–3 vào giờ cao điểm.
  - **Cái giá phải trả:**
    1. INT8 cần bộ calibration đại diện đủ điều kiện ánh sáng/nhãn kiện ở 100 trạm; nếu thiếu calibration dễ tụt dưới ngưỡng `agreement ≥ 0.98`.
    2. Spot instance có thể bị thu hồi đột ngột với thông báo 30 s — trùng với `T_cold = 25 s` nên nếu không có pre-warm sớm hoặc 1 GPU on-demand dư headroom, p95 latency sẽ vượt SLO 120 ms khi Spot bị thu hồi.
    3. Ở quy mô chỉ 2–3 T4 (~$28–$40/ngày), việc giữ cấu hình FP16 `dedicated` ổn định có chi phí rất thấp so với thiệt hại phân loại nhầm kiện hàng của 100 trạm.
