# Kết quả thực nghiệm Cụm Worker & Autoscaler · Section 2

Môi trường đo: laptop macOS `Darwin 24.6.0` (`arm64`, 14 cores, Python `3.12.16`, start method bắt buộc `spawn`), `n_workers = 8` ([local.json](../../results/local.json), [s2.json](../../results/s2.json)).  
Dự đoán ban đầu được lưu và commit trước khi đo tại [predictions.yaml](predictions.yaml) (commit `42d1c5e`).

---

## 1. Dự đoán vs Số đo Matrix (`n = 8`)

Số liệu lấy từ [matrix.json](../../results/s2/matrix.json) (đơn vị thời gian: giây, speed-up so với `sequential`).

| Workload | Mode | Dự đoán | Thực đo (s) | Speed-up đo | Chênh lệch & Giải thích |
|---|---|---:|---:|---:|---|
| **W1** (`route_cost`, thuần Python) | `sequential` | 1.00× | 1.2465 | 1.00× | — |
| **W1** | `threads` | 1.0× | 1.2170 | **1.02×** | Khớp dự đoán: mã Python thuần giữ **GIL**, 8 thread không chạy song song byte-code trên CPU được. |
| **W1** | `processes` | 5.5× | 0.2521 | **4.95×** | Gần dự đoán (thấp hơn 0.55×): 8 process chạy song song thật, nhưng `spawn` phải khởi động interpreter, import lại module và pickle 16 task. |
| **W1** | `async` | 1.0× | 1.2156 | **1.03×** | Khớp dự đoán: `async` chạy trên 1 thread event loop, tác vụ CPU thuần không `await` nên chặn toàn bộ loop. |
| **W2** (`sha256`, thư viện C) | `sequential` | 1.00× | 0.7940 | 1.00× | — |
| **W2** | `threads` | 5.0× | 0.1155 | **6.88×** | **Nhanh hơn dự đoán** (+1.88×): `hashlib.sha256` bằng C **nhả GIL**, nên 8 thread dùng được đa nhân mà gần như không tốn chi phí khởi tạo process như `spawn`. |
| **W2** | `processes` | 5.0× | 0.1831 | **4.34×** | **Chậm hơn `threads`** (và thấp hơn dự đoán 0.66×): tổng thời gian tính tuần tự chỉ `0.79 s`, nên chi phí cố định khởi tạo 8 process theo `spawn` (~`0.07 s`) chiếm tỷ trọng lớn khi workload ngắn. |
| **W2** | `async` | 1.0× | 0.7921 | **1.00×** | Khớp dự đoán: chạy đồng bộ trên 1 luồng trong event loop. |
| **W3** (`remote_call`, IO 60 ms) | `sequential` | 1.00× | 5.9521 | 1.00× | — |
| **W3** | `threads` | 7.5× | 0.7551 | **7.88×** | Nhanh hơn nhẹ so với dự đoán: IO socket nhả GIL, 96 task / 8 worker × 60 ms ≈ `0.72 s`, overhead thread rất nhỏ. |
| **W3** | `processes` | 6.5× | 0.8483 | **7.02×** | Nhanh hơn nhẹ so với dự đoán: đạt ~7× nhờ 8 worker chờ IO song song, nhưng vẫn chậm hơn `threads`/`async` ~`0.09 s` do chi phí `spawn`. |
| **W3** | `async` | 7.8× | 0.7589 | **7.84×** | Khớp dự đoán: `asyncio.Semaphore(8)` giữ đúng 8 request đồng thời trên 1 thread, hầu như không tốn RAM/overhead tạo thread hay process. |

---

## 2. Đường cong Scaling W1 & Định luật Amdahl

Số đo từ [scale_w1_processes.json](../../results/s2/scale_w1_processes.json) (`w1`, `processes`, `spawn`):

| `n` | Thời gian (s) | Speed-up `S(n)` | Hiệu suất `S(n)/n` | `s` suy ra theo từng điểm |
|---:|---:|---:|---:|---:|
| 1 | 1.4095 | 1.00× | 100.0% | — |
| 2 | 0.7100 | 1.99× | 99.3% | 0.0074 |
| 4 | 0.3862 | 3.65× | 91.2% | 0.0320 |
| 8 | 0.2417 | 5.83× | 72.9% | 0.0531 |

Fit bình phương tối thiểu theo công thức Amdahl $S(n) = \frac{1}{s + (1-s)/n}$ (trên $n \in \{2, 4, 8\}$):
- **Hệ số phần tuần tự:** **`s = 0.0383` (~3.83%)**
- **Ngưỡng tăng tốc lý thuyết tối đa:** $1/s \approx 26.1\times$

**Ý nghĩa:** Mặc dù 16 bài toán W1 độc lập nhau về logic, dưới `spawn` vẫn tồn tại phần không song song được (khởi tạo pool, spawn các Python process mới, import lại module, pickle/truyền tham số và thu kết quả về process chính). Khi tăng từ `n = 4` lên `n = 8`, chi phí cố định này và việc chỉ có 16 task (mỗi worker chỉ nhận 2 task ở `n=8`) kéo hiệu suất từ **91.2%** xuống **72.9%**. Nếu tầng tiền xử lý trong S3 dùng code Python thuần đa process, kích thước batch/task phải đủ lớn để thời gian tính vượt xa chi phí IPC/spawn.

---

## 3. Chia dữ liệu (`shard.py`)

Từ [shard.json](../../results/s2/shard.json) (`6,000` kiện, `4` process):
- **Hai lỗi ban đầu đã sửa:** (1) `shard_key` chỉ lấy tiền tố kho (`HCM`, `HN`, ...), làm 70%+ kiện dồn vào 2 kho lớn; (2) `hash(key)` bị ngẫu nhiên hóa theo từng process (`PYTHONHASHSEED`) khiến các process `spawn` chia khác nhau, gây mất/trùng kiện.
- **Sau khi sửa** (dùng toàn bộ `parcel_id` làm khóa và `hashlib.blake2b` 64-bit):
  - `processed_once`: **6,000 / 6,000** · `duplicates`: **0** · `missing`: **0**
  - Phân bố theo rank: `{0: 1525, 1: 1447, 2: 1481, 3: 1547}`
  - **Imbalance:** **`1.03×`** (đạt yêu cầu $\le 1.25\times$), chạy trong `0.637 s`.

---

## 4. So sánh Autoscaler: `policy_cpu` vs `policy_queue`

### 4.1. Kết quả trên cấu hình thực tế của bài (`T_cold = 0.3036 s` từ S1, `seed = 1753`)

Lấy từ [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json) và [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json) (tổng `2,480` request):

| Chỉ số | `policy_cpu` (HPA kiểu CPU) | `policy_queue` (theo hàng đợi) |
|---|---:|---:|
| **p95 wait (s)** | **226.0 s** | **2.0 s** |
| **Tỷ lệ vi phạm SLO (> 2s)** | **96.85%** | **0.04%** |
| **Worker-seconds** | 312 | 635 |
| **Late task-seconds** | 284,543 | 1.0 |
| **Tổng chi phí (`ws + 0.2 × late`)** | **57,220.6** | **635.2** (giảm **90.1×**) |
| **Số lần scale** | 0 | 12 |

**Tại sao `policy_cpu` thất bại hoàn toàn?**  
Worker trong bài là **IO-bound** (`CPU_PER_BUSY = 0.15`): ngay cả khi 1 worker chạy 100% công suất (8 req/s) và hàng đợi dồn lên tới **1,884 request**, mức CPU đo được chỉ đạt tối đa **15%** — thấp hơn nhiều ngưỡng mục tiêu **60%** của `policy_cpu`. Do đó HPA giữ nguyên `1` worker từ đầu đến cuối (`scale_changes = 0`) và mất hơn 300 giây mới xả hết hàng đợi.

### 4.2. Kiểm tra độ nhạy khi `T_cold` lớn (`10 s` và `40 s`) trên các seed công khai

`policy_queue` ước lượng tốc độ đến $\lambda$ bằng EWMA + độ dốc tăng tải, trừ phần việc mà các worker `starting` sẽ gánh sau `cold_s` để tránh đếm trùng, và giữ cửa sổ ổn định trước khi scale down:

| Seed / `T_cold` | Chi phí tham chiếu | `policy_cpu` | `policy_queue` | p95 (`queue`) | So với tham chiếu |
|---|---:|---:|---:|---:|---:|
| `11 / 10 s` | 886.6 | 33,202.2 | **650.0** | 1.0 s | **0.73×** |
| `11 / 40 s` | 9,108.2 | 33,202.2 | **7,881.8** | 27.0 s | **0.87×** |
| `12 / 10 s` | 1,223.6 | 36,410.8 | **871.6** | 5.0 s | **0.71×** |
| `12 / 40 s` | 9,578.2 | 36,410.8 | **8,354.0** | 28.0 s | **0.87×** |
| `13 / 10 s` | 776.8 | 19,536.8 | **540.4** | 2.0 s | **0.70×** |
| `13 / 40 s` | 6,558.6 | 19,536.8 | **5,467.6** | 25.0 s | **0.83×** |

Khi `T_cold` tăng từ `0.3 s` lên `40 s`, p95 wait không thể giữ dưới 2 s chỉ nhờ scale phản ứng mà phụ thuộc vào mức **pre-warm headroom** ($\lambda \cdot T_{\text{cold}}$) — đây là đầu vào trực tiếp cho thiết kế sizing ở Phần 3.
