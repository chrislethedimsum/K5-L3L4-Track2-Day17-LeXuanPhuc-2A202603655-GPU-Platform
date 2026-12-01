# Bonus Section 2 · `gloo` All-Reduce & Ray Local Sharding

Chạy trên laptop macOS `Darwin 24.6.0` (`arm64`, 14 CPU cores, Python `3.12.16` trong `.venv`).

---

## 1. `torch.distributed` (`gloo` trên CPU) All-Reduce vs Công thức Ring (+2đ)

- **Script:** [bench_gloo_allreduce.py](bench_gloo_allreduce.py)
- **Kết quả raw:** [gloo_allreduce.json](../../results/bonus/gloo_allreduce.json)
- **Lệnh chạy:**
  ```bash
  .venv/bin/python submission/bonus/bench_gloo_allreduce.py
  ```
- **Cấu hình:** `PyTorch 2.15.0`, backend `gloo` qua loopback TCP (`GLOO_SOCKET_IFNAME=lo0`), `N ∈ {2, 3, 4}` process (`spawn`), kích thước tensor `S ∈ {4, 16, 64}` MB (`float32`), 5 warmup + 20 lần đo đồng bộ bằng `dist.barrier()`.
- **Hiệu chuẩn băng thông tham chiếu $B_{\text{ref}}$** từ điểm `N = 2, S = 64 MB`:
  $$B_{\text{ref}} = \frac{2(N - 1)}{N} \cdot \frac{S}{t} = \frac{1.0 \times 64\text{ MB}}{14.34\text{ ms}} = \mathbf{4{,}462.3\text{ MB/s}}$$

| $N$ (ranks) | $S$ (MB) | Hệ số ring $\frac{2(N-1)}{N}$ | Thời gian đo median (ms) | p95 (ms) | Dự đoán ring $\frac{2(N-1)}{N}\frac{S}{B_{\text{ref}}}$ (ms) | Tỷ lệ đo / lý thuyết | Băng thông hiệu dụng $B_{\text{eff}}$ (MB/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 4 | 1.00 | 1.38 | 2.57 | 0.90 | 1.54× | 2,892.9 |
| 2 | 16 | 1.00 | 2.96 | 3.58 | 3.59 | 0.82× | 5,412.9 |
| 2 | 64 | 1.00 | 14.34 | 15.01 | 14.34 | 1.00× | 4,462.3 |
| 3 | 4 | 1.33 | 2.03 | 4.85 | 1.20 | 1.70× | 2,623.7 |
| 3 | 16 | 1.33 | 7.52 | 7.64 | 4.78 | 1.57× | 2,836.8 |
| 3 | 64 | 1.33 | 26.24 | 28.88 | 19.12 | 1.37× | 3,252.2 |
| 4 | 4 | 1.50 | 3.70 | 5.37 | 1.34 | 2.75× | 1,622.1 |
| 4 | 16 | 1.50 | 11.42 | 12.16 | 5.38 | 2.12× | 2,101.8 |
| 4 | 64 | 1.50 | 38.65 | 43.23 | 21.51 | 1.80× | 2,483.6 |

**Giải thích sự sai lệch giữa số đo và công thức lý thuyết $2(N-1)/N \cdot S/B$:**
1. **Payload nhỏ (`4 MB`) bị chi phối bởi độ trễ ($\alpha$):** công thức $\frac{2(N-1)}{N}\frac{S}{B}$ bỏ qua độ trễ khởi tạo/đồng bộ vòng (`2(N-1) · α` + `dist.barrier()` qua loopback TCP), nên ở `N = 4, S = 4 MB` thời gian đo gấp `2.75×` lý thuyết. Khi tăng lên `64 MB`, tỷ lệ tiến dần về đường tiệm cận băng thông (`1.80×` ở `N=4`, `1.37×` ở `N=3`).
2. **Chia sẻ cùng NIC loopback & CPU trên 1 máy:** ở `N = 3, 4` tất cả process cùng đẩy/nhận qua `lo0` và tranh chấp bộ nhớ đệm L2/L3 + memory bus của cùng 1 chip, nên băng thông hiệu dụng mỗi link giảm từ `4,462 MB/s` (`N=2`) xuống `3,252 MB/s` (`N=3`) và `2,484 MB/s` (`N=4`), không giữ được hằng số $B_{\text{ref}}$ như cụm nhiều node mạng rời.

---

## 2. Viết lại Stage 5b (Sharding) bằng Ray local vs `multiprocessing` `spawn` (+1đ)

- **Script:** [bench_ray_shard.py](bench_ray_shard.py)
- **Kết quả raw:** [ray_shard.json](../../results/bonus/ray_shard.json)
- **Lệnh chạy:**
  ```bash
  .venv/bin/python submission/bonus/bench_ray_shard.py
  ```

| Chỉ số (`6,000` kiện, `4` workers) | `multiprocessing` (`spawn` + `Queue`, [distdata.py](../../lab/s2/distdata.py)) | `Ray local` (`ray 2.60.1`, `@ray.remote` + `ray.put`) |
|---|---|---|
| `processed_once` / `duplicates` / `missing` | `6,000` / `0` / `0` | `6,000` / `0` / `0` |
| `imbalance` | `1.03×` | `1.03×` |
| **Thời gian khởi tạo cụm (`ray.init`)** | — (nằm trong mỗi lần spawn) | **`4.036 s`** |
| **Lần chạy đầu tiên (cold total)** | **`1.097 s`** (median) | `4.591 s` (`4.036 + 0.555 s`) |
| **Lần chạy khi worker đã ấm (warm median)** | `1.097 s` (`[1.024, 1.097, 1.102] s`) | **`0.545 s`** (`[0.542, 0.574, 0.545] s`) — **nhanh hơn 2.01×** |
| Thời gian tính thuần trong mỗi worker | `0.527 – 0.561 s` | `0.495 – 0.538 s` |

**So sánh độ phức tạp & đánh đổi:**
- **Độ phức tạp code:** Với `multiprocessing`, lập trình viên phải tự chọn `ctx = mp.get_context("spawn")`, tạo `ctx.Queue()`, khởi tạo `ctx.Process`, gọi `start()`, `out.get()` và `join()`, đồng thời tự đảm bảo không truyền hàm `lambda` hay dữ liệu không pickle được. Với `Ray`, chỉ cần `@ray.remote`, `ray.put(ids)` (đưa danh sách vào Plasma shared-memory object store một lần để các worker đọc zero-copy thay vì pickle/gửi lặp lại 4 lần qua pipe), rồi `ray.get(...)`.
- **Đánh đổi hiệu năng:** Với **1 lượt chạy đơn lẻ (one-shot)** trên laptop, `ray.init()` mất `4.04 s` để dựng GCS/raylet/worker pool nên chậm hơn `mp.spawn` (`1.10 s`). Nhưng với **hệ thống phục vụ nhiều lượt liên tiếp (serving / batch lặp lại)**, worker của Ray sống sẵn và đọc từ object store không tốn chi phí spawn + serialize lại (~`0.55 s` thoát được phần ~`0.55 s` startup của `mp.spawn`).
