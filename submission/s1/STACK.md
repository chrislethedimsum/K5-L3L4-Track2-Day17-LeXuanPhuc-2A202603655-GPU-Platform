# Stack GPU · Section 1

Số liệu lấy trực tiếp từ [results/env.json](../../results/env.json) trên Google Colab (T4 GPU).

## Chuỗi phần cứng → framework trên máy đo

```text
[Phần cứng GPU & Host]
  GPU: NVIDIA Tesla T4 · 15360 MiB VRAM · Turing · Compute Capability 7.5 (sm_75) · FP16 Tensor Cores
  Host: x86_64 · 2 vCPU · Linux 6.6.159+
        │
        ▼  (PCIe / Kernel space)
[NVIDIA Driver]
  Driver 580.82.07 (libcuda.so — giao tiếp trực tiếp với GPU)
        │
        ▼  (User-space CUDA Runtime & thư viện toán học)
[CUDA Toolkit & cuDNN]
  CUDA Runtime 13.0 (torch_cuda: "13.0")
  cuDNN 92800 (v9.28.0 — nhân chập Conv2d, hỗ trợ Tensor Core & channels_last)
        │
        ▼  (Framework & Python runtime)
[PyTorch & Python]
  PyTorch 2.14.1+cu130 · Python 3.13.16 · cuda_available: true
```

## Trả lời 2 câu hỏi

1. **Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?**
   - Lỗi nằm ở ranh giới **CUDA Runtime ↔ NVIDIA Driver** (tầng Driver API / User-space driver `libcuda.so`).
   - Khi CUDA Runtime trong wheel PyTorch yêu cầu driver version tối thiểu cao hơn driver đang cài trên máy, lời gọi khởi tạo CUDA (ví dụ `torch.cuda.is_available()` hoặc `torch.empty(..., device="cuda")`) thất bại với lỗi `cudaErrorInsufficientDriver` (*"CUDA driver version is insufficient for CUDA runtime version"*). Lỗi này không do code Python hay model mà do lệch tương thích ngược giữa CUDA Runtime và Kernel/Driver phía dưới.

2. **Một image chỉ build cho `sm_90` chạy trên GPU của bạn sẽ ra sao?**
   - GPU của máy đo là **Tesla T4** có kiến trúc Turing với compute capability **`7.5` (`sm_75`)**, trong khi `sm_90` là Hopper (H100).
   - Mã máy SASS biên dịch riêng cho `sm_90` không tương thích ngược xuống `sm_75` (tập lệnh và thanh ghi kiến trúc mới hơn không chạy được trên Turing). Nếu image chỉ chứa SASS cho `sm_90` (không kèm PTX tương thích hoặc dùng lệnh đặc thù `sm_90`), khi kernel GPU khởi chạy PyTorch sẽ báo `RuntimeError: CUDA error: no kernel image is available for execution on the device` (`cudaErrorNoKernelImageForDevice`).
