# Clef

![Clef trên M4. Khi dùng lại 674 trong 951 token, thời gian phía máy chủ giảm từ 4,238 xuống 1,340 giây.](../docs/figures/clef.svg)

**Khi đổi câu hỏi, giữ nguyên phần mô tả chung ở đầu `state`.** Clef giữ trạng thái của yêu cầu gần nhất. Nếu có ảnh, nội dung và vị trí ảnh cũng phải khớp. Trong phản hồi, xem `usage.cached_tokens` để biết số token được dùng lại và `usage.latency_ms` để biết thời gian xử lý trên máy chủ. Dùng `POST /v1/cache/clear` để xóa trạng thái giữa hai phép đo.

[Quy trình đo trên Metal](../docs/README.md#clef) · [Dữ liệu 12 cặp yêu cầu](../docs/data/clef.json) · [Điều kiện chọn kernel CUDA](../README.md#cuda)

Clef chạy mô hình **clef-flash** bản MLX 4-bit. Mô hình nhận trạng thái, ảnh và câu hỏi, rồi trả về các lựa chọn kèm độ chắc chắn. Cùng một thư mục trọng số dùng được cho cả hai nền tảng.

Để chuyển giọng nói tiếng Việt thành văn bản trên Apple Silicon, xem [TinyASR và VieNeu](../tinyasr/README.md). Công cụ này chạy độc lập khi Clef tắt.

## Chạy trên Mac

Dùng Apple Silicon và macOS 26 trở lên. Phần tính toán nặng chạy trên GPU qua Metal.

```sh
cargo build --release --locked
target/release/clef model
```

## Chạy trên Windows với NVIDIA

Bản Windows x64 dùng GPU số 0. Đã thử trên RTX 4060 8 GB, driver 616.64 và CUDA Toolkit 13.2.1. Chạy `run.cmd` từ thư mục dự án sau khi build. Có thể truyền cổng khác bằng `run.cmd 8915`.

Để build từ mã nguồn, mở **x64 Native Tools Command Prompt for VS 2022** với Rust MSVC 1.89 trở lên, CUDA Toolkit 13.2 (gồm nvcc, cuRAND và cuBLAS) và LLVM. Điều chỉnh đường dẫn LLVM nếu cần.

```bat
set "CUDA_TOOLKIT_PATH=%CUDA_PATH%"
set "LIBCLANG_PATH=C:\Program Files\LLVM\bin"
set "PATH=%CUDA_TOOLKIT_PATH%\bin\x64;%CUDA_TOOLKIT_PATH%\bin;%LIBCLANG_PATH%;%PATH%"
cargo build --release --locked
run.cmd
```

Clef dùng [cuda-core của NVIDIA](https://github.com/NVIDIA/cuda-rust/tree/main/cuda-core) để quản lý bộ nhớ và gọi kernel. `nvcc` biên dịch CUDA C++ thành PTX cho compute capability 8.9. Trọng số lõi giữ nguyên dạng MLX 4-bit trên GPU.

- Với mỗi đoạn tối đa 128 token, kernel `u4_gemm` giải nén từng nhóm 64 trọng số ngay trong bộ nhớ chia sẻ của GPU và nhân bằng Tensor Core. Các phép chiếu chỉ có 32 đầu ra vẫn dùng cuBLAS.
- Với đoạn dài hơn, Clef giải nén từng ma trận một lần cho cả đoạn rồi gọi cuBLAS. Cả hai cách đều dùng đầu vào FP16 và tích lũy FP32.
- Bộ mã hóa ảnh dùng cuBLAS với FP32 và dùng lại bộ đệm giữa các tầng. Windows đọc PNG, JPEG và WebP. Ảnh lớn và ngữ cảnh dài cần thêm VRAM.
- Ở phần ra quyết định, Clef xử lý các lựa chọn của nhiều câu hỏi cùng lúc. Với mỗi đầu attention rộng 64 chiều, kernel CUDA tính điểm, softmax và tổng có trọng số trong một lượt cho tất cả các đầu. Các phép chiếu BF16 có từ 1 đến 4 hàng và ít nhất 64 đầu vào dùng chung trọng số giữa các hàng trong một warp.

## Kiểm thử

`cargo test --release --locked` chạy các kiểm thử nhỏ trên GPU. Khi đã có `model/`, chạy `cargo test --release --locked -- --include-ignored` để kiểm tra thêm API, đầu vào dài hơn 512 token, ảnh và bộ nhớ đệm với mô hình thật.

## API

Server chỉ lắng nghe trên máy cục bộ. Cổng mặc định là 8914. Gửi yêu cầu bằng `POST http://127.0.0.1:8914/v1/systemone`.

```json
{
  "model": "clef-flash",
  "state": "Phòng tối, không có ai, loa im lặng.",
  "questions": {
    "bat_man_hinh": { "type": "noul", "instructions": "Có nên bật màn hình không?" },
    "trang_thai": {
      "type": "choice",
      "instructions": "Căn phòng đang thế nào?",
      "criteria": { "vang": "Không có ai", "ngu": "Có người đang ngủ", "thuc": "Có người đang thức" }
    }
  }
}
```

| `type` | Trả về | `criteria` |
|---|---|---|
| `noul` | xác suất câu trả lời là "đúng" (0 đến 1) | không cần |
| `choice` | một lựa chọn, độ chắc chắn, xác suất từng lựa chọn | object: tên → mô tả |
| `score` | điểm trên thang, độ chắc chắn | mảng mô tả, từ thấp đến cao |

Ảnh gửi kèm trong `images`, dạng base64.

## Mô hình

Xem [cách tải checkpoint](../README.md#chạy-máy-chủ-clef) vào `model/` (6,2 GB). Clef sử dụng [clef-flash](https://huggingface.co/Cloudflare/clef-flash) của Cloudflare, bản MLX 4-bit, giấy phép Apache 2.0. Bản thử nghiệm dùng revision `b5adbe2c3a95200d4bf04a0727c8ec457157d5e1`.

## Cấu trúc

| Chỗ | Việc |
|---|---|
| `../server/clef.rs` | Nhận yêu cầu trên 127.0.0.1 |
| `src/clef.rs`, `src/clef_gpu.rs`, `../gpu-core/metal/clef.*` | Đọc câu hỏi, phần đưa ra quyết định |
| `src/qwen35.rs`, `../gpu-core/metal/backbone.*` | Lõi mô hình (32 tầng) |
| `src/vision.rs`, `../gpu-core/metal/vision.*` | Đọc ảnh |
| `src/cuda.rs`, `src/*/cuda.rs`, `../gpu-core/cuda/` | Bộ nhớ GPU, các bước suy luận và kernel CUDA |
| `src/checkpoint.rs` | Đọc file trọng số |

## Nguồn

Cắt gọn từ [inferrax](https://github.com/erfanzar/inferrax) của Erfan Zare Chavoshi, giấy phép MIT (xem `LICENSE`).
