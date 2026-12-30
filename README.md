![AI Runtime — Rust, Metal, NEON, CUDA. Dạng sóng của mẫu Hải Đăng dài 2,88 giây.](docs/figures/runtime.svg)

**Cắt 2,90 giây khỏi một lượt hỏi Clef.** Trên Mac mini M4, cùng ba câu hỏi mất **4,238 giây** khi xóa cache và **1,340 giây** khi dùng lại 674 token. Với ngữ cảnh ngắn hơn, cũng kỹ thuật ấy chỉ tiết kiệm 0,28 giây.

Ba chương trình Rust chạy cục bộ cho tổng hợp tiếng Việt, nhận dạng giọng nói và trả lời câu hỏi có cấu trúc. Bên dưới là các phép đo để chọn cấu hình theo từng tác vụ.

| Bạn cần làm gì? | Chọn đường chạy nào? | Bằng chứng |
|---|---|---|
| [Đọc tiếng Việt liên tục](vieneu-tts/) | Giữ VieNeu trong RAM, giải mã song song | [5,12 giây tiếng nói trong 359 ms](#vieneu) |
| [Chép lời một tệp ngắn](tinyasr/) | CPU nếu mỗi lần mở một tiến trình | [72 ms tới dòng chữ đầu](#tinyasr) |
| [Hỏi tiếp về cùng trạng thái](clef/) | Giữ tiền tố trên GPU, chấm lại các lựa chọn | [Giảm 68,4% ở mẫu 951 token](#clef) |

**Máy thử** · Mac mini M4 · 16 GiB · macOS 26.5.2 · bản release · trung vị. [Chạy thử](#chạy-trên-apple-silicon) · [Dữ liệu và cách đo](docs/) · [Mã CUDA cho Windows](#cuda)

<a id="vieneu"></a>

## 01 · VieNeu TTS — 80 ms tới khối đầu, 359 ms tới cuối câu

> Xin chào, mình là Hải Đăng. Bạn đang nghe bản thử nghiệm mới, được tạo trực tiếp trên máy Mac mini.

![Câu vừa, cùng văn bản. Rust hoàn tất trong 359 ms so với 591 ms của ONNX gốc. RSS đỉnh lần lượt là 306 MiB và 896 MiB.](docs/figures/tts.svg)

**Lợi thế lớn nhất nằm ở phần còn lại của câu.** ONNX gốc trả khối đầu sau 76 ms, sớm hơn Rust 4 ms. Rust hoàn tất sớm hơn khoảng 231 ms (359,4 so với 590,7 ms) và dùng ít hơn khoảng 66% RAM đỉnh. Hai bản trả khối đầu dài khác nhau, lần lượt 320 và 160 ms âm thanh. ONNX tạo 4,96 giây âm thanh. Rust tạo 5,12 giây, tương đương **14,2 lần tốc độ phát**.

![Luồng sinh mã gửi tối đa hai khối chờ sang luồng giải mã MOSS, xuất PCM 48 kHz.](docs/figures/pipeline.svg)

- **Lúc bắt đầu**, [hàng đợi](vieneu-tts/native/src/pipeline.rs) gửi ngay khi đủ hai khung. Từ khối sau, MOSS nhận tối đa sáu khung mỗi lần. Trong lúc giải mã, luồng còn lại sinh mã cho khối kế tiếp.
- **Khi lặp nguyên câu**, [bộ dự đoán](vieneu-tts/native/src/draft.rs) chỉ đề xuất khi hai mã đầu trùng với lịch sử hoặc mẫu giọng. Mô hình chính kiểm tra tối đa bốn hàng một lượt. Nếu sai, nó giữ mã vừa sửa và bỏ phần dự đoán phía sau. Cùng câu trên, cùng seed, bật dự đoán giảm thời gian từ 357 xuống 326 ms.
- **Khi cần phản hồi dưới 100 ms**, chỉ 9/15 lượt đổi câu đạt mốc này. Lượt chậm nhất mất 217 ms. Đo tại socket nội bộ, chưa gồm mạng và loa.

[Phân bố 15 lượt](vieneu-tts/README.md#độ-trễ-khối-đầu) · [105 lượt đo và 5 lần khởi động](vieneu-tts/benchmarks/m4-interleaved/) · [Kernel INT8](kernels/quantization/vieneu.rs)

<a id="tinyasr"></a>

## 02 · TinyASR — chọn CPU cho một tệp, ANE cho cả loạt

![Trên M4, CPU mất 72,1 ms từ khởi động tới dòng đầu. Khi đã nạp, cấu hình ANE nhận dạng cặp WAV trong 68,8 ms.](docs/figures/asr.svg)

**Nếu chạy CLI một lần để chép lời mẫu Mai Anh 3,28 giây**, CPU trả văn bản sau 72,1 ms. Riêng bước nạp mô hình ở cấu hình ANE đã mất 91,6 ms.

**Nếu giữ tiến trình và đọc nhiều tệp**, cấu hình ANE xử lý cặp Mai Anh + Hải Đăng dài 6,16 giây trong 68,8 ms, giảm 14,3% thời gian so với CPU. Core ML chỉ chạy [phần đầu Zapformer](kernels/convolution/tinyasr.py). Phần còn lại của encoder, phát hiện giọng nói và giải mã vẫn chạy trên CPU.

Hai cột đo hai công việc khác nhau. So các thiết bị **trong cùng một cột**. Cả hai tệp dùng giọng tổng hợp. Mỗi cấu hình dùng bốn luồng CPU và beam 4. Bộ đo kiểm tra từng bản chép lời, bỏ qua dấu câu và chữ hoa.

[Hai WAV đầu vào](tinyasr/examples/) · [Mã đóng gói INT4 cho SDOT](kernels/quantization/tinyasr.rs) · [Dữ liệu từng lượt](docs/data/tinyasr.json)

<a id="clef"></a>

## 03 · Clef — giữ nguyên căn phòng, đổi câu hỏi

Lượt đầu hỏi đèn có bật không. Lượt đo hỏi cùng lúc phòng đang ở trạng thái nào, sáng bao nhiêu và có ai ở đó không. Clef chấm trực tiếp các lựa chọn, sinh **0 token đầu ra**.

![Xóa cache và dùng lại tiền tố. Độ trễ giảm 17,5% với 327 token và 68,4% với 951 token.](docs/figures/clef.svg)

Vì sao hai thanh xanh gần bằng nhau? Sau khi khôi phục [trạng thái đã lưu](clef/src/clef.rs#L765-L838), cả hai lượt đều còn **277 token** phải tính. Clef tính lại bốn token cuối phần mô tả vì văn bản nối thêm có thể làm thay đổi cách tách token.

Mẫu dài lặp một câu mô tả bàn ghế 78 lần để cô lập ảnh hưởng của độ dài. Mỗi trường hợp có sáu cặp đo trên Metal. Kết quả trả lời trùng nhau sau khi xóa và khi dùng lại cache. Thời gian chỉ tính lượt hỏi tiếp theo, chưa gồm lượt tạo cache.

[Đầu vào và số đo](docs/data/clef.json) · [Mã kiểm chứng](docs/bench_clef.py) · [HTTP API](server/clef.rs)

<a id="cuda"></a>

### Điểm chuyển trên NVIDIA CUDA

Ở một phép chiếu 4-bit hợp lệ của Clef, chỉ cần tăng từ **128 lên 129 hàng** là đường tính có thể thay đổi. Đây là [điều kiện trong mã CUDA](clef/src/qwen35/cuda.rs), chưa có số đo NVIDIA trong báo cáo M4.

```mermaid
flowchart LR
    A["Ma trận đầu vào<br/>m hàng, k cột"] --> B{"m ≤ 128 và n chia hết cho 64?"}
    B -->|Có| C["u4_gemm<br/>Giải nén từng nhóm 64 trọng số"]
    C --> D["Tensor Core<br/>Tích lũy FP32"]
    B -->|Không| E["Giải nén cả ma trận<br/>một lần cho đoạn này"]
    E --> F["cuBLAS<br/>Tích lũy FP32"]
```

Ở đây `k` phải chia hết cho 64 và `n` là số đầu ra. Ví dụ, phép chiếu 32 đầu ra luôn đi qua cuBLAS, kể cả với một hàng. [Kernel CUDA](kernels/quantization/clef.cuh) · [Hướng dẫn build trên Windows](clef/README.md#chạy-trên-windows-với-nvidia)

## Chạy trên Apple Silicon

Cần Rust, Xcode Command Line Tools, Python 3, uv và curl. Clone toàn bộ repo để giữ đường dẫn giữa các thư mục. Các lệnh dưới đây chạy từ thư mục gốc. Chỉ cần cài thành phần muốn dùng. Lần cài đầu cần mạng. Trọng số, thư mục build và môi trường Python được giữ trên máy.

### Tạo tiếng nói rồi nhận dạng lại

```sh
./vieneu-tts/setup.sh
./vieneu-tts/speak -v "Hải Đăng" "Chào bạn, hôm nay bạn thế nào?" -o chao.wav
./tinyasr/build-native.sh
./tinyasr/target/release/clef-asr --text chao.wav
```

Dùng `./vieneu-tts/speak --start` để giữ mô hình trong RAM giữa các lượt đọc và `./vieneu-tts/speak --stop` để dừng. Lệnh `./tinyasr/build-apple.sh` chuẩn bị thêm phần đầu của bộ nhận dạng cho Metal và Neural Engine.

### Chạy máy chủ Clef

Trên macOS 26 trở lên, dùng Hugging Face CLI để tải [checkpoint MLX 4-bit](https://huggingface.co/mlx-community/clef-flash-4bit) khoảng 6,2 GB. Có thể bỏ qua bước tải nếu đã có checkpoint trong `clef/model/`.

```sh
hf download mlx-community/clef-flash-4bit --revision b5adbe2c3a95200d4bf04a0727c8ec457157d5e1 --local-dir clef/model
cargo build --manifest-path clef/Cargo.toml --release --locked
./clef/target/release/clef clef/model
```

[Xem mẫu JSON và hướng dẫn Windows CUDA](clef/README.md). Mã máy chủ trong [server/clef.rs](server/clef.rs) chỉ phục vụ Clef. TinyASR và VieNeu có thể chạy độc lập.

<details>
<summary>Cấu trúc mã nguồn</summary>

```text
ai-runtime/
├── gpu-core/
│   ├── cuda/
│   ├── metal/
│   └── cpu/
├── kernels/
│   ├── attention/
│   ├── quantization/
│   ├── matmul/
│   └── convolution/
├── clef/
├── tinyasr/
├── vieneu-tts/
└── server/
```

Mỗi ứng dụng có Cargo manifest, tệp khóa và thư mục build riêng. Hãy clone cả repo để các đường dẫn đến mã ở `gpu-core/`, `kernels/` và `server/` được giữ nguyên.

</details>

## Mã nguồn và giấy phép

- Clef kế thừa mã từ [inferrax](https://github.com/erfanzar/inferrax). [Giấy phép MIT](clef/LICENSE) đi kèm cả phần mã Clef đã chuyển sang các thư mục chung.
- TinyASR tải bản upstream theo commit và kiểm tra SHA-256 trước khi áp dụng [bản vá](tinyasr/accelerate.patch). Xem [giấy phép upstream](tinyasr/LICENSE.upstream).
- [VieNeu](vieneu-tts/models.json) và các thành phần liên quan có phiên bản trọng số riêng. Xem tài liệu của từng dự án trước khi phân phối mô hình.
