# AI Runtime

Bộ chạy cục bộ cho ba tác vụ. [Clef](clef/) trả lời câu hỏi có cấu trúc về văn bản và hình ảnh. [TinyASR](tinyasr/) nhận dạng tiếng Việt từ WAV hoặc luồng âm thanh. [VieNeu TTS](vieneu-tts/) đọc văn bản tiếng Việt với 25 giọng có sẵn.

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

| Thành phần | Phần cứng | Đầu vào và đầu ra |
|---|---|---|
| [Clef](clef/README.md) | Apple Silicon qua Metal hoặc Windows x64 qua NVIDIA CUDA | HTTP trên `127.0.0.1:8914/v1/systemone` |
| [TinyASR](tinyasr/README.md) | CPU, Accelerate và Core ML trên Mac | WAV hoặc PCM float32 → văn bản và mốc thời gian |
| [VieNeu v3 Turbo](vieneu-tts/README.md) | Apple Silicon qua NEON, Metal, Accelerate và Core ML | Văn bản → WAV mono 48 kHz hoặc luồng PCM |

## Dùng trên Apple Silicon

Cần Rust, Xcode Command Line Tools, Python 3, uv và curl. Các lệnh dưới đây chạy từ thư mục gốc. Chỉ cần cài thành phần muốn dùng. Lần cài đầu cần mạng. Trọng số, thư mục build và môi trường Python được giữ trên máy.

### Tạo tiếng nói rồi nhận dạng lại

```sh
./vieneu-tts/setup.sh
./vieneu-tts/speak -v "Hải Đăng" "Chào bạn, hôm nay bạn thế nào?" -o chao.wav
./tinyasr/build-native.sh
./tinyasr/target/release/clef-asr --text chao.wav
```

Dùng `./vieneu-tts/speak --start` để giữ mô hình trong RAM giữa các lượt đọc và `./vieneu-tts/speak --stop` để dừng. Lệnh `./tinyasr/build-apple.sh` chuẩn bị thêm phần đầu của bộ nhận dạng cho Metal và Neural Engine.

[Báo cáo trên Mac mini M4](vieneu-tts/benchmarks/m4-interleaved/README.md) ghi lại 105 lượt đo và 5 lần khởi động. Với giọng Hải Đăng, câu dài 5,12 giây được tạo trong 359 ms ở trung vị sau khi nạp mô hình.

### Chạy máy chủ Clef

Trên macOS 26 trở lên, dùng Hugging Face CLI để tải [checkpoint MLX 4-bit](https://huggingface.co/mlx-community/clef-flash-4bit) khoảng 6,2 GB. Có thể bỏ qua bước tải nếu đã có checkpoint trong `clef/model/`.

```sh
hf download mlx-community/clef-flash-4bit --revision b5adbe2c3a95200d4bf04a0727c8ec457157d5e1 --local-dir clef/model
cargo build --manifest-path clef/Cargo.toml --release --locked
./clef/target/release/clef clef/model
```

[Xem mẫu JSON và hướng dẫn Windows CUDA](clef/README.md). Mã máy chủ trong [server/clef.rs](server/clef.rs) chỉ phục vụ Clef. TinyASR và VieNeu có thể chạy độc lập.

## Mã nguồn và giấy phép

- Clef kế thừa mã từ [inferrax](https://github.com/erfanzar/inferrax). [Giấy phép MIT](clef/LICENSE) đi kèm cả phần mã Clef đã chuyển sang các thư mục chung.
- TinyASR tải bản upstream theo commit và kiểm tra SHA-256 trước khi áp dụng [bản vá](tinyasr/accelerate.patch). Xem [giấy phép upstream](tinyasr/LICENSE.upstream).
- [VieNeu](vieneu-tts/models.json) và các thành phần liên quan có phiên bản trọng số riêng. Xem tài liệu của từng dự án trước khi phân phối mô hình.
