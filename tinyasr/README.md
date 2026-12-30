# TinyASR tiếng Việt trên Apple Silicon

![TinyASR trên M4 với bốn luồng. CPU trả dòng đầu sớm nhất, ANE xử lý cặp WAV nhanh nhất khi đã nạp.](../docs/figures/asr.svg)

**Một lệnh, một tệp ngắn** · Với mẫu Mai Anh dài 3,28 giây, dùng `--device cpu` để giảm thời gian khởi động.

**Nhiều tệp trong cùng một lệnh** · Trên cặp Mai Anh và Hải Đăng, `--device ane` giảm thời gian xử lý mỗi cặp sau khi nạp từ 80,2 xuống 68,8 ms. Kết quả này chưa cho biết tốc độ khi nhận lời nói trực tiếp.

[Quy trình đo](../docs/README.md#tinyasr) · [Kết quả gốc](../docs/data/tinyasr.json)

Chạy nhận dạng tiếng Việt ngoại tuyến, độc lập với Clef. Mặc định dùng CPU. Trên Apple Silicon có thể dùng Metal hoặc Apple Neural Engine (ANE) qua Core ML. Có thể nhận WAV do VieNeu v3 Turbo tạo ra hoặc đọc thẳng từng khối âm thanh từ VieNeu. Chương trình không mở cổng mạng, không tự bật micro.

## Chạy trên máy đã cài

Từ thư mục `tinyasr`, đọc một hoặc nhiều tệp WAV trong một lần nạp model.

```sh
./target/release/clef-asr --text examples/mai-anh.wav examples/hai-dang.wav
./target/release/clef-asr examples/mai-anh.wav
```

Lệnh thứ hai in JSON với nội dung và thời điểm bắt đầu, kết thúc từng từ tính bằng giây. Mặc định dùng beam 4. Thêm `--fast` để dùng beam 1 và giảm số lần giải mã lại khi nghe trực tiếp. Chế độ này có thể giảm độ chính xác. Dùng `--threads 2` nếu cần dành CPU cho ứng dụng khác. Đặt cờ trước tên tệp.

Đầu vào WAV có thể là PCM số nguyên hoặc float32, 1–8 kênh, 8–192 kHz. Chương trình đọc theo khối và trộn các kênh. Bộ nhớ lưu kết quả và thời điểm từng từ tăng theo độ dài bản ghi.

## Metal và ANE

Trên Apple Silicon với macOS 14.4 trở lên, chạy `./build-apple.sh` một lần để build chương trình và tạo `models/zap-v1.mlmodelc`. Cần thêm `uv` để chạy trình chuyển đổi với Python 3.12 và coremltools 9.0. Chỉ bước chuyển đổi cần các gói này. Chạy lại khi đổi máy hoặc thay model.

```sh
./target/release/clef-asr --device ane --text examples/mai-anh.wav
./target/release/clef-asr --device metal --text examples/hai-dang.wav
./vieneu "Xin chào các bạn. Hôm nay chúng ta cùng học tiếng Việt." --device ane
```

- `--device metal` chọn GPU Metal mặc định của máy qua Core ML. `--device ane` cho phép Core ML chạy trên ANE và CPU. Cả hai hỗ trợ WAV và `--stream`. Dùng `--device cpu` để chạy toàn bộ trên CPU.
- Core ML xử lý phần đầu của Zapformer bằng FP16, gồm ba lớp tích chập, khối ConvNeXt và lớp chiếu đầu ra. Các tầng encoder tiếp theo, xử lý âm thanh, VAD và giải mã vẫn chạy trên CPU. Kết quả có thể khác nhẹ về từ, dấu câu và thời gian.
- Mỗi khối xuất 64 hàng, lấy thêm ba hàng ngữ cảnh mỗi bên và đặt các hàng ngoài tín hiệu về 0 trước ConvNeXt. Chương trình giữ tối đa hai khối đầy đủ để dùng lại khi các đặc trưng mel trùng khớp, kể cả ngữ cảnh.
- Khi nạp model, chương trình kiểm tra SHA-256 của `vi.tzf` và in kế hoạch phân bổ của Core ML ra stderr. Trên M4 đã thử, Core ML ưu tiên thiết bị được chọn cho 7/7 phép tích chập. Con số này mô tả kế hoạch, không đo mức sử dụng hay tốc độ. Nếu thiếu model tương ứng hoặc không có phép tích chập nào ưu tiên thiết bị đã chọn, lệnh báo lỗi. Nếu dự đoán gặp lỗi trong khi chạy, chương trình cảnh báo và xử lý lại trên CPU.

## Nghe trực tiếp VieNeu

```sh
./vieneu "Xin chào các bạn. Hôm nay chúng ta cùng học tiếng Việt." -v "Mai Anh"
./vieneu "Hôm nay trời rất đẹp. Bạn có muốn đi dạo cùng mình không?" -v "Hải Đăng"
```

Cần bản VieNeu đã cài trong `../vieneu-tts` hoặc đặt biến `VIENEU_HOME` trỏ đến thư mục chứa `speak.py`, `.venv` và model. Hai tiến trình nạp model song song. VieNeu gửi trực tiếp bộ đệm âm thanh NumPy qua ống dẫn cục bộ, không ghi WAV. Chỉ tiến trình VieNeu đọc câu gốc. TinyASR nhận âm thanh.

Để truyền từ nguồn khác, chạy `./target/release/clef-asr --stream 48000` hoặc `--stream 16000`. Dữ liệu stdin là float32 little-endian, mono, trong khoảng [-1, 1], không có header. Mỗi dòng stdout là một sự kiện JSON. `partial` thay phần chữ tạm, `commit` nối các từ đã chốt, `replace` thay toàn bộ phần đã chốt. Đóng stdin để chốt câu cuối. Nếu chỉ lấy kết quả cuối, bỏ qua `partial`.

## Cài lại

Cần Rust hỗ trợ edition 2024 và `as_chunks` (1.88 trở lên), Python 3.9+, curl và Xcode Command Line Tools. Chạy `./build-native.sh` trên máy đích. Lần đầu cần mạng để tải mã nguồn, model tiếng Việt, Silero VAD và các crate. Script kiểm tra SHA-256 của từng tệp trước khi áp dụng `accelerate.patch`. Bản gốc nằm trong `vendor/cache/upstream`. Tệp trong `vendor/tinyasr` được tạo lại khi build.

Muốn chuyển bản đã build sang một máy cùng kiến trúc CPU tương thích, đặt thư mục `models` bên cạnh tệp thực thi hoặc dùng `--models DIR`. Khi đổi đời chip nên build lại với `target-cpu=native`.

## Phần tối ưu

- [TinyASR](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84) cung cấp model INT4 và các phép toán NEON, SDOT. Chương trình chọn số luồng theo số lõi hiệu năng cao được macOS báo cáo, giới hạn theo số luồng khả dụng. Trên Mac M4 đã thử, mặc định là 4. macOS quyết định lõi chạy thực tế.
- Apple Accelerate thực hiện FFT 512 điểm và log cho đặc trưng âm thanh. Các luồng dùng lại cấu hình FFT. Bảng lọc mel dùng chung qua các lượt giải mã bản ghi.
- Phần phát hiện giọng nói kiểm tra hệ số bộ lọc Silero trước khi thay phép nhân ma trận tính phổ bằng FFT 256 điểm. Nếu không khớp, chương trình dùng cách tính của TinyASR.
- VieNeu xuất 48 kHz. Bộ lọc FIR 127 hệ số dùng vDSP để hạ xuống 16 kHz, giữ trạng thái giữa các khối và bù trễ bộ lọc. Có thể chạy `cargo test --release --locked --no-default-features` để kiểm tra khi tắt Accelerate.

### Nhận dạng trực tiếp

- Bộ lọc trả về từng khung 640 mẫu ở 16 kHz (40 ms). Khi đóng luồng, nó xử lý cả khung cuối chưa đủ mẫu.
- Mỗi phiên giữ lại đặc trưng log-mel của phần âm thanh chưa thay đổi. Sau khi rút ngắn khoảng lặng hoặc đổi ngữ cảnh, TinyASR tính lại từ cửa sổ đầu tiên có tín hiệu thay đổi. Chương trình chỉ dùng lại kết quả giải mã khi các khung âm thanh và độ rộng beam trùng nhau, đồng thời không có danh sách từ ưu tiên.
- Silero đọc các khối 512 mẫu từ bộ đệm âm thanh hiện có. Các tầng tích chập và LSTM dùng chung vùng nhớ tạm. Khi chốt câu cuối, TinyASR bỏ lượt xử lý đệm im lặng của bộ nhận dạng tạm và vẫn chạy quy trình chốt câu đầy đủ.

Các bản build có thể khác nhau về dấu câu và thời điểm từng từ. Nếu dùng để căn phụ đề, hãy kiểm tra lại chỗ ngắt câu.

## Kiểm tra

```sh
export RUSTFLAGS="-C target-cpu=native"
cargo test --release --locked
# Kiểm tra thêm Metal và ANE sau khi chạy ./build-apple.sh
cargo test --release --locked -- --ignored
cargo test --release --manifest-path vendor/tinyasr/Cargo.toml --features accelerate --lib
```

Hai tệp trong `examples` do bản VieNeu v3 Turbo cục bộ tạo với seed 42 và hai câu ở trên. Bài kiểm tra so sánh từ sau khi bỏ dấu câu, giữ dấu tiếng Việt và không phân biệt hoa thường. Hai mẫu tổng hợp chỉ kiểm tra đường xử lý. Chúng không đại diện cho độ chính xác trên giọng thật, tiếng ồn hay các phương ngữ khác.
