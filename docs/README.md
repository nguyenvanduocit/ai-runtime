# Đo lại trên Mac mini M4

Máy thử có 16 GiB RAM và chạy macOS 26.5.2. Các bảng dùng trung vị. Dữ liệu VieNeu được ghi trước khi chuyển mã vào repo này. TinyASR và Clef được đo lại từ commit `8f44335`. Chạy từng bài riêng để hạn chế cạnh tranh CPU và GPU.

## VieNeu

[CSV gốc](../vieneu-tts/benchmarks/m4-interleaved/raw.csv) · [Trung vị](../vieneu-tts/benchmarks/m4-interleaved/medians.csv) · [Văn bản và cấu hình](../vieneu-tts/benchmarks/m4-interleaved/run.json)

Biểu đồ so sánh các dòng `fresh,medium`. Mô hình đã nạp và câu trước khác câu đang đo. Mỗi cấu hình có năm lượt. Tính thời gian từ lúc kết nối socket Unix đến khi nhận đủ khối PCM đầu tiên, rồi đến gói kết thúc. RSS đỉnh là giá trị của tiến trình trong toàn đợt. Dữ liệu không bao gồm ghi tệp, truyền qua mạng hoặc phát loa.

So sánh dự đoán trước dùng riêng hai chế độ `repeat` và `repeat_off`, cùng câu, giọng và seed. Phép so sánh Rust trước và sau bao gồm nhiều thay đổi cùng lúc nên không thể quy toàn bộ mức tăng tốc cho một kernel. [Cách chạy lại và hạn chế của bản đối chứng](../vieneu-tts/benchmarks/m4-interleaved/README.md).

## TinyASR

[JSON gốc](data/tinyasr.json) · [Bộ đo](../tinyasr/benchmark.py) · [WAV](../tinyasr/examples/)

Mỗi cấu hình chạy sáu vòng, đổi thứ tự CPU, Metal và ANE qua các vòng, bốn luồng và beam 4. Mỗi vòng mở một tiến trình mới. `first` đo từ lúc mở tiến trình đến dòng kết quả đầu tiên cho Mai Anh qua FIFO. Sau hai tệp đầu, `warm` đo năm cặp Mai Anh + Hải Đăng liên tiếp. Đơn vị gốc là giây. Mỗi thiết bị có 6 mẫu `first` và 30 mẫu `warm`.

Core ML báo thiết bị ưu tiên cho bảy phép tích chập của phần đầu Zapformer. Bộ đo loại lượt có cảnh báo chuyển về CPU và đối chiếu văn bản với câu gốc. Không dùng phép thử này để suy ra độ chính xác ngoài hai giọng tổng hợp. Các lượt `stream` trong JSON đưa PCM vào nhanh nhất có thể, không giả lập tốc độ nói.

```sh
./tinyasr/build-apple.sh
python3 tinyasr/benchmark.py
```

Kết quả mới nằm trong `tinyasr/target/benchmark.json`. Để vẽ lại bằng số liệu mới, thay `docs/data/tinyasr.json` bằng tệp này sau khi kiểm tra.

## Clef

[Đầu vào và số đo](data/clef.json) · [Bộ đo](bench_clef.py) · [Cơ chế lưu tiền tố](../clef/src/clef.rs)

Chạy bản release với checkpoint MLX 4-bit và Metal trên một cổng loopback tạm. Mỗi độ dài có một lượt làm nóng rồi sáu cặp phép đo. Trong mỗi cặp, hai nhánh nhận cùng một yêu cầu đích gồm ba câu hỏi. Thứ tự hai nhánh đảo sau mỗi cặp.

1. **Xóa cache** bằng `POST /v1/cache/clear`, rồi gửi ngay yêu cầu đích.
2. **Dùng lại tiền tố** bằng cách xóa cache, hỏi đèn có bật hay không, sau đó gửi yêu cầu đích với cùng `state`.

Chỉ lấy `usage.latency_ms` của yêu cầu đích. Phép đo bao gồm phân tích JSON, tách token và suy luận, loại thời gian khởi động máy chủ, xếp hàng, truyền HTTP và câu hỏi tạo cache. Script kiểm tra số token dùng lại, số token đầu ra bằng 0 và toàn bộ trường `answers` trùng nhau. Mẫu dài là văn bản tổng hợp có chủ đích, không có ảnh.

Sau khi [tải checkpoint](../README.md#chạy-máy-chủ-clef), chạy từ thư mục gốc. Lệnh thứ hai ghi lại `docs/data/clef.json`.

```sh
cargo build --release --locked --manifest-path clef/Cargo.toml
python3 docs/bench_clef.py
```

## Vẽ biểu đồ

Chạy `python3 docs/figures.py` với Python 3.10 trở lên. Script chỉ dùng thư viện chuẩn, đọc các tệp kết quả và tạo SVG trong `docs/figures/`. Dạng sóng đầu trang lấy từ biên độ cực đại và cực tiểu của 116 khoảng liên tiếp trong `tinyasr/examples/hai-dang.wav`. Sơ đồ luồng VieNeu mô tả thứ tự xử lý, chiều rộng các khối không biểu diễn thời gian.
