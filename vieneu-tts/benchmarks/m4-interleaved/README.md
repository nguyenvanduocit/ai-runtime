# VieNeu v3 Turbo trên Mac mini M4, 16 GiB

Đo ngày 30/12/2026 trên macOS 26.5.2, giọng Hải Đăng, seed 42. Dữ liệu chính gồm 105 lượt đọc sau khi nạp mô hình, mỗi điều kiện và độ dài có 5 lượt. Có thêm 5 lần khởi động tiến trình mới. Các phiên bản được nạp riêng, lần lượt nhận yêu cầu và đổi thứ tự qua các vòng. Không phát qua loa.

## Bản Rust hiện tại

Mỗi dòng là trung vị 5 lần đọc khi câu trước khác câu đang đo. Cột chậm nhất là giá trị lớn nhất trong 5 lần chờ khối đầu.

| Mẫu | Âm thanh | Khối đầu | Chậm nhất | Xong cả câu | Tốc độ | Số lõi CPU tương đương |
|---|---:|---:|---:|---:|---:|---:|
| Ngắn | 1,68 s | 61 ms | 91 ms | 143 ms | 11,79× | 1,78 |
| Vừa | 5,12 s | 80 ms | 210 ms | 359 ms | 14,25× | 2,19 |
| Dài | 9,28 s | 105 ms | 217 ms | 630 ms | 14,72× | 2,31 |

Khối đầu về trước 100 ms ở 9/15 lượt. Khi khởi động tiến trình mới, trung vị từ lúc khởi chạy đến khối đầu của câu vừa là 426 ms, khoảng 409–969 ms. Hệ điều hành có thể giữ bộ nhớ đệm tệp giữa các lần chạy.

## So sánh trên câu vừa

| Phiên bản | Âm thanh | Khối đầu | Xong cả câu | Tốc độ | RSS đỉnh của tiến trình trong cả đợt |
|---|---:|---:|---:|---:|---:|
| Rust hiện tại | 5,12 s | 80 ms | 359 ms | 14,25× | 306 MiB |
| Rust trước đợt tối ưu gần nhất | 5,12 s | 82 ms | 480 ms | 10,67× | 325 MiB |
| Rust hiện tại tắt Core ML cho MOSS | 5,12 s | 81 ms | 371 ms | 13,79× | 299 MiB |
| Python và ONNX gốc | 4,96 s | 76 ms | 591 ms | 8,40× | 896 MiB |
| Python và ONNX đã tối ưu, lấy mẫu Rust | 4,96 s | 80 ms | 560 ms | 8,86× | 913 MiB |

Tốc độ là số giây âm thanh trên một giây xử lý. Trên câu vừa, bản Rust mới đạt 1,34 lần thông lượng bản Rust trước và 1,70 lần bản ONNX gốc. Thời gian xử lý cùng văn bản giảm tương ứng khoảng 25% và 39%. ONNX trả khối đầu 320 ms âm thanh, Rust trả 160 ms. Các bản ONNX sinh câu có độ dài khác Rust, nên cần phân biệt thông lượng với thời gian xử lý cùng văn bản. Chênh lệch nhỏ khi tắt Core ML chưa đủ để khẳng định lợi ích ổn định của Neural Engine.

Khi đọc lại nguyên câu vừa cùng seed, bật dự đoán trước mất 326 ms so với 357 ms khi tắt, giảm 8,5%. Câu dài lặp lại đạt 16,17×. Mã kiểm tra PCM của bản Rust trước, bản mới và chế độ tắt dự đoán trùng nhau theo từng văn bản. Kết quả này chỉ áp dụng cho ba đầu vào thử.

## Phương pháp

Đo từ lúc kết nối socket Unix nội bộ đến khi nhận đầy đủ khối PCM đầu tiên và đến gói báo hoàn tất. Bao gồm xử lý văn bản và chuyển PCM mono 48 kHz 16 bit. Không gồm quá trình khởi động ứng dụng khách, ghi WAV, đường truyền Cove, bộ đệm phát hay loa. CPU tính theo thời gian CPU của tiến trình chia cho thời gian thực. RSS lấy từ wait4 của từng tiến trình trên macOS, không cộng các dịch vụ hệ thống.

Dữ liệu chi tiết nằm trong raw.csv, medians.csv, run.json và startups.json. Thư mục m4 chứa lần đo ban đầu theo từng phiên bản. Trong lần đó Clef ASR bắt đầu dùng nhiều CPU giữa chừng nên không dùng bộ số liệu đó để xếp hạng. Lần đo xen kẽ vẫn chịu ảnh hưởng của các tác vụ nền trên máy.

Chạy lại từ thư mục dự án, lưu riêng vào thư mục mới để giữ kết quả ban đầu.

```sh
.venv/bin/python tools/benchmark.py --out benchmarks/recheck
.venv/bin/python tools/benchmark.py --startups 5 --out benchmarks/recheck
```

Kết quả đã lưu bao gồm bản Rust trước. Để đo lại cả bản đó, cần tệp `native/target/release/before-stream` và thêm `--engines current previous no_ane onnx onnx_turbo` vào lệnh đầu.
