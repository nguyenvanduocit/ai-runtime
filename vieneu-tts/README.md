# VieNeu v3 Turbo trên Apple Silicon

## Độ trễ khối đầu

![15 lượt trên M4, 9 lượt dưới 100 ms và lượt chậm nhất 217 ms.](../docs/figures/latency.svg)

Mỗi chấm là một lượt đo từ lúc kết nối socket cục bộ đến khi nhận đủ khối PCM đầu tiên. Năm lượt mỗi câu dùng giọng Hải Đăng, seed 42, mô hình đã nạp, câu trước khác câu đang đo. Vạch cam đánh dấu 100 ms.

**Câu ngắn đạt 5/5, câu vừa 3/5, câu dài 1/5.** Nếu mở tiến trình mới để đọc câu vừa, trung vị từ lúc khởi chạy đến khối đầu là 426 ms. Thời gian này chưa bao gồm kết nối Cove và phát ra loa.

[CSV từng lượt](benchmarks/m4-interleaved/raw.csv) · [5 lần khởi động](benchmarks/m4-interleaved/startups.json) · [So sánh ONNX và Rust](../README.md#vieneu)

Mac mini tạo tiếng Việt bằng Rust với 25 giọng có sẵn. MacBook Air chỉ nhận âm thanh khi dùng `--air`. Mặc định là giọng Mai Anh. Tất cả lệnh bên dưới chạy trên Mac mini, trong `ai-runtime/vieneu-tts`.

## Dùng ngay

```sh
./speak --start
./speak --status
./speak --air -v "Hải Đăng" "Chào bạn, mình là Hải Đăng."
./speak -v "Hải Đăng" "Chào bạn, hôm nay bạn muốn nghe gì?" -o chao.wav
./speak --voices
./speak --help
./speak --stop
```

Dùng `./speak --air -v "Hải Đăng"` rồi nhập từng dòng để đọc liên tiếp. Ctrl+D kết thúc phiên nhập. Dùng `--seed 123` để thay đổi cách đọc. Khi không có `--air`, chương trình lưu WAV mono 48 kHz PCM 16 bit tại đường dẫn sau `-o`, mặc định là `sample.wav`. Tệp đích được thay thế sau khi tổng hợp thành công.

`--start` nạp mô hình vào một tiến trình dùng chung, xử lý lần lượt từng yêu cầu qua socket Unix trong thư mục riêng `.runtime`. Tiến trình này không tự khởi động khi bật máy. `--serve` chạy ở tiền cảnh để xem lỗi. Khi không có tiến trình thường trú, mỗi lệnh tự nạp mô hình và thoát khi xong. Sau khi cập nhật mã hoặc trọng số, dùng `./speak --stop && ./speak --start` để nạp lại.

## Phát qua Cove

Cả hai máy cần kết nối Cove. Máy Air dùng `/usr/bin/nc` và SoX đã cài ở `/opt/homebrew/bin/play`. Đặt `VIENEU_SOURCE_HOST` thành tên máy tạo tiếng và `VIENEU_AIR_HOST` thành tên máy phát trong Cove trước khi dùng `--air`. Khi dùng `./speak`, có thể lưu hai tên này trên một dòng, cách nhau bằng dấu cách, vào tệp cục bộ `.cove-hosts` theo thứ tự máy tạo tiếng rồi máy phát. Bản Rust mở một cổng tạm trên 127.0.0.1 qua Cove. Trong chế độ nhập từng dòng, kết nối và trình phát được dùng chung từ dòng có nội dung đầu tiên đến Ctrl+D. Sau mỗi dòng có 120 ms im lặng để đẩy phần âm thanh cuối ra khỏi bộ đệm. Hai lệnh riêng biệt sẽ mở hai kết nối riêng. Chỉ các khối PCM đi qua kết nối này. Không lưu tệp trên Air, không đổi âm lượng, không phát lại tự động khi kết nối bị ngắt. Không dùng chung `--air` và `-o`.

## Cài mới

Cần Mac Apple Silicon với macOS 14.4 trở lên, Xcode Command Line Tools, Rust mới (edition 2024, hỗ trợ File::try_lock), uv và curl. Chạy `./setup.sh`. Khi đã có môi trường Python và trọng số gốc, có thể chạy riêng `./setup-native.sh`.

Lần cài đầu cần mạng. `models.json` khóa SHA-256 của các tệp [VieNeu-TTS v3 Turbo](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo) và [MOSS Nano](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX). Script cài bản Rust của [SEA-G2P](https://github.com/pnnbao97/sea-g2p) theo commit cố định. Python dùng để chuẩn bị dữ liệu, đóng gói trọng số và xuất mô hình Core ML. Sau khi cài, bản Rust đọc ngoại tuyến từ `models/native.bin`, `models/sea_g2p.bin`, `models/int8/tokenizer.json` và `models/ane/*.mlmodelc`. Giữ nguyên cấu trúc thư mục và đường dẫn tệp thực thi `native/target/release/vieneu-native`.

## Cách chạy trên M4

- Rust thực hiện chuẩn hóa tiếng Việt, chuyển thành âm vị, tách token, chạy transformer và lấy mẫu. Các kênh của mỗi khung âm thanh có quan hệ phụ thuộc. Các mã đã xác minh được chốt theo đúng thứ tự.
- Metal tính các phép chiếu INT8 nhiều hàng khi xử lý đầu vào. Trọng số căn trang có thể chia sẻ vùng nhớ ánh xạ từ tệp. NEON xử lý ma trận nhỏ và dự phòng khi Metal không chạy được. Các phép chiếu Q/K/V và gate/up dùng chung đầu vào đã được gộp. Bảng mã âm thanh lưu BF16 sau khi xác nhận chuyển đổi không mất dữ liệu.
- MOSS gộp 16 phép chiếu đầu vào, dùng Accelerate và chỉ lưu lịch sử cần thiết. Khối đầu có tối đa 2 khung, các khối sau tối đa 6. Với mỗi khối đủ 6 khung, Core ML chạy 4 mạng feed-forward ở tầng cuối với cấu hình CPU và Neural Engine. Core ML quyết định thiết bị thực tế. Khi thiếu mô hình Core ML hoặc dự đoán thất bại, chương trình dùng Accelerate. Để tắt Core ML, đặt `VIENEU_NO_ANE=1` khi khởi động tiến trình.
- Bản cũ vẫn có ở `./speak-onnx`. `./speak --reference` dùng SDK gốc, `./speak --portable` dùng bảng FP32 qua Python. Hai tùy chọn này bỏ qua tiến trình Rust. Sai số tính toán có thể thay đổi mã được chọn và độ dài câu đọc. Chỉ hỗ trợ giọng có sẵn.

## Đọc liên tiếp và dự đoán trước

Trong một phiên thường trú, chương trình giữ mã âm thanh của đoạn hiện tại và đoạn ngay trước trong RAM, tối đa 300 khung mỗi đoạn. Khi đổi giọng, chương trình ngừng dùng lịch sử của giọng trước. Không lưu lịch sử dự đoán thành tệp. Dùng `./speak --stop` để kết thúc tiến trình.

- Mặc định, sau khi sinh hai mã đầu của khung, chương trình tìm tiền tố trùng trong các khung đã sinh và mẫu tham chiếu của giọng. Nếu khớp, NEON tính một nhóm tối đa bốn hàng với cùng trọng số. Mô hình chính xác minh từng mã và chỉ tiêu thụ số ngẫu nhiên tương ứng với các mã đã chốt. Khi dự đoán sai, chương trình giữ mã đúng, loại các hàng theo sau khỏi bộ đệm và đọc tiếp tuần tự. Câu mới ít trùng mã có thể hầu như không sử dụng dự đoán. Dùng `--no-speculate` để ép chạy tuần tự ở bước sinh mã.
- Một luồng sinh mã và một luồng giải mã MOSS có thể chạy đồng thời. Hàng đợi chứa tối đa hai khối chờ, giúp giới hạn bộ nhớ khi đầu phát chậm. Phát trực tiếp qua tiến trình thường trú còn có một tiến trình khách chuyển tiếp PCM.
- Bộ đệm transformer, ma trận lượng tử hóa, lịch sử attention và vùng tính MOSS được dùng lại. Chương trình chuẩn bị dung lượng trước mỗi đoạn. Kiểm tra cấp phát chỉ bao phủ heap Rust khi sinh từng khung và giải mã từng khối. Chuẩn hóa văn bản, thiết lập luồng, hàng đợi, thư viện Apple và kết nối vẫn có thể cấp phát.

## Kiểm tra

```sh
cargo test --release --locked
HF_HUB_OFFLINE=1 .venv/bin/python -m unittest -v
HF_HUB_OFFLINE=1 .venv/bin/python tools/reference.py
cargo test --manifest-path native/Cargo.toml --release --locked -- --include-ignored --nocapture
```

Các phép kiểm tra so sánh Metal với NEON, đầu ra transformer với ONNX và sóng âm MOSS trên cùng chuỗi mã. Bài thử dự đoán đối chiếu cả mã và mẫu âm thanh ở ba trường hợp chạy tuần tự, lặp câu đã biết và cố tình đưa dự đoán sai. Các bài thử khác kiểm tra đầu phát chậm, ngắt giữa chừng và cấp phát Rust trong vòng lặp. Kết quả chỉ phản ánh các đầu vào đã kiểm tra. Xem [kết quả trên M4](benchmarks/m4-interleaved/README.md).

Để thử việc nạp và dừng tiến trình, chạy `./tools/check-resident.sh` khi chưa có phiên hoạt động. Bài thử cũng xác nhận yêu cầu sai tên giọng giữ nguyên tệp đích.
