# Seikou Translator

Pipeline dịch manhua/webtoon từng bước. Hiện tại đã triển khai:
- **Bước 1:** Tự động cuộn màn hình, chụp ảnh vùng đọc truyện và cắt bỏ phần ảnh chồng lấn (*overlap*).
- **Bước 2:** Ghép dọc các ảnh và tách thành từng panel riêng lẻ.

## Cài đặt môi trường

```powershell
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt
```

## Chạy nhanh toàn bộ pipeline (khuyên dùng)

Nhấp đúp `run.bat`, nhập tên thư mục chap (vd `chap01`), sau đó **kéo chuột** để chọn khung truyện. Mọi kết quả nằm trong `result/<tên>/`: `step1/` (ảnh chụp đã cắt chồng lấn), `step2/` (panel), các bước sau sẽ thêm `step3/`, ... Có thể truyền thêm tùy chọn của Bước 1, ví dụ: `run.bat --interval 1.0`.

## Chạy Bước 1 (Tự cuộn & Chụp ảnh)

Mở chương truyện trên trình duyệt hoặc ứng dụng Windows, sau đó chạy:

```powershell
.venv\Scripts\python.exe step1.py -o result/chap01/step1 --run-step2 --panels-output result/chap01/step2
```

- Lần đầu chưa truyền `--region`, script sẽ hướng dẫn bạn đưa chuột tới **góc trên-trái** và **góc dưới-phải** của khung truyện để lấy tọa độ (và in ra dãy số `--region LEFT TOP WIDTH HEIGHT` để bạn dùng lại cho các chương sau).
- Script có đếm ngược `3 giây` trước khi bắt đầu cuộn và tự dừng khi cuộn tới cuối chương. Để dừng khẩn cấp giữa chừng, kéo chuột sát góc trên-trái màn hình `(0, 0)` hoặc nhấn `Ctrl+C`.

### Tùy chọn chính của Bước 1

- `--region LEFT TOP WIDTH HEIGHT`: Truyền thẳng tọa độ vùng chụp (bỏ qua bước chọn bằng chuột).
- `--end-marker ẢNH`: Ảnh chụp thanh cuối chap (vd thanh 点赞/已收藏 của Tencent). Thấy thanh này thì dừng và cắt bỏ mọi thứ bên dưới. `run.bat` tự dùng `assets/end_marker.png` nếu có.
- `--max-wait 1.5`: Thời gian tối đa chờ trang đứng yên sau mỗi lần cuộn. `--no-adaptive`: tắt tự canh độ cuộn.
- Ảnh được ghi ra đĩa ngay trong lúc chụp. Nhấn giữ `Esc` để dừng sớm.
- `--select-mode drag|cursor` (mặc định `drag`): `drag` = kéo chuột vẽ khung trên màn hình (chuột phải để chọn lại, Esc để hủy); `cursor` = cách cũ, đưa chuột tới 2 góc rồi nhấn Enter.
- `--scroll-method wheel|pagedown|down` (mặc định `wheel`): Cách cuộn trang.
- `--scroll-amount 1200`: Độ lớn mỗi lần cuộn chuột (hoặc số lần nhấn phím nếu dùng `down`).
- `--interval 0.15`: Thời gian chờ tối thiểu sau mỗi lần cuộn (sau đó tự chờ tới khi màn hình đứng yên).
- `--delay 3.0`: Thời gian đếm ngược (giây) trước khi bắt đầu chụp.
- `--keep-raw`: Lưu thêm các ảnh chụp gốc chưa cắt phần trùng vào `raw_frames/`.
- `--reprocess THƯ_MỤC`: Chạy lại bước tự động cắt thanh tiêu đề cố định + cắt phần chồng lấn trên thư mục ảnh đã chụp sẵn (không cần chụp lại).
- `--run-step2`: Tự động chạy tiếp Bước 2 ngay sau khi chụp xong.

*(Lưu ý: Bước 1 tự động nhận diện và cắt bỏ thanh tiêu đề/viền cố định ở mép trên hoặc dưới nếu bạn lỡ chọn vùng bao gồm thanh tiêu đề cửa sổ.)*

## Chạy Bước 2 riêng (Ghép ảnh & Tách panel)

Nếu bạn đã có sẵn thư mục ảnh raw (ví dụ `result/chap01/step1/`), chạy trực tiếp:

```powershell
.venv\Scripts\python.exe step2.py result/chap01/step1 -o result/chap01/step2 --save-stitched
```

### Tùy chọn chính của Bước 2

- `--mode gutter` (mặc định): Ghép dọc toàn bộ ảnh rồi cắt tại các khoảng trống ngang đồng màu (*gutter*), phù hợp với truyện cuộn dọc (webtoon/manhua như trên Tencent Comic). Tự động nối lại các panel bị cắt đôi giữa 2 mảnh ảnh raw.
- `--mode contour`: Phát hiện khung viền hình chữ nhật theo từng ô, phù hợp với trang truyện chia ô lưới (grid). Dùng kèm `--reading-order ltr` (trái → phải) hoặc `--reading-order rtl` (phải → trái).
- `--min-gutter-height 15`: Chiều cao tối thiểu (px) của khoảng trống để cắt.
- `--min-panel-height 80`: Bỏ qua các mảnh nhiễu nhỏ hơn ngưỡng này.
- `--row-std-threshold 8.0`: Ngưỡng sai lệch màu của hàng pixel (chịu được nhiễu nén JPEG nhẹ).
- `--padding 0`: Giữ thêm khoảng đệm (px) trên/dưới mỗi panel.
- `--save-stitched`: Lưu thêm ảnh đã ghép dọc hoàn chỉnh (`stitched.png`).
- `--format png|jpg|webp`: Định dạng ảnh đầu ra.

Kết quả đầu ra của Bước 2 gồm các file `panel_001.png`, `panel_002.png`, ... và file `panels.json` lưu tọa độ `[x, y, w, h]` của từng panel để dùng cho các bước sau (xóa chữ, OCR, dịch).

## Chạy test

```powershell
$env:PYTHONPATH="src"; .venv\Scripts\python.exe -m pytest -v
```
