# Seikou Translator

Pipeline dịch manhua/webtoon từng bước. Hiện tại đã triển khai:
- **Bước 1:** Tự động cuộn màn hình, chụp ảnh vùng đọc truyện và cắt bỏ phần ảnh chồng lấn (*overlap*).
- **Bước 2:** Ghép dọc các ảnh và tách thành từng panel riêng lẻ.
- **Bước 3:** Chọn panel giữ lại, OCR câu thoại tiếng Trung, tìm bóng thoại và xóa chữ, lưu câu thoại + vị trí bóng để dịch. Có thể **tô thêm** các vùng cần xóa bằng chuột.
- **Bước 4:** Dịch sơ sang tiếng Việt (bằng **Ollama** chạy offline trên máy; Google Translate free làm dự phòng), rồi mở cửa sổ để kiểm tra/sửa bản dịch.
- **Bước 5:** Ghép bản dịch vào ảnh đã xóa chữ (tự canh cỡ chữ theo bóng thoại), cửa sổ chỉnh cỡ/vị trí, **chèn thêm chữ tự do**, xuất cả chap thành một ảnh dài.
- **Bước 6:** Chọn các **điểm cắt ngang** ảnh chap (có thể cắt xuyên panel) và xuất thành nhiều phần (`chapter_01.jpg`, `chapter_02.jpg`, ...).

## Cài đặt môi trường

```powershell
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt
```

## Chạy nhanh toàn bộ pipeline (khuyên dùng)

Nhấp đúp `run.bat`. Khi màn hình đầu hiện ra, **bấm F5 để chạy với quyền Administrator** (cần cho app như Androws) hoặc bấm phím bất kỳ để chạy bình thường. **Nếu cần gõ tiếng Việt ở Bước 4–5, hãy chạy không Administrator** vì cửa sổ admin thường không dùng được bộ gõ tiếng Việt. Sau đó chọn **N** (chap mới) hoặc **E** (chap đã có), rồi chọn chạy **từ bước nào đến bước nào** (1–6). Chap mới luôn bắt đầu từ Bước 1: nhập tên thư mục chap (vd `chap01`), sau đó **kéo chuột** để chọn khung truyện. Bước 3 mở 2 cửa sổ: tick các panel cần xóa chữ (bỏ qua quảng cáo/credit) và xác nhận các vùng chữ sẽ xóa (có thể tô thêm vùng cần xóa). Mọi kết quả nằm trong `result/<tên>/`: `step1/` (ảnh chụp đã cắt chồng lấn), `step2/` (panel), `step3/` (panel đã xóa chữ + câu thoại), `step5/` (panel đã ghép chữ + `chapter.jpg`), `step6/` (các phần ảnh đã cắt). Có thể truyền thêm tùy chọn của Bước 1, ví dụ: `run.bat --interval 1.0`.

**Chạy trực tiếp trong VS Code:** bấm **F5** và chọn một trong hai cấu hình trong `.vscode/launch.json`:
- **Run Seikou Translator (Normal - Vietnamese IME)** (mặc định): chạy `run.bat` **không admin**, gõ tiếng Việt bình thường.
- **Run Seikou Translator (Administrator - Androws)**: gọi UAC và chạy admin (dùng khi app đọc truyện như Androws chạy quyền admin).

Nếu đang mở chính `run.bat` (extension Batch Runner bắt F5), file sẽ tự chạy **không admin** — phù hợp để gõ tiếng Việt. Muốn chạy admin khi đang mở `run.bat`, dùng Command Palette → **Batch Runner: Run as Administrator**, hoặc chuyển sang file khác rồi chọn cấu hình Administrator. Cần extension PowerShell của Microsoft cho cấu hình launch (máy này đã có).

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
- Ảnh được ghi ra đĩa ngay trong lúc chụp. Nhấn `Esc` (ở bất kỳ cửa sổ nào) để dừng chụp ngay; phần đã chụp vẫn được lưu.
- `--select-mode drag|cursor` (mặc định `drag`): `drag` = rê chuột lên cửa sổ để tự nhận vùng (giống ShareX: click để chọn, lăn chuột để đổi giữa vùng trong/ngoài, ví dụ chỉ vùng nội dung hay cả cửa sổ), hoặc kéo chuột vẽ khung bằng tay (chuột phải để chọn lại, Esc để hủy); `cursor` = cách cũ, đưa chuột tới 2 góc rồi nhấn Enter.
- `--scroll-method wheel|pagedown|down|drag` (mặc định `wheel`): Cách cuộn trang. `drag` = click rồi kéo lên như vuốt điện thoại (dùng cho app Android như Androws/腾讯动漫, vốn bỏ qua lăn chuột và phím). Với `wheel`, nếu trang không nhúc nhích thì tự chuyển sang `drag`.
- **Androws chạy với quyền Administrator**: Windows chặn thao tác cuộn từ chương trình chạy quyền thường, nên phải chạy `run.bat` với quyền Administrator khi chụp bằng Androws. Cách nhanh nhất: mở `run.bat` rồi **bấm F5** ở màn hình đầu (hoặc chuột phải > *Run as administrator*, hoặc cấu hình Administrator trong VS Code). Sau khi chụp xong (Bước 1), có thể chạy lại `run.bat` **không admin** từ Bước 2/3 để gõ tiếng Việt ở các cửa sổ review. Step 1 tự phát hiện trường hợp này và dừng kèm thông báo.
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
- Panel dài hơn 2,2 lần chiều cao panel trung bình của chương sẽ được tự cắt: ưu tiên cắt ở dải đen/trắng (kể cả khi có hình vẽ đè lên), nếu không có thì cắt ngang qua hình. Đường cắt không bao giờ đi qua bóng thoại/chữ. Các phần thêm tên `panel_005b`, `panel_005c`… Muốn giữ nguyên một panel dài thì dùng `--unsplit panel_005`.
- `--split panel_034` (hoặc `--split panel_034:900,2000` để chỉ định hàng cắt): Cắt một panel quá dài thành nhiều phần, cắt ngang qua hình nếu cần. Số phần tự tính theo chiều cao panel trung bình của chương; hàng cắt không bao giờ đi qua bóng thoại/chữ (dùng OCR để biết chữ nằm đâu) và ưu tiên chỗ hình ít chi tiết. Các phần thêm tên `panel_034b`, `panel_034c`… nên các panel sau giữ nguyên số (kết quả Bước 3–5 của chúng vẫn dùng được). Lựa chọn được nhớ trong `step2/splits.json`; `--unsplit panel_034` để giữ nguyên panel đó (bỏ cắt).

Kết quả đầu ra của Bước 2 gồm các file `panel_001.png`, `panel_002.png`, ... và file `panels.json` lưu tọa độ `[x, y, w, h]` của từng panel để dùng cho các bước sau (xóa chữ, OCR, dịch).

## Chạy Bước 3 riêng (Chọn panel, OCR & Xóa chữ)

```powershell
.venv\Scripts\python.exe step3.py result/chap01/step2 --select --review
```

- `--select`: Mở cửa sổ chọn panel sẽ xóa chữ. Bấm vào ảnh để tick/bỏ tick (**tick xanh = panel được xử lý**, panel không tick bị bỏ qua), `Shift`+bấm để áp dụng cho cả đoạn, `Enter` để tiếp tục. Lựa chọn lưu ở `step3/selection.json` và được dùng lại ở lần chạy sau (kể cả khi không có `--select`).
- `--review`: Mở cửa sổ xác nhận vùng chữ sẽ xóa, từng panel một. Bấm vào vùng (hoặc ô tick bên phải) để đổi xóa/giữ: đỏ = sẽ xóa, xám nét đứt = giữ nguyên. `←/→` chuyển panel, `Space` xem trước kết quả, `Enter` hoàn tất, `Esc` hủy (không ghi gì). Lựa chọn lưu ở `step3/review.json` và dùng lại ở lần chạy sau.
- **Tô thêm vùng cần xóa:** nhấn `B` (hoặc nút **Brush**) rồi kéo chuột — hoặc **giữ chuột phải và kéo** ở bất kỳ chế độ nào — để tô các chỗ OCR bỏ sót / chữ nằm ngoài bóng thoại; nét tô được inpaint khi xóa. `[`/`]` (hoặc nút **Brush -/+**) đổi độ lớn cọ, `E` để tẩy nét tô (bấm/kéo lên nét), `V` quay lại chế độ chọn vùng, `Ctrl+Z` hoàn tác nét vừa tô, nút **Clear strokes** xóa hết nét của panel. Nét tô lưu ở `step3/manual_erase.json` và tự áp dụng ở các lần chạy sau (kể cả khi không mở `--review`). Nếu tô xóa chữ mà OCR bỏ sót, có thể chèn bản dịch tay ở Bước 5.
- Khung dẫn truyện dạng chữ nhật (**box**) khi được xóa sẽ được tô lại **toàn bộ ruột khung** (giữ viền), nên dòng chữ OCR bỏ sót cũng bị xóa sạch.
- Mặc định: bóng thoại và khung dẫn truyện được đánh dấu xóa; SFX/chữ vẽ trên tranh để giữ. Nếu bật xóa cho SFX thì dùng inpaint OpenCV (chất lượng trung bình).
- `--clean-sfx`: Đánh dấu xóa sẵn cả SFX/chữ trên tranh.
- OCR dùng RapidOCR (mô hình PaddleOCR tiếng Trung, chạy offline trên CPU).

Kết quả trong `result/<chap>/step3/`:
- `panel_XXX.png`: panel đã xóa chữ trong bóng thoại / khung dẫn truyện (giữ nguyên viền bóng).
- `dialogues.json`: mỗi vùng chữ có `id` (vd `p003_b01`), `type` (`bubble`, `box`, `sfx`, `text`), `text`, `translation` (để trống cho bước dịch), `bbox`/`polygon` của bóng, `text_bbox`, `fill_color`, `vertical`, `erased` (đã xóa hay giữ) và từng dòng OCR kèm độ tin cậy.
- `script.txt`: kịch bản dạng `[p003_b01] (bubble) 宋爵爷，...` để đọc/dịch nhanh.
- `debug/panel_XXX.jpg`: ảnh gốc có khoanh vùng + id từng bóng để kiểm tra (xanh lá = bóng thoại, cam = khung, đỏ = SFX, vàng = chữ trên tranh).
- `manual_erase.json`: các nét tô thêm cần xóa (tọa độ + độ lớn cọ), dùng lại ở lần chạy sau.

## Chạy Bước 4 riêng (Dịch sơ & Kiểm tra)

```powershell
.venv\Scripts\python.exe step4.py result/chap01/step3 --review
```

- Chỉ dịch các vùng chữ đã được xóa ở Bước 3 (`erased: true`); SFX/chữ được giữ trên tranh thì bỏ qua.
- Engine (`--engine` hoặc `TRANSLATE_ENGINE` trong `.env`): `auto` (mặc định) dùng **Ollama** nếu Ollama đang chạy và đã cài model, không thì dùng **Google Translate free** (không cần key, dịch từng câu, chất lượng thô). `ollama` / `google` để chọn hẳn một engine. Ollama dịch nhiều câu một lần nên giữ được ngữ cảnh, xưng hô và tên Hán Việt.
- **Ollama (chạy offline trên máy):** cài [Ollama](https://ollama.com), tải model (vd `ollama pull qwen3.5:9b`) là xong. Tùy chọn trong file `.env` ở thư mục gốc (đã được gitignore):
  ```
  OLLAMA_MODEL=qwen3.5:9b
  # OLLAMA_HOST=http://localhost:11434
  # OLLAMA_CHUNK=40
  # OLLAMA_THINK=1
  ```
  Nếu model trong `OLLAMA_MODEL` (mặc định `qwen3.5:9b`) chưa cài thì dùng model đầu tiên đã cài. Dòng lệnh: `--engine ollama --ollama-model qwen3.5:9b`. Mỗi lần gọi dịch `OLLAMA_CHUNK` câu (mặc định 40, giữ ngữ cảnh trong chunk); giảm xuống 15–20 nếu model nhỏ hay trả thiếu câu. Câu nào Ollama lỗi/thiếu sẽ tự dịch bù bằng Google. Chế độ **thinking** (model suy nghĩ trước khi trả lời, có ở Qwen3/Qwen3.5…) mặc định **tắt** để dịch nhanh; đặt `OLLAMA_THINK=1` để bật: chậm hơn khoảng 6 lần (với `qwen3.5:9b`: khoảng 50 giây cho 17 câu thay vì 8 giây) nhưng ít dịch sai nghĩa hơn ở câu dài/khó.
  - Model gợi ý cho tiếng Trung → Việt (dòng **Qwen** của Alibaba mạnh nhất về tiếng Trung, hiểu thành ngữ/xưng hô cổ trang tốt):
    - `qwen3.5:9b` (~6,6 GB, GPU 8 GB VRAM): cân bằng tốt, khuyên dùng.
    - Bản Qwen lớn hơn (vd `qwen3:30b` dạng MoE, hoặc cỡ lớn hơn của `qwen3.5` — xem ollama.com/library/qwen3.5) nếu có GPU 16–24 GB: dịch mượt và đúng xưng hô hơn rõ.
    - `qwen3:4b`: máy yếu/chỉ CPU, chất lượng thấp hơn.
    - Thay thế: `gemma3:12b` (tiếng Việt tự nhiên), `aya-expanse:8b` (chuyên dịch đa ngôn ngữ).
- `--glossary` (mặc định `assets/glossary.txt` nếu có): bảng thuật ngữ cho Ollama, mỗi dòng `宋爵爷 = Tống tước gia`.
- `--review`: Cửa sổ kiểm tra từng panel: bên trái là panel gốc, bên phải là từng câu tiếng Trung + ô sửa bản dịch. Bấm vào vùng trên ảnh để nhảy tới câu đó. Câu gốc chọn được bằng chuột để copy (hoặc nút `Copy`). Khi Ollama đang chạy, mỗi câu có nút `Ollama` để dịch lại riêng câu đó: nút này gửi cả panel làm ngữ cảnh nhưng chỉ thay câu đó, chạy nền nên cửa sổ không bị đơ; tiến độ hiện ở dòng trạng thái màu vàng và nhãn engine của câu được cập nhật. `←/→` chuyển panel (khi đang gõ trong ô bản dịch thì dùng `Alt+←/→` hoặc `PageUp/PageDown`; bấm vào ảnh để thoát khỏi ô gõ), `Ctrl+S` lưu và hoàn tất, `Esc` hủy (bỏ các sửa đổi, bản dịch sơ vẫn giữ).
- Bản dịch đã sửa được giữ lại ở các lần chạy sau (chỉ dịch câu mới/câu có OCR thay đổi). `--retranslate` để dịch lại toàn bộ.

Kết quả trong `result/<chap>/step4/`:
- `translations.json`: giống `dialogues.json` của Bước 3, thêm `translation`, `engine`, `reviewed` cho từng vùng.
- `script.txt`: `[id] (loại) câu gốc` và dòng `-> bản dịch`, câu chưa kiểm tra có nhãn `(draft)`.

## Chạy Bước 5 riêng (Ghép chữ vào ảnh)

```powershell
.venv\Scripts\python.exe step5.py result/chap01/step4 --review
```

- Lấy ảnh đã xóa chữ ở `step3/` và bản dịch ở `step4/translations.json`, chỉ ghép các vùng đã xóa có bản dịch.
- Chữ được căn giữa trong bóng thoại, tự xuống dòng theo hình dạng bóng và chọn cỡ chữ lớn nhất còn vừa. Chữ đen trên bóng sáng, chữ trắng trên bóng tối; chữ trên tranh có viền trắng.
- Font: đổi ngay trong cửa sổ `--review` (ô **Font** ở góc phải: gõ để lọc, chọn trong danh sách font đã cài trên máy có đủ dấu tiếng Việt, hoặc **Browse...** để chọn file `.ttf/.otf`). **Apply to**: `All panels` = font chung (mặc định), `This panel only` = font riêng cho panel đang xem; nút **Use global font** bỏ font riêng. Font chung, font riêng từng panel và line height lưu ở `step5/style.json` và dùng lại lần sau.
- Line height: ô **Line height (all texts)** chỉnh cho mọi khung chữ (mặc định 1.18 × cỡ chữ); chọn một khung chữ rồi bấm `[` / `]` (hoặc nút `LH-`/`LH+`) để chỉnh riêng khung đó. Mặc định lần đầu: font đầu tiên trong `assets/fonts/`, nếu không có thì **000 CCVictorySpeechLower** (font comic chữ hoa/thường, dấu `?`/`!` rõ; cần cài sẵn trên máy), không có nữa thì Segoe UI Semibold. Chap đã chạy Bước 5 trước đó vẫn giữ font đã lưu trong `step5/style.json` (đổi trong ô **Font** của cửa sổ review). Dòng lệnh: `--font đường_dẫn.ttf`.
- `--review`: Cửa sổ chỉnh chữ: bấm chọn khối chữ, kéo để dời, kéo các ô vuông vàng ở góc/cạnh khung để đổi kích thước hộp chữ (chữ tự xuống dòng và tự chọn cỡ cho vừa hộp; `R` để về tự động), `+`/`-` (hoặc `Ctrl`+lăn chuột) đổi cỡ, `[`/`]` đổi line height, `Q`/`W` xoay khối chữ thêm -5°/+5° (hoặc nhập góc vào ô **Rotation** bên phải; dương = xoay theo chiều kim đồng hồ, `0°` để về thẳng), **`C` hoặc nút Pick... để đổi màu chữ** (nút **Auto** trả về màu tự động; màu chữ trên tranh/free text tự chọn viền tương phản), `R` về tự động, `B` ẩn/hiện khung, sửa bản dịch của khối đang chọn ngay trong ô *Translation* bên phải (ảnh cập nhật khi ngừng gõ, `Esc` để thoát ô gõ; khi lưu, bản sửa được ghi lại vào `step4/translations.json` và `script.txt`), `←/→` chuyển panel, `Ctrl+S` lưu, `Esc` hủy. Khung đỏ = chữ không vừa bóng. Màu chữ mặc định lấy theo màu chữ gốc trong bóng thoại (ví dụ chữ hồng trên bóng đen); nếu màu gốc khó đọc trên nền bóng thì dùng đen/trắng. Chỉnh sửa (cỡ, vị trí, hộp chữ, line height, góc xoay, màu chữ) lưu ở `step5/overrides.json` và dùng lại lần sau.
- **Chèn chữ tự do:** nhấn `T` (hoặc nút **+ Add text**) để thêm một khối chữ mới tại vị trí đang xem; chữ mới dùng đúng font, cỡ chữ, line-height, góc xoay và màu chữ đang áp dụng (lấy theo khối đang chọn, nếu chưa chọn thì theo panel). Sau đó có thể kéo/nới khung, đổi cỡ/line-height/xoay/màu và sửa nội dung trong ô *Translation* như các khối khác. `Del` (hoặc nút **Delete free text**) xóa khối chữ tự do đang chọn. Nội dung + vị trí lưu ở `step5/free_texts.json`, không ghi vào `step4/translations.json`.
- `--no-stitch`: không xuất ảnh ghép cả chap.

Kết quả trong `result/<chap>/step5/`: `panel_XXX.png` (panel đã có chữ dịch), `chapter.jpg` (cả chap ghép dọc; chap rất dài sẽ chia thành `chapter_01.jpg`, `chapter_02.jpg`, ...), `layout.json` (cỡ chữ, vị trí, góc xoay, màu chữ, các dòng, cờ `overflow` cho từng vùng), `free_texts.json` (các khối chữ tự do).

## Chạy Bước 6 riêng (Cắt ảnh chap hoặc panel thành nhiều trang)

```powershell
.venv\Scripts\python.exe step6.py result/chap01/step5 --review
```

- Cửa sổ hiển thị **từng panel của Bước 5** như các bước trước: dùng `←`/`→` hoặc nút **Prev/Next** để đi qua lại. **Mỗi panel mặc định là một trang**: mọi mép panel đều tự động là điểm cắt (vạch xanh trên ruler), nên không cần đánh dấu thủ công từng panel.
- **Cắt xuyên panel:** nếu một panel quá dài, rê chuột để **đường vàng đứt nét** chạy ngang ảnh đúng hàng đang trỏ (số Y hiện ở ruler), rồi **click trái** vào ảnh/ruler để thêm một **cut lẻ** (click lại không xóa); **click phải** gần cut lẻ để xóa. Cut lẻ hiện thành **đường đỏ** kèm nhãn `CUT Y=... px` và tự cuộn tới. Nút **Clear extra cuts** xóa các cut lẻ, **Undo** (`Ctrl+Z`) hoàn tác, **Save** (`Enter`) lưu. Số page break hiện trên tiêu đề cửa sổ.
- Có thể chạy không cần cửa sổ: `--cuts 12000,26000` (thêm các cut lẻ tại đúng hàng này; mép panel vẫn tự cắt) hoặc `--split-every 20000` (panel nào dài hơn 20000 px sẽ được cắt thêm thành các trang ≤ 20000 px).
- Không có cut lẻ = mỗi panel thành một ảnh riêng. Kết quả trong `result/<chap>/step6/`: `chapter_01.jpg`, `chapter_02.jpg`, ... và `cuts.json` (`cuts` = toàn bộ điểm cắt gồm mép panel + cut lẻ, `extra_cuts` = các cut lẻ, `panel_boundaries` = mép panel). Khi xuất JPG/WebP, trang nào vẫn cao quá giới hạn định dạng (60.000 px với JPG) sẽ được **tự thêm điểm cắt** để ảnh lưu được; các điểm cắt tự thêm cũng được ghi vào `cuts.json`.

## Chạy test

```powershell
$env:PYTHONPATH="src"; .venv\Scripts\python.exe -m pytest -v
```
