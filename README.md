# medtrack

Hệ thống **ước lượng xác suất** trạng thái uống thuốc của một người từ video RGB (webcam hoặc tệp), phục vụ một đề tài nghiên cứu khoa học. Kết luận cấp phiên: TAKEN, MISSED, SUSPECTED_NOT_SWALLOWED, DIFFICULTY_SWALLOWING, cùng NEEDS_REVIEW khi bằng chứng mâu thuẫn. Dấu hiệu khó nuốt (multiple_sips, long_duration, cough, grimace, chewing, spit_out, retry) được lưu thành cờ riêng.

> **Giới hạn quan trọng.** Hệ thống chỉ ước lượng xác suất, **không bao giờ khẳng định** người dùng đã nuốt thuốc, và không phải thiết bị y tế. Dữ liệu thu theo kiểu đóng vai có thể khác hành vi thật. Mọi con số hiệu năng chỉ có giá trị khi chạy trên dữ liệu thật, với tập test chia theo người (xem [Kết quả hiệu năng](#kết-quả-hiệu-năng)).

## Kiến trúc
```
Video -> lấy mẫu 20 FPS -> [YOLO26 | MediaPipe Face | Hands + Pose]
      -> đặc trưng khung (27 chiều + 4 mask, FEATURE_SPEC.md) -> cửa sổ 2,5 s, bước 0,5 s
      -> [TCN hành động | FSM trạng thái | mô hình khó nuốt (GBM)]
      -> decision gate (stacking + xung đột) -> VLM cho ca mơ hồ (tắt mặc định)
      -> Event JSON -> cảnh báo (console, Telegram) + lịch uống thuốc
```
Mã nguồn: `src/medtrack/` (perception, features, models, fsm, fusion, vlm, events, alerts, schedule, runtime, data, train, eval). Mọi ngưỡng và siêu tham số nằm trong `configs/*.yaml`. Mọi giả định và điểm chưa kiểm chứng: `docs/ASSUMPTIONS.md`.

## Cài đặt
Cần Python 3.11 trở lên. GPU NVIDIA được khuyến nghị cho huấn luyện; chạy thử trên CPU được.

Linux / macOS:
```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,ml,vision,vlm,onnx]"
```
Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev,ml,vision,vlm,onnx]"
```
Các nhóm phụ thuộc: `dev` (pytest, ruff), `ml` (PyTorch, scikit-learn, LightGBM), `vision` (Ultralytics, MediaPipe, OpenCV), `vlm` (SDK Anthropic), `onnx` (onnx, onnxruntime, onnxscript). Lõi và phần lớn test chạy được chỉ với `dev`.

Mô hình cần tải riêng khi chạy với video thật: trọng số YOLO26 (ví dụ `yolo26n.pt`) và 3 tệp `.task` của MediaPipe (face, hand, pose landmarker). Đường dẫn khai báo trong `configs/default.yaml`.

## Bắt đầu nhanh: tái lập toàn bộ trên dữ liệu tổng hợp
```bash
make reproduce          # = python -m medtrack reproduce --out results/reproduce --seed 0
```
Một lệnh chạy tuần tự: sinh dữ liệu S1-S8 → chia theo người → validate → TCN → mô hình khó nuốt → decision gate → ablation A-F trên test → độ bền → báo cáo → xuất ONNX. Thời gian chạy khoảng 1 phút trên CPU. Kết quả: `results/reproduce/SUMMARY.md` và `results/reproduce/ablation/ablation.md`. Chạy lại cùng seed **trên cùng máy** cho cùng dự đoán. Giữa các hệ điều hành hoặc phần cứng khác nhau, PyTorch tính số thực hơi khác nên TCN có thể lệch nhẹ. Những cấu hình nhạy với thay đổi nhỏ (ví dụ C dùng luật ngưỡng) khi đó có thể ra kết quả khác: trên Linux C đạt 0,953, trên Windows 0,722.

```bash
make lint && make test  # ruff + pytest
```

## Chuẩn bị dữ liệu
Bố cục một bộ dữ liệu:
```
<data>/clips/<session_id>.npz   features (T, 27), masks (T, 4), labels (T,) tùy chọn
<data>/annotations.csv          clip_id, subject_id, start_sec, end_sec, label (8 hành động)
<data>/sessions.json            session_id, subject_id, outcome, difficulty_flags, num_sips,
                                time_to_complete_sec, verified_by_mouth_check, pill_type,
                                lighting, camera_angle, accessories (tùy chọn, vd ["mask"])
<data>/splits.json              train / val / test / hard_test + k-fold, THEO subject_id
```
```bash
python -m medtrack extract --video X.mp4 --out <data>/clips    # video -> đặc trưng (.npz)
python -m medtrack split <data>                                # chia theo người (không trùng người)
python -m medtrack validate <data>                             # tệp thiếu, nhãn sai, chồng lấn, mất cân bằng
```
- Dữ liệu thật **không commit** vào git.
- Không dùng một người ở hai tập. Các khung liền kề của cùng một video luôn ở cùng một tập.
- `--mock` dùng detector/MediaPipe GIẢ LẬP (không đọc nội dung ảnh); đầu ra được gắn nhãn `mock`.

## Huấn luyện
### Phát hiện vật thể (YOLO26): quy trình hai vòng

Lớp và thứ tự lớp cố định theo `yolo.classes` (pill, capsule, blister_pack, pill_bottle, cup,
spoon, straw, hand); **không đổi thứ tự giữa các vòng**. Nhãn trong CVAT phải trùng tên các lớp này
(hoặc khai báo `yolo_data.label_aliases`).

#### Quy ước bắt buộc
- Tên ảnh bắt đầu bằng mã người, ví dụ `subj_003_S1_00_f000123.png` (khớp `yolo_data.subject_regex`).
  Chia train/val/test **theo người**; mọi ảnh của một người nằm cùng một tập. Nếu tên ảnh không theo
  quy ước, đưa vào `--subject-map map.csv` (cột `image`, `subject_id`). Công cụ **từ chối đoán**.
- Xuất nhãn từ CVAT ở định dạng **"CVAT for images 1.1"** (theo khung ảnh; xuất video có `<track>` bị từ chối).
- Chỉ hộp được nhận. Đa giác/elip chỉ nhận khi bật `yolo_data.polygons_as_boxes`.

#### Thử đường ống trên dữ liệu giả (không cần model)
```bash
medtrack yolo make-mini data/mini --subjects 6            # ảnh vẽ + XML CVAT, KHÔNG phải ảnh thật
medtrack yolo cvat-to-yolo --xml data/mini/annotations.xml --images data/mini/images --out data/mini_yolo
medtrack yolo train --data data/mini_yolo/data.yaml --dry-run      # chỉ lập kế hoạch
medtrack yolo train --data data/mini_yolo/data.yaml --mock          # cả luồng với bộ huấn luyện GIẢ
```
Chế độ `--mock` dùng bộ huấn luyện và detector giả; mọi đầu ra (console, JSON, CSV, Markdown) đều gắn
nhãn `mock` và cảnh báo. **Số liệu từ `--mock` không có ý nghĩa.** Muốn kiểm tra bằng huấn luyện thật,
chạy lệnh `train` không có `--mock` trên máy có torch và mạng (`pip install -e '.[vision]'` + torch).

#### Vòng 1: gán nhãn ban đầu rồi huấn luyện
1. Chọn khung hình từ video (nhiều người, ánh sáng, góc camera khác nhau) rồi tạo task trong CVAT với
   đúng các nhãn ở trên. **Gán ngẫu nhiên một phần ảnh cho val/test ngay từ đầu** (xem "Tránh thiên lệch").
2. Gán nhãn, xuất "CVAT for images 1.1" -> `round1.xml`.
3. Chuyển và kiểm tra (dừng nếu có lỗi, không ghi gì):
   ```bash
   medtrack yolo cvat-to-yolo --xml round1.xml --images frames/ --out data/yolo \
       [--hard-subjects subj_005] [--subject-map map.csv]
   medtrack yolo validate data/yolo
   ```
4. Huấn luyện (kích thước, imgsz, epoch, tăng cường là tham số dòng lệnh; mặc định ở `yolo_train`):
   ```bash
   medtrack yolo train --data data/yolo/data.yaml --model-size s --imgsz 960 --epochs 100 \
       --mosaic 1.0 --run-name round1
   ```
   Kết quả ở `results/yolo/round1/`: `train_plan.json`, `config_resolved.yaml`, `run_info.json`
   (git hash), `eval_val/detection_metrics.json|detection_per_class.csv|detection_report.md` và
   `ultralytics_val.json` (số `model.val()` gốc để đối chiếu). Báo cáo có mAP@50, mAP@50-95, P và R
   **theo từng lớp** và **theo nhóm kích thước** (small/medium/large theo diện tích hộp thật, ngưỡng
   `eval.detection.size_area_px`, tính theo pixel ảnh gốc).
5. Đọc báo cáo: chú ý lớp có ít mẫu, nhóm `small` (vật nhỏ như viên thuốc), và chênh lệch giữa số của
   medtrack và của Ultralytics (`ultralytics_vs_medtrack.json`).

#### Vòng 2: active learning (ưu tiên ảnh độ tin cậy thấp)
1. Thu thêm khung hình MỚI (chưa gán nhãn) vào `frames_new/`.
2. Tiền gán nhãn bằng mô hình vòng 1 và xếp hạng theo độ bất định:
   ```bash
   medtrack yolo prelabel --images frames_new/ --out round2 \
       --weights results/yolo/round1/ultralytics/weights/best.pt \
       --splits data/yolo/splits.json --labeled data/yolo --budget 200
   ```
   - Mỗi ảnh được chấm `score = 1 - image_conf`, với `image_conf` = độ tin cậy của lớp **yếu nhất** trong
     các lớp được phát hiện (độ tin cậy tốt nhất của từng lớp). Điểm cao = bất định = gán nhãn trước.
   - Ảnh không có phát hiện nào xử lý theo `active_learning.empty_policy` (`last` mặc định).
   - Tối đa `active_learning.max_per_clip` khung mỗi clip để tránh chọn các khung gần trùng.
   - Ảnh của người thuộc **val/test/hard_test bị loại** khỏi danh sách chọn.
   - Đầu ra: `priority.csv` (toàn bộ, đã xếp hạng), `selected_images/` + `selected_images.txt`,
     `labels_pseudo/` (YOLO có cột conf), `prelabel_cvat.xml` (CHỈ ảnh được chọn).
3. Trong CVAT: tạo task mới với cùng các nhãn, tải `selected_images/`, **Upload annotations** ->
   định dạng "CVAT 1.1" -> chọn `prelabel_cvat.xml`; người gán **sửa** (xóa hộp sai, thêm hộp thiếu,
   chỉnh lớp). Xuất lại "CVAT for images 1.1" -> `round2.xml`.
4. Gộp vào dataset hiện có (người đã có tập **không bao giờ bị chuyển**):
   ```bash
   medtrack yolo cvat-to-yolo --xml round2.xml --images round2/selected_images --out data/yolo \
       --new-subject-split train
   medtrack yolo validate data/yolo
   ```
5. (Tùy chọn) tạo ảnh ghép cho vật nhỏ, chỉ trong train, rồi huấn luyện lại và so val với vòng 1:
   ```bash
   medtrack yolo copy-paste --data data/yolo --n 300 --classes pill,capsule
   medtrack yolo train --data data/yolo/data.yaml --run-name round2
   ```

#### Tránh thiên lệch và rò rỉ
- Mẫu chọn theo độ bất định là mẫu **thiên lệch**: chỉ dùng để huấn luyện (`--new-subject-split train`).
  Val/test phải lấy ngẫu nhiên và giữ cố định; đừng đưa ảnh active learning vào đó.
- `test` và `hard_test` chỉ đánh giá với `--final-test`, sau khi mọi tham số đã khóa trên `val`.
- Ultralytics **âm thầm** bỏ ảnh có nhãn hỏng và xóa dòng nhãn trùng; `medtrack yolo validate` báo trước.
- `copy_paste` của Ultralytics **không có tác dụng với nhãn chỉ có hộp** (cần đa giác phân đoạn). Lệnh
  `train` cảnh báo nếu bạn đặt `--copy-paste > 0`; dùng `medtrack yolo copy-paste` thay thế (xem hạn chế
  trong `docs/ASSUMPTIONS.md`).

### TCN hành động và mô hình khó nuốt
```bash
python -m medtrack train-tcn <data> --run-name tcn1        # early stopping theo macro-F1 val
python -m medtrack train-session <data> --run-name s1 \
    --action-source tcn --tcn-checkpoint results/tcn/tcn1/best.pt   # GBM, logistic, luật
```
`--action-source labels` dùng nhãn thật thay cho TCN: kết quả lạc quan, chỉ để kiểm tra đường ống.

### Decision gate
```bash
python -m medtrack fit-fusion <data> --tcn results/tcn/tcn1/best.pt \
    --difficulty results/session/s1/models/gbm.pkl --run-name f1
```
Học trọng số stacking và chọn k (tau_m, lam khi có VLM) trên **val**; mục tiêu là recall cao cho MISSED và DIFFICULTY_SWALLOWING, với ràng buộc số cảnh báo giả mỗi giờ.

## Đánh giá
```bash
python -m medtrack ablation <data> --tcn results/tcn/tcn1/best.pt \
    --gbm results/session/s1/models/gbm.pkl --mock-vlm             # trên val (lạc quan)
python -m medtrack ablation <data> ... --final-test                  # trên test + hard_test, MỘT LẦN
```
- Cấu hình (configs/ablation): **A** YOLO + luật; **B** A + MediaPipe; **C** B + TCN; **D** C + VLM chọn lọc; **E** chỉ VLM toàn clip; **F** C + GBM khó nuốt.
- Chỉ số: macro-F1 cấp phiên, P/R/F1 từng kết luận, recall MISSED và DIFFICULTY, cảnh báo giả/giờ, F1 cờ khó nuốt, F1 theo đoạn @IoU 0,5, số lần gọi VLM, thời gian xử lý.
- Khoảng tin cậy 95% bằng **bootstrap lấy mẫu lại theo người**. So sánh cặp: paired bootstrap theo người (phép chính) và McNemar.
- Độ bền: chia theo ánh sáng, góc camera, phụ kiện, người giữ riêng (hard_test), thuốc chưa gặp khi huấn luyện, kèm mức giảm F1.
- Đầu ra: `ablation.md/.csv`, `pairs.csv`, `robustness.csv`, `predictions.csv`, `metrics.json`, `figures/`.
- **Chống rò rỉ:** test chỉ chạy sau khi đã khóa mọi tham số trên val; không tinh chỉnh ngưỡng bằng test.
- Cấu hình D và E chỉ có ý nghĩa với VLM thật. `--mock-vlm` chỉ kiểm tra đường ống, và báo cáo ghi rõ điều này.

## Chạy demo
```bash
python -m medtrack run --source video.mp4 --mock-vlm --mock          # chạy thử, không cần model
python -m medtrack run --source video.mp4 --tcn results/tcn/tcn1/best.pt \
    --difficulty results/session/s1/models/gbm.pkl \
    --fusion results/fusion/f1/fusion_params.json --annotate out/annotated.mp4
python -m medtrack run --source 0                                     # webcam, Ctrl+C để dừng
```
- Kết quả: Event JSON trong `results/events/` (`<session_id>.json` + `events.jsonl`).
- Webcam trên Windows: nếu backend mặc định (MSMF) không lấy được hình, chương trình tự thử DirectShow.
- Telegram: đặt `alerts.telegram_enabled: true` và biến môi trường `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`.
- Lịch uống thuốc: `schedule.windows` (ví dụ 08:00 ± 30 phút). Ở chế độ webcam, hết cửa sổ mà không có phiên nào thì phát sự kiện MISSED.
- Cảnh báo có giới hạn tần suất (`alerts.min_interval_sec`, `alerts.max_per_hour`).

## Xuất ONNX và đo tốc độ
```bash
python -m medtrack export-onnx --tcn results/tcn/tcn1/best.pt --yolo yolo26n.pt --imgsz 640
```
Lệnh kiểm tra đầu ra ONNX khớp với PyTorch, đo độ trễ và thông lượng trên CPU (và GPU nếu có CUDA), rồi ghi `results/onnx/export_report.json` kèm thông tin máy. Tốc độ phụ thuộc phần cứng.

## Quyền riêng tư
- Chạy cục bộ mặc định. Không lưu video thô trừ khi bật `privacy.save_raw_video`.
- VLM **tắt mặc định**. Khi bật, chỉ gửi 4-8 khung then chốt, và làm mờ mặt trước khi gửi (`vlm.blur_faces`). Khung không xác định được vị trí mặt sẽ **không được gửi**.
- Khóa API (`ANTHROPIC_API_KEY`) và token Telegram chỉ đọc từ biến môi trường, không bao giờ nằm trong tệp cấu hình.

## Giới hạn
- Kết quả là **ước lượng xác suất**, không khẳng định đã nuốt; không dùng thay cho người chăm sóc hay nhân viên y tế.
- Dữ liệu đóng vai có thể khác hành vi thật (động tác cường điệu, ánh sáng, góc quay).
- Không có MediaPipe Face thì không có tham chiếu miệng: cấu hình A (chỉ YOLO) không phân biệt được các kết luận.
- Cờ grimace chỉ VLM gán được. Cờ chewing được ước lượng gián tiếp qua chuyển động cằm.
- Ngưỡng FSM, ngưỡng khó nuốt và tham số gate là giá trị khởi tạo; cần tinh chỉnh trên validation thật.
- Chưa kiểm chứng ở môi trường phát triển: trọng số YOLO26 thật, tệp `.task` MediaPipe thật, gọi Claude thật, gửi Telegram thật, webcam thật. Xem `docs/ASSUMPTIONS.md`.

## Tiến độ
Đánh số theo các giai đoạn đã giao (không trùng với bảng kế hoạch ban đầu).

| Giai đoạn | Nội dung | Trạng thái |
|-----------|----------|-----------|
| 0 | Khung repo, cấu hình, lược đồ, dữ liệu (annotations, splits, validate, synthetic), FEATURE_SPEC | xong |
| 2 | YOLO/MediaPipe (bọc + giả lập), đặc trưng khung, cửa sổ, `medtrack extract` | xong, chưa chạy với model thật |
| 3 | CVAT -> YOLO, huấn luyện YOLO26, đánh giá phát hiện, tiền gán nhãn, copy-paste | xong, chưa huấn luyện thật |
| 4 | TCN, đặc trưng phiên, mô hình khó nuốt (GBM/logistic/luật), FSM | xong, chỉ chạy trên dữ liệu tổng hợp |
| 5 | Decision gate, khung then chốt, VLM (mock + Anthropic), Event JSON, cảnh báo, lịch, offline/realtime, fit-fusion | xong; VLM thật và webcam chưa chạy thử |
| 6 | Đánh giá (ablation A-F, bootstrap theo người, McNemar, độ bền), báo cáo, ONNX, tái lập một lệnh, README | xong; chỉ chạy trên dữ liệu tổng hợp |

## Kết quả hiệu năng
**Chưa chạy.** Chưa có kết quả nào trên dữ liệu thật; dữ liệu tổng hợp chỉ để kiểm thử pipeline. Giả định và điểm chưa xác nhận: `docs/ASSUMPTIONS.md`.
