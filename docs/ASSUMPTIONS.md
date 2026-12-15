# ASSUMPTIONS — giả định và điểm chưa xác nhận

Ghi lại các chỗ đặc tả còn mơ hồ và phương án đơn giản nhất đã chọn. Mục nào có thể sai được đánh dấu **[CẦN XÁC NHẬN]**.

## Môi trường và phụ thuộc
- Python 3.11 (cài qua `uv`). Phụ thuộc lõi chỉ gồm `numpy`, `pydantic`, `pyyaml`, `typer` (cấu hình, lược đồ, CLI, dữ liệu). `pytest`, `ruff` ở nhóm `dev`.
- `torch`, `scikit-learn`, `lightgbm`, `shap`, `pandas`, `pyarrow` (nhóm `ml`), `ultralytics`, `mediapipe`, `opencv-python-headless` (nhóm `vision`), `anthropic` (nhóm `vlm`) là extras tùy chọn, chưa cài ở GĐ 0, để test lõi chạy nhanh. Lý do từng gói: huấn luyện TCN/GBM, đọc/ghi parquet, YOLO, MediaPipe + đọc video, gọi VLM.
- **Đã xác minh (GĐ 2)**: YOLO26 tồn tại trong Ultralytics 8.4.224 (`cfg/models/26/yolo26.yaml`, cỡ n/s/m/l/x) và `yolo26n.pt` nằm trong danh sách tên trọng số mà Ultralytics công nhận; `Results.boxes.xyxy/conf/cls` và `Results.names` khớp mã nguồn. API MediaPipe Tasks (mediapipe 1.2.3) đã đối chiếu bằng `dataclasses.fields` trên Options/Result của Face/Hand/Pose Landmarker.
- **Chưa xác minh**: chưa tải/chạy được trọng số YOLO26 (không có torch) và chưa chạy tệp `.task` thật của MediaPipe (domain lưu trữ bị chặn trong môi trường phát triển). Id mô hình VLM (`claude-sonnet-5-5`) vẫn cần đối chiếu tài liệu ở GĐ 5.

## Đặc trưng
- Vector khung dài **27** chiều + 4 mask = 31 (đề xuất trước đó là 28; chốt 27 sau khi liệt kê đầy đủ).
- Tâm miệng = trung bình điểm mốc 13, 14, 78, 308. IOD = |p33 − p263|.
- Chỉ số điểm mốc Hand (9, 12, 16, 20) và Pose (0, 9, 10, 11–16) ngoài danh sách đề tài lấy từ sơ đồ MediaPipe chuẩn, chưa đối chiếu với mô hình thật. **[CẦN XÁC NHẬN]**
- `head_pitch`/`head_yaw` = phân rã Euler YXZ của `facial_transformation_matrixes`. **Quy ước dấu chưa kiểm với video thật**; có công tắc `features.head_pose_sign` trong cấu hình. **[CẦN XÁC NHẬN]**
- `pose_head_tilt` đo nghiêng bên trong ảnh 2D; không đo ngả đầu ra sau (việc đó do `head_pitch`).
- Trong thời gian giữ-suy-giảm mask vẫn bằng 1 và giá trị giảm tuyến tính về 0; mô hình không phân biệt được "giữ" với "giá trị nhỏ thật". Có thể cần thêm đặc trưng tuổi-dữ-liệu nếu thực nghiệm cho thấy gây nhiễu.
- Đặc trưng cần tham chiếu miệng bị đặt về 0 khi `face_ok = 0` dù mask nhóm chứa chúng vẫn 1 (xem FEATURE_SPEC.md mục 4).
- Dấu hiệu `grimace` không có tín hiệu trong 27 đặc trưng nên bộ sinh tổng hợp không tạo cờ này; chỉ VLM có thể gán.
- Các mô-đun phụ ngoài cấu trúc đề tài: `features/spec.py` (nguồn sự thật của đặc trưng, sinh FEATURE_SPEC.md), `features/missing.py` (giữ-suy-giảm), `runinfo.py` (seed, git hash), `cli.py`, `__main__.py`.

## Nhãn và dữ liệu
- Một phiên = một clip và `clip_id == session_id`.
- `outcome` trong `sessions.json` chỉ nhận 4 nhãn thật (TAKEN, MISSED, SUSPECTED_NOT_SWALLOWED, DIFFICULTY_SWALLOWING). NEEDS_REVIEW chỉ là đầu ra của hệ thống; xuất hiện trong nhãn thật bị coi là lỗi.
- `time_to_complete_sec` = từ đầu hành động không-idle đầu tiên đến cuối hành động không-idle cuối cùng; `null` nếu không có hoạt động. `num_sips` = số đoạn `drink_water` liên tiếp.
- Khoảng trống giữa các đoạn nhãn được gán `idle` và chỉ cảnh báo; chồng lấn là lỗi.
- Không có nhãn hành động "nhai" trong 8 lớp, nên đoạn nhai ở dữ liệu tổng hợp được gán `idle` và chỉ được nhận ra qua `chin_vy`.
- Clip có thể là `.npz` đặc trưng (kiểm tra sâu) hoặc video (chỉ kiểm tra tồn tại ở GĐ 0).

## Kịch bản S1–S8 (đặc tả chưa định nghĩa)
S1 uống bình thường; S2 bỏ lỡ; S3 thuốc biến mất không uống nước; S4 nhiều ngụm kéo dài; S5 ho và thử lại (DIFFICULTY_SWALLOWING); S6 nhổ thuốc; S7 nhai thuốc; S8 che khuất lâu và không kiểm tra miệng (ca khó). Cờ `multiple_sips`, `long_duration` được **suy ra** từ `num_sips`, thời gian và ngưỡng trong `difficulty.*` để nhãn luôn nhất quán với cấu hình. Dữ liệu tổng hợp dễ hơn dữ liệu thật rất nhiều; không dùng nó để báo cáo hiệu năng.

## Chia tập
- Test khó = subject có tỉ lệ phiên thuộc điều kiện khó (ánh sáng `low/backlit` hoặc góc `side/high`) cao nhất; giữ riêng, không dùng để huấn luyện hay chọn tham số.
- Chưa phân tầng theo outcome khi chia subject (ít subject nên không khả thi). K-fold chỉ chạy trên nhóm train + val.

## Cấu hình
- Mọi ngưỡng (FSM, gate, độ khó nuốt, cảnh báo giả/giờ tối đa) là **giá trị khởi tạo**, chưa tinh chỉnh.
- Giá chi phí VLM để `null`; chi phí ước tính sẽ là `null` thay vì số bịa.

## GĐ 2: nhận thức, đặc trưng khung, cửa sổ, trích xuất
**Sửa đặc tả GĐ 0**: `hand_wrist_speed` và `hand_pinch_dist` chuẩn hóa theo IOD (lấy từ mặt) nên được đánh dấu "cần tham chiếu mặt" (trước đó thiếu); khi mất mặt quá 0,5 s chúng về 0 như các đặc trưng khoảng cách tới miệng. Bộ sinh tổng hợp tự theo (đọc `MOUTH_REF_IDX`).

**Quyết định thiết kế**
- Điểm mốc chuẩn hóa được đổi sang PIXEL trước khi tính (MAR, khoảng cách) để không bị méo theo tỉ lệ khung hình; test kiểm bằng ảnh 640x480.
- Tham chiếu mặt (tâm miệng, IOD) được GIỮ (không suy giảm) tối đa `hold_max_sec`; quá thời gian đó các đặc trưng phụ thuộc về 0. Điều kiện này trùng với `face_ok = 0` (có test).
- Chọn tay: tay có cổ tay gần tâm miệng nhất; không có tham chiếu miệng thì chọn tay có điểm cao nhất. Vận tốc cổ tay lấy khoảng cách tới cổ tay GẦN NHẤT ở khung trước (tránh nhảy khi đổi tay).
- Chọn tay cho `pose_elbow_angle` dùng tâm miệng của chính Pose (trung điểm điểm 9, 10) nên không phụ thuộc mặt. Pose coi là không quan sát được nếu mũi, hai vai hoặc cả hai tay thiếu một trong (vai, khuỷu, cổ tay) với visibility < `pose_min_visibility`.
- FaceLandmarker không trả ma trận biến đổi thì coi như không thấy mặt (không suy ra góc đầu bằng cách khác).
- YOLO bỏ qua spoon, straw, hand ở bản này. Phát hiện `[]` (chạy được, không thấy gì) khác `None` (YOLO không chạy được, `yolo_ok = 0`).
- Tiling (SAHI): tự cài (chia ô + thêm lượt toàn khung + NMS theo lớp) thay vì thêm phụ thuộc `sahi`.
- Cửa sổ: chỉ phát cửa sổ đầy đủ. Nhãn đa số, hòa thì lấy nhãn khung cuối. `noisy` = độ thuần < `min_majority_ratio` (cửa sổ vắt biên 60/40 vẫn được giữ ở ngưỡng 0,6).
- Lấy mẫu video theo thời gian, làm tròn nửa lên; video chậm hơn 20 FPS dùng mọi khung và `effective_fps` thấp hơn (cửa sổ 50 khung khi đó dài hơn 2,5 s; có cảnh báo).
- Clip trích xuất lưu `.npz` (không `.parquet`, tránh phụ thuộc pandas) và KHÔNG có nhãn; nhãn lấy từ annotations.csv. Không bao giờ ghi khung hình/video thô.
- Mô-đun phụ thêm: `timing.py` (đo độ trễ từng khối), `perception/scene.py` (cảnh giả lập dùng chung), `io/video.py` (cài sớm hơn kế hoạch vì trích xuất cần).

**Chế độ giả lập (`--mock`)**: detector và MediaPipe giả KHÔNG đọc nội dung ảnh; chúng phát lại một kịch bản uống thuốc lặp chu kỳ 14 s. Mọi đầu ra giả đều được gắn `source = "mock"` trong `.npz` và `mock: true` trong `.meta.json`, và CLI in cảnh báo. Độ trễ của khối yolo/mediapipe ở chế độ giả KHÔNG phản ánh mô hình thật; chỉ khối `read` và `features` là đo thật.

## Giai đoạn 3: dữ liệu ảnh, huấn luyện YOLO, đánh giá phát hiện, tiền gán nhãn
**Đã xác minh từ nguồn chính thức (không dựa vào trí nhớ)**
- Định dạng XML "CVAT for images 1.1": đọc tài liệu `format-cvat.md` của repo CVAT và mã đọc/ghi của Datumaro (phần tử `<image id name width height>`, `<box label xtl ytl xbr ybr occluded z_order rotation>`, `<polygon points>`; xuất video dùng `<track>`).
- **Kiểm chứng chéo**: trình nhập CVAT của Datumaro 1.13.15 (cài trong môi trường riêng) đọc đúng XML do medtrack sinh ra (số ảnh, số hộp, thứ tự và tên lớp, kích thước ảnh), cả dữ liệu mini lẫn XML tiền gán.
- Định dạng dataset YOLO theo mã Ultralytics 8.4.224: `data.yaml` cần `train`, `val`, `names` (id -> tên); đường dẫn nhãn = thay thư mục `images` cuối cùng bằng `labels` và đuôi bằng `.txt`; mỗi dòng đúng 5 cột; Ultralytics âm thầm bỏ ảnh có nhãn hỏng và xóa dòng nhãn trùng. Khóa `path` được BỎ trong `data.yaml` (khi vắng, gốc dataset là thư mục chứa tệp; `path` tương đối sẽ bị hiểu theo thư mục datasets của Ultralytics).
- Mọi khóa truyền cho `YOLO.train` đều là khóa trong `ultralytics/cfg/default.yaml` (có test). `DetMetrics.box` có `map50`, `map`, `mp`, `mr`, `ap_class_index`, `class_result(i)`; `model.train()` trả `DetMetrics`; `trainer.best` = `weights/best.pt`.
- Thuật toán đánh giá (`eval/detection.py`) cài theo mã Ultralytics: ghép dự đoán theo độ tin cậy trên từng ảnh (mỗi nhãn thật ghép một lần), AP 101 điểm (`compute_ap`), P/R tại conf làm cực đại F1 trung bình đã làm trơn. Có thêm P/R tại điểm vận hành `eval.detection.pr_conf`. Đã đối chiếu với cài đặt ngây thơ độc lập trên cảnh ngẫu nhiên và với các giá trị tính tay (51/101, 67/101).
- **`copy_paste` của Ultralytics vô hiệu với nhãn chỉ có hộp** (`CopyPaste.__call__` trả về ngay khi không có `segments`). Vì vậy `train` cảnh báo khi `copy_paste > 0` và có công cụ offline `medtrack yolo copy-paste`.

**Chưa xác minh (cần chạy trên máy có đủ môi trường)**
- Chưa chạy huấn luyện thật (môi trường phát triển không có torch) và chưa tải `yolo26*.pt`. Đường ống chỉ được thử bằng bộ huấn luyện/mô hình giả. Vị trí kết quả thật `results/yolo/<run>/ultralytics/weights/best.pt` dựa trên `project`/`name` tuyệt đối; cần xác nhận khi chạy thật.
- Chưa nhập thử `prelabel_cvat.xml` vào CVAT thật (chỉ kiểm bằng Datumaro). Phần `<meta>` ghi ở mức tối thiểu và chỉ dùng thuộc tính có trong tài liệu cho `<box>`; độ tin cậy nằm ở `priority.csv` chứ không ở CVAT.
- Chưa biết số của bộ đánh giá medtrack và của `model.val()` lệch nhau bao nhiêu trên dữ liệu thật (medtrack chạy `predict` trên ảnh gốc, Ultralytics dùng bộ nạp letterbox riêng). `ultralytics_vs_medtrack.json` ghi lại chênh lệch để theo dõi.
- Độ hữu ích của điểm bất định (`1 - độ tin cậy của lớp yếu nhất`) và các lựa chọn `empty_policy`, `max_per_clip` là heuristic hợp lý, chưa được kiểm chứng thực nghiệm.

**Quyết định thiết kế**
- Gán người vào tập là ỔN ĐỊNH qua các vòng (`splits.json`); người mới: `auto` (băm sha256 tất định theo tỉ lệ cấu hình) hoặc `train` (cho ảnh active learning). Chia lần đầu cần >= 3 người ngoài `hard_subjects`; `hard_test` do người dùng chỉ định (`--hard-subjects`) vì tập ảnh không có siêu dữ liệu ánh sáng/góc camera.
- Mã người lấy từ tên ảnh theo regex (hoặc CSV); không xác định được thì từ chối thay vì đoán.
- Hộp xoay trong CVAT đổi thành hộp bao trục-song-song (rộng hơn vật thật nếu xoay nhiều). Hộp tràn khỏi ảnh bị cắt; hộp trùng (cùng lớp, IoU >= `duplicate_iou`) bị bỏ và có cảnh báo; hộp nhỏ hơn `min_box_px` sau khi cắt là lỗi.
- Đọc nguyên ảnh để kiểm tra kích thước (áp hướng EXIF như Ultralytics); chậm với tập lớn nhưng bắt được lỗi lệch kích thước.
- Đánh giá luôn chạy ở `eval.detection.conf_floor` (0,001) để vẽ đủ đường cong PR; lớp không có nhãn thật trong tập/nhóm bị loại khỏi trung bình và dự đoán thuộc lớp đó không bị tính là dương tính giả (giống Ultralytics). Với ít mẫu, mọi chỉ số rất không ổn định.
- Nhóm kích thước theo diện tích hộp thật (pixel² ảnh gốc, ngưỡng COCO mặc định 32² và 96²); với ảnh nhiều độ phân giải cần chỉnh `size_area_px`. Giao thức COCO: nhãn ngoài khoảng bị bỏ qua, dự đoán sai nhưng ngoài khoảng cũng bỏ qua.
- Copy-paste offline: vá chữ nhật có viền mờ, chỉ dán chỗ không chồng hộp đã có (IoU <= 0,05), chỉ đọc/ghi `train`, ảnh mới giữ tiền tố ảnh nền (cùng người, cùng clip), ghi manifest để xóa/sinh lại. Có thể tạo vết chữ nhật; cần so val có/không dùng trước khi tin.
- Mô-đun phụ thêm: `data/mini_detection.py`, `train/prelabel.py`, `train/copy_paste.py`, `eval/detection.py`, `cli_yolo.py`.

**Dữ liệu và bộ giả lập**: dataset mini là hình vẽ (hình tròn/chữ nhật), `NoisyOracleDetector` trả nhãn thật có nhiễu, `RandomBoxDetector` trả hộp ngẫu nhiên, `_MockTrainer` không học gì. Tất cả đầu ra từ chúng mang cờ `mock` (JSON/CSV/Markdown/console) và không có ý nghĩa về hiệu năng.

## Giai đoạn 4: TCN, đặc trưng phiên, mô hình khó nuốt, FSM
Bản đầu làm khi chưa có tệp đặc tả; sau đó đã đối chiếu với "MEDTRACK: bộ prompt xây dựng hệ thống" và sửa 4 chỗ lệch (đặc trưng phiên, kết luận FSM, cờ thứ tự + lý do, GBM dự phòng sklearn).

**FSM (`fsm/state_machine.py`)**
- Chuỗi đúng đặc tả: IDLE → PREPARING → PILL_IN_HAND → HAND_TO_MOUTH → PILL_DISAPPEARED → DRINKING ⇄ SWALLOW_PHASE → VERIFIED. Các cạnh phụ (đặt thuốc xuống, rút tay, thuốc xuất hiện lại, thêm ngụm, thử lại) nằm trong `ALLOWED_TRANSITIONS`; FSM không bao giờ đi cạnh ngoài bảng (có test ngẫu nhiên).
- Theo đặc tả, FSM **chỉ** kết luận TAKEN / MISSED / SUSPECTED_NOT_SWALLOWED, kèm `reason` (lý do) và `order_flags`. NEEDS_REVIEW để decision gate quyết định (GĐ 5); DIFFICULTY_SWALLOWING do mô hình phiên.
- Cờ thứ tự: `pill_gone_no_drink` (ví dụ trong đặc tả: thuốc biến mất mà không thấy uống nước), `pill_not_seen_gone`, `drink_before_pill_gone`, `pill_reappeared`, `mouth_check_before_swallow`, `swallow_inferred`, `event_out_of_order`. Ho/nhổ chỉ được tính là cờ khó nuốt khi xảy ra sau khi thuốc đã lên miệng.
- Chạy được không cần TCN (ablation A/B): bằng chứng hình học là độ tin cậy thuốc/cốc/vỉ và khoảng cách tới miệng; có TCN thì dùng thêm xác suất hành động ≥ `action_prob_min`.
- "Đưa lên miệng": ưu tiên vị trí viên thuốc nếu đo được (tay gần miệng mà thuốc ở xa không tính); không đo được thì dùng tay. Lý do: dữ liệu tổng hợp cho thấy tay chạm gần miệng lúc lấy thuốc gây "thử lại" giả.
- Hành vi khi hết giờ (đặc tả không nói, chọn phương án đơn giản): PREPARING, PILL_IN_HAND → MISSED; HAND_TO_MOUTH, PILL_DISAPPEARED → SUSPECTED_NOT_SWALLOWED; DRINKING → SWALLOW_PHASE; SWALLOW_PHASE → VERIFIED (cờ `swallow_inferred`); VERIFIED → TAKEN không mở miệng kiểm tra. Hết clip: kết luận theo `END_OF_CLIP_OUTCOME`. Nhổ thuốc sau lần đưa thuốc lên miệng cuối → SUSPECTED_NOT_SWALLOWED.
- Ngưỡng và timeout là giá trị khởi tạo; đặc tả yêu cầu tinh chỉnh trên validation, việc này **chưa làm** (cần dữ liệu thật).

**TCN (`models/tcn.py`, `train/train_tcn.py`)**
- Đúng đặc tả: 4 khối, 64 kênh, kernel 3, dilation 1/2/4/8, dropout 0,2, residual, GroupNorm; CE có trọng số hoặc focal; augmentation time warp, nhiễu, tắt nhóm, lật trái/phải. Đầu ra tại bước cuối cửa sổ; vùng tiếp nhận 61 ≥ 50 khung.
- **Lỗi đã sửa**: `nn.GroupNorm` trên (B, C, T) lấy thống kê theo cả trục thời gian nên khung tương lai rò vào bước hiện tại (phá tính nhân quả). Test nhân quả phát hiện; nay GroupNorm tính riêng từng bước (`StepGroupNorm`).
- Chuẩn hóa z-score chỉ trên giá trị quan sát được của train; giá trị không quan sát được → 0, cột mask giữ nguyên; lưu trong checkpoint.
- Bỏ cửa sổ nhãn nhiễu ở biên ở cả train và val (`tcn.drop_noisy_windows`). macro-F1 = trung bình các lớp có mẫu thật.
- Xác suất theo cửa sổ cho fusion: `predict_proba`. Xác suất theo khung (offline): mỗi cửa sổ phủ `stride` khung mới nhất.

**Mô hình khó nuốt**
- Đặc trưng phiên: 10 cột đầu đúng tên trong đặc tả mục 6 (`num_sips`, `time_pill_in_mouth_to_end`, `num_head_tilts`, `num_cough_events`, `chewing_flag`, `spit_out_flag`, `num_retries`, `mar_mean_swallow`, `mar_max_swallow`, `jaw_motion_energy`), thêm 6 cột bổ sung.
  - `num_head_tilts`: đếm đoạn |head_pitch − trung vị phiên| ≥ `head_tilt_deg` (12°). Dùng trị tuyệt đối vì dấu head_pitch chưa kiểm với video thật.
  - `chewing_flag`: không có nhãn nhai nên ước lượng gián tiếp: độ lệch chuẩn chin_vy từ khi thuốc lên miệng tới ngụm đầu ≥ `chewing_chin_energy_min` (0,2 IOD/s, khởi tạo). Trên dữ liệu tổng hợp cờ khớp đúng S7.
  - grimace vẫn không tính được (xem GĐ 0).
- Nhãn dương mặc định: outcome = DIFFICULTY_SWALLOWING (`difficulty.target`, tùy chọn `any_flag`).
- GBM: LightGBM; thiếu LightGBM thì tự dùng sklearn GradientBoostingClassifier (đặc tả). Thư viện thực dùng ghi trong metrics.json/report.md.
- Mức quan trọng: gain/impurity (GBM), |hệ số| chuẩn hóa (logistic), và hoán vị trên val (tăng Brier) cho cả ba mô hình. Chưa dùng SHAP (đặc tả cho phép "SHAP hoặc hệ số"; tránh thêm thư viện).
- Luật: dương nếu nhiều ngụm, kéo dài, ho, thử lại hoặc nhai. Trên dữ liệu tổng hợp luật báo nhầm S4 và S7 (có cờ nhưng nhãn TAKEN); đây là hệ quả của định nghĩa kịch bản, không phải lỗi mã.

**Kết quả trên dữ liệu tổng hợp**: TCN và GBM/logistic gần như tuyệt đối vì dữ liệu tổng hợp tách lớp quá dễ. Các con số này **chỉ chứng minh đường ống chạy đúng**.

## Giai đoạn 5: decision gate, VLM, sự kiện, cảnh báo, lịch, chạy offline/thời gian thực
Theo "Prompt giai đoạn 5" và đặc tả mục 8-11. Chỗ đặc tả không nói rõ, chọn phương án đơn giản nhất như dưới đây.

**Decision gate (`fusion/decision_gate.py`)**
- Lớp của p_loc là 4 kết luận có nhãn thật (TAKEN, MISSED, SUSPECTED_NOT_SWALLOWED, DIFFICULTY_SWALLOWING). NEEDS_REVIEW không phải một lớp: gate trả về nó khi VLM xung đột mạnh với p_loc. `probabilities` trong Event JSON là phân phối trên 4 lớp này.
- `s_fsm` = kết luận FSM (one-hot 4 chiều; FSM không bao giờ ra DIFFICULTY).
- `p_act_pooled`: đặc tả không nói cách gộp. Chọn: lọc trung vị theo thời gian rồi lấy mức xác suất mà hành động **giữ được ít nhất k cửa sổ liên tiếp** (max theo phiên của min trượt k cửa sổ). Đây là cách hiện thực "chỉ phát khi giữ ≥ k cửa sổ liên tiếp" cho chế độ cấp phiên. Có thêm chế độ hysteresis.
- `conflict`: đặc tả viết "argmax(p_act_pooled) khác kết luận FSM", nhưng hai thứ này khác không gian (hành động và kết luận). Cách hiểu: đổi chuỗi hành động thành kết luận ngụ ý (nhổ → SUSPECTED; không đưa thuốc lên miệng → MISSED; lên miệng mà không uống nước → SUSPECTED; còn lại → TAKEN), rồi so với FSM. Ngưỡng "có mặt" là `fusion.action_presence_thr`.
- p_vlm: confidence của VLM dồn cho lớp được ánh xạ (không uống → MISSED; uống, không nước → SUSPECTED; có dấu hiệu khó nuốt → DIFFICULTY; nhổ → SUSPECTED), phần còn lại chia đều.
- "VLM xung đột mạnh": argmax khác nhau **và** L1(p_loc, p_vlm) ≥ `vlm_strong_conflict_l1`. Mặc định đổi từ 1,0 lên **1,5**, vì một câu trả lời VLM gần như đều (confidence 0,3) đã có L1 ≈ 1,3 với p_loc tự tin.
- Chưa có fusion_params.json thì gate dùng trọng số KHỞI TẠO (tin FSM; p_sess cao đẩy sang DIFFICULTY). Lệnh `run` in cảnh báo khi đang dùng trọng số này.
- Không có VLM thì gate không trả NEEDS_REVIEW, kể cả khi có conflict (đặc tả chỉ nói NEEDS_REVIEW khi VLM xung đột). Conflict vẫn được ghi vào lý do.

**fit_fusion**: Wf là hồi quy softmax (numpy, Adam, L2, trọng số lớp cân bằng), học trên val. Grid gồm k (luôn); tau_m, lam (chỉ khi có VLM, vì không có VLM chúng không ảnh hưởng). Mục tiêu: recall trung bình của MISSED và DIFFICULTY cao nhất, với ràng buộc cảnh báo giả/giờ. Cảnh báo giả = phiên có nhãn thật TAKEN mà hệ thống phát cảnh báo. Wf học và chấm trên cùng val nên số val lạc quan; báo cáo ghi rõ.

**Khung then chốt**: theo sự kiện của FSM (thuốc rời tay, ly gần miệng, pha nuốt, cuối phiên); thiếu thì lấy đỉnh xác suất TCN, cuối cùng mới tới điểm giữa khoảng trống lớn nhất. Tối đa `max_frames`, cách nhau ≥ 0,25 s.

**VLM**
- Đã đối chiếu SDK `anthropic` 2.20: `messages.create(model, max_tokens, system, messages, timeout)`, ảnh base64 JPEG, `usage.input_tokens/output_tokens`. SDK này **không còn tham số `temperature`**, nên `vlm.temperature` không được gửi. Model `claude-sonnet-5-5` có trong danh sách model của SDK.
- Thử lại tối đa `max_retries` = 2 lần (tổng 3 lần gọi); lần thử lại kèm lời nhắc sửa định dạng. Lỗi mạng cũng tính là một lần thử. Hết lượt thì p_vlm = None.
- Làm mờ mặt: hộp mặt lấy từ điểm mốc MediaPipe Face của chính khung đó. **OpenCV 5 đã bỏ Haar cascade** (phát hiện khi chạy test), nên Haar chỉ còn là dự phòng nếu bản OpenCV còn có. Nếu bật làm mờ mà không biết vị trí mặt (không chạy MediaPipe), khung đó **không được gửi**. Nếu MediaPipe đã chạy và không thấy mặt thì gửi ảnh nguyên trạng.
- Chi phí ước tính = None khi chưa điền giá vào `vlm.price_per_mtok_*`; không tự đặt giá.

**Sự kiện, cảnh báo, lịch**
- Event JSON: mỗi phiên một tệp + `events.jsonl`. `evidence` gồm các khung then chốt, cờ thứ tự và lý do quyết định. `model_versions` gồm phiên bản mã, git hash, sha256 rút gọn của từng tệp mô hình, VLM, và trạng thái stacking (fitted / prior).
- Chế độ tệp: `timestamp_start` = thời điểm bắt đầu xử lý, vì tệp video không cho biết giờ quay tin cậy.
- Cảnh báo chỉ cho các kết luận trong `alerts.alert_outcomes`. Giới hạn chung cho mọi kênh là `min_interval_sec` và `max_per_hour` (cửa sổ 60 phút trượt); cảnh báo bị chặn được đếm lại.
- Lịch: hết cửa sổ mà không có phiên nào bắt đầu (FSM vẫn IDLE) thì phát MISSED, mỗi cửa sổ một lần. Cửa sổ đã kết thúc trước khi chương trình khởi động thì không báo. Cửa sổ qua nửa đêm và múi giờ được xử lý theo `schedule.timezone`. Trên Windows cần gói `tzdata` (đã thêm vào phụ thuộc).

**Thời gian thực**
- Luồng đọc khung → hàng đợi giới hạn. Với camera, hàng đợi đầy thì bỏ khung cũ nhất; với tệp thì chờ, không bỏ khung.
- FSM chạy theo luồng chỉ để phát hiện bắt đầu/kết thúc phiên. Khi phiên kết thúc, cả bộ đệm của phiên được chạy lại bằng `SessionPipeline`, nên kết quả giống chế độ offline.
- VLM chạy trong ThreadPoolExecutor; vòng lặp chính không chờ (có test với VLM chậm 0,4 s).
- Khi IDLE chỉ giữ 50 khung đệm. Phiên dài quá `runtime.max_session_sec` (300 s) bị kết thúc như hết clip, để chống vòng lặp vô hạn (ví dụ cảnh lặp lại).
- Ảnh cho VLM: JPEG thu nhỏ mỗi giây và ở mỗi lần FSM chuyển trạng thái; chỉ lưu khi VLM bật.
- Ctrl+C: kết luận phiên đang dở, chờ VLM tối đa `vlm.timeout_sec`, giải phóng camera.

**Chưa kiểm chứng được ở môi trường này**: gọi Claude thật (không có khóa API), gửi Telegram thật, webcam thật (realtime chỉ test bằng nguồn khung giả), và chất lượng gate trên dữ liệu thật.

**Thư viện mới**: `tzdata` (chỉ Windows, dữ liệu múi giờ cho `zoneinfo`). `anthropic` đã có sẵn trong nhóm `vlm` từ GĐ 0.

**Sửa nhỏ khác**: scikit-learn 1.10 đổi tham số `C` của LogisticRegression thành `alpha = 1/C` (cùng kết quả). Mã tự chọn đúng tham số theo phiên bản đã cài, nên hết cảnh báo FutureWarning.

## Giai đoạn 6: đánh giá, ablation A-F, độ bền, báo cáo, ONNX, tái lập
Theo "Prompt giai đoạn 6" và đặc tả mục 14.

**Ablation (`eval/ablation.py`)**
- "Tắt một khối" = đặt nhóm đặc trưng của khối đó về 0 (cả mask) trước mọi bước sau, đúng như khi khối đó không chạy. Tắt MediaPipe thì cũng mất các đặc trưng cần tham chiếu miệng.
- Mỗi cấu hình học decision gate **riêng** trên val (cùng `grid_search` với fit-fusion), vì các cấu hình có đầu vào stacking khác nhau. Đánh giá trên test + hard_test chỉ khi `--final-test`; nếu không thì đánh giá trên val và báo cáo ghi rõ là lạc quan.
- **A (chỉ YOLO)**: trong thiết kế đặc trưng hiện tại, mọi khoảng cách tới miệng cần điểm mốc mặt. Vì vậy A không bao giờ thấy thuốc lên miệng, FSM luôn cho cùng một kết luận, và A chỉ đoán được một nhãn cố định. Đây là giới hạn thật của cấu hình "YOLO + luật" với đặc trưng này, không phải lỗi; đã ghi trong README.
- **E (chỉ VLM toàn clip)**: VLM nhận `max_frames` khung cách đều trên toàn clip, kết luận = argmax của p_vlm, VLM lỗi thì NEEDS_REVIEW. Trên dữ liệu tổng hợp không có ảnh, nên D và E chỉ chạy được với VLM giả lập và kết quả không có ý nghĩa; báo cáo ghi rõ.
- `vlm.backend` mặc định là `mock`, nên D và E chạy với VLM giả lập kể cả khi không truyền `--mock-vlm` (luôn có ghi chú "VLM GIẢ LẬP"). Dùng VLM thật: đặt `vlm.backend: anthropic` và biến môi trường khóa API; thiếu khóa thì cấu hình đó bị bỏ qua và có ghi lý do.
- Cặp so sánh: B/A, C/B, D/C, F/C, D/E (mỗi cặp thêm hoặc đổi đúng một khối).

**Chỉ số**
- F1 theo đoạn @IoU 0,5 (kiểu MS-TCN): mỗi đoạn dự đoán khớp tối đa một đoạn thật cùng nhãn có IoU lớn nhất ≥ 0,5. Bỏ qua lớp `idle`. Macro trên các lớp có đoạn thật.
- Để đánh giá đoạn, xác suất cửa sổ được gán cho các khung **ở giữa cửa sổ** (`align="center"`), vì nhãn đa số đại diện cho giữa cửa sổ. FSM khi chạy vẫn dùng căn cuối cửa sổ (nhân quả). Căn theo cuối cửa sổ làm F1 đoạn tụt từ 0,875 xuống 0,158 trên cùng dữ liệu (trễ khoảng nửa cửa sổ), nên đây là lựa chọn có ảnh hưởng lớn.
- F1 cờ khó nuốt: micro trên các cặp (phiên, cờ).
- Thời gian xử lý trong ablation là thời gian **sau perception** (từ đặc trưng tới kết luận), không gồm YOLO/MediaPipe.

**Bootstrap và kiểm định**: lấy mẫu lại có hoàn lại theo NGƯỜI (người được chọn hai lần thì góp phiên hai lần), CI phân vị. So sánh cặp: paired bootstrap theo người (phép chính) và McNemar (nhị thức chính xác khi b + c < 25). McNemar coi các phiên độc lập nên chỉ là tham khảo.

**Độ bền**
- Theo `lighting`, `camera_angle`, `accessories`. Trường `accessories` mới thêm vào sessions.json, là tùy chọn, mặc định rỗng; dữ liệu tổng hợp không có nên báo cáo ghi "không so sánh được".
- "Người mới": mọi người ở test/hard_test đều không có trong train (chia theo người), nên so sánh test với hard_test (người giữ riêng).
- "Thuốc mới": `pill_type` không có trong train.
- Lát cắt dưới 10 phiên bị đánh dấu "ít mẫu".

**ONNX**
- TCN: bộ xuất mới của PyTorch (torch.export, cần `onnxscript`); thiếu thì dùng bộ xuất TorchScript cũ. Đã kiểm tra khớp với PyTorch: chênh lệch tối đa khoảng 2e-6.
- YOLO26: `YOLO(weights).export(format="onnx")` của Ultralytics 8.4. Chưa chạy thật ở đây vì không có trọng số; test chỉ kiểm tra cách gọi bằng lớp giả.
- Tốc độ là trung vị độ trễ batch 1 trên máy đang chạy, ghi kèm thông tin máy; không phải chỉ số của mô hình.

**Tái lập**: `medtrack reproduce` / `make reproduce`. Chạy hai lần cùng seed cho cùng dự đoán ở mọi phiên (có test); chỉ cột thời gian đo khác nhau.

**Webcam Windows**: sau báo lỗi MSMF "can't grab frame" trên máy người dùng, `open_camera` đọc thử một khung, lỗi thì thử lại bằng DirectShow; vẫn lỗi thì in hướng dẫn (ứng dụng khác đang dùng camera, quyền Privacy, nắp che). Chưa kiểm chứng trên máy thật.

**Thư viện mới**: nhóm `onnx` (onnx, onnxruntime, onnxscript), chỉ cần cho xuất ONNX. Hình dùng matplotlib, đã có sẵn qua Ultralytics; thiếu thì bỏ qua phần vẽ hình.
