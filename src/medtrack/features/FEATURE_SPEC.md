# FEATURE_SPEC — đặc trưng mỗi khung hình

> Tệp này được SINH từ `src/medtrack/features/spec.py` bằng `make feature-spec`. Không sửa tay.

## 1. Tổng quan

- 27 chiều đặc trưng + 4 cờ mask = **31** chiều đầu vào cho mỗi khung (thứ tự: đặc trưng theo bảng dưới, rồi các mask).
- Tần số lấy mẫu mặc định 20 FPS; cửa sổ 50 khung (2,5 s), bước 10 khung (0,5 s).
- Hệ tọa độ ảnh: x tăng sang phải, y tăng xuống dưới. Mọi khoảng cách/vận tốc chuẩn hóa theo **IOD** = |p33 − p263| (khoảng cách hai khóe mắt ngoài, pixel) để không phụ thuộc khoảng cách tới camera.
- Tâm miệng = trung bình các điểm mốc Face Mesh 13, 14, 78, 308.
- Tay được chọn = tay có cổ tay (điểm 0) gần tâm miệng nhất (khi không có tham chiếu miệng thì lấy tay có điểm tin cậy cao nhất); vì vậy không có đặc trưng riêng cho tay trái/phải.
- Đặc trưng YOLO chỉ dùng các lớp đã gộp pill/capsule, cup, blister_pack/pill_bottle; spoon, straw, hand được bỏ qua ở bản này.
- Tọa độ tính bằng pixel của chính khung đưa vào (điểm mốc chuẩn hóa nhân với (rộng, cao)) nên MAR không bị méo theo tỉ lệ khung hình.
- Vận tốc = chênh lệch giữa hai khung được lấy mẫu liên tiếp × fps lấy mẫu danh định.
- Mọi chiều đều hữu hạn (không NaN/Inf).

## 2. Bảng đặc trưng

| # | Tên | Nhóm | Đơn vị | Cách tính | Giá trị khi thiếu |
|---|-----|------|--------|-----------|-------------------|
| 0 | `pill_conf` | yolo | 0-1 | Độ tin cậy lớn nhất trong các lớp [pill, capsule] của YOLO trên khung | Không phát hiện → 0 (conf = 0 chính là chỉ báo vắng mặt); yolo_ok = 0 → giữ-suy-giảm rồi 0 |
| 1 | `pill_dx` | yolo | IOD | (x tâm hộp pill − x tâm miệng) / IOD; dương = sang phải ảnh | 0 nếu conf = 0 hoặc không có tham chiếu miệng hợp lệ (face_ok = 0); yolo_ok = 0 → giữ-suy-giảm rồi 0 |
| 2 | `pill_dy` | yolo | IOD | (y tâm hộp pill − y tâm miệng) / IOD; dương = xuống dưới ảnh | 0 nếu conf = 0 hoặc không có tham chiếu miệng hợp lệ (face_ok = 0); yolo_ok = 0 → giữ-suy-giảm rồi 0 |
| 3 | `pill_dist` | yolo | IOD | sqrt(pill_dx² + pill_dy²) | 0 nếu conf = 0 hoặc không có tham chiếu miệng hợp lệ (face_ok = 0); yolo_ok = 0 → giữ-suy-giảm rồi 0 |
| 4 | `cup_conf` | yolo | 0-1 | Độ tin cậy lớn nhất trong các lớp [cup] của YOLO trên khung | Không phát hiện → 0 (conf = 0 chính là chỉ báo vắng mặt); yolo_ok = 0 → giữ-suy-giảm rồi 0 |
| 5 | `cup_dx` | yolo | IOD | (x tâm hộp cup − x tâm miệng) / IOD; dương = sang phải ảnh | 0 nếu conf = 0 hoặc không có tham chiếu miệng hợp lệ (face_ok = 0); yolo_ok = 0 → giữ-suy-giảm rồi 0 |
| 6 | `cup_dy` | yolo | IOD | (y tâm hộp cup − y tâm miệng) / IOD; dương = xuống dưới ảnh | 0 nếu conf = 0 hoặc không có tham chiếu miệng hợp lệ (face_ok = 0); yolo_ok = 0 → giữ-suy-giảm rồi 0 |
| 7 | `cup_dist` | yolo | IOD | sqrt(cup_dx² + cup_dy²) | 0 nếu conf = 0 hoặc không có tham chiếu miệng hợp lệ (face_ok = 0); yolo_ok = 0 → giữ-suy-giảm rồi 0 |
| 8 | `container_conf` | yolo | 0-1 | Độ tin cậy lớn nhất trong các lớp [blister_pack, pill_bottle] của YOLO trên khung | Không phát hiện → 0 (conf = 0 chính là chỉ báo vắng mặt); yolo_ok = 0 → giữ-suy-giảm rồi 0 |
| 9 | `container_dx` | yolo | IOD | (x tâm hộp container − x tâm miệng) / IOD; dương = sang phải ảnh | 0 nếu conf = 0 hoặc không có tham chiếu miệng hợp lệ (face_ok = 0); yolo_ok = 0 → giữ-suy-giảm rồi 0 |
| 10 | `container_dy` | yolo | IOD | (y tâm hộp container − y tâm miệng) / IOD; dương = xuống dưới ảnh | 0 nếu conf = 0 hoặc không có tham chiếu miệng hợp lệ (face_ok = 0); yolo_ok = 0 → giữ-suy-giảm rồi 0 |
| 11 | `container_dist` | yolo | IOD | sqrt(container_dx² + container_dy²) | 0 nếu conf = 0 hoặc không có tham chiếu miệng hợp lệ (face_ok = 0); yolo_ok = 0 → giữ-suy-giảm rồi 0 |
| 12 | `mar` | face | - | MAR = \|y13 − y14\| / \|x78 − x308\| (Face Mesh: môi trong trên/dưới, hai khóe miệng) | face_ok = 0 → giữ-suy-giảm ≤ 0,5 s rồi 0 |
| 13 | `head_pitch` | face | độ | Góc gật đầu (độ), phân rã Euler (YXZ) của ma trận biến đổi khuôn mặt `facial_transformation_matrixes` của FaceLandmarker, nhân `features.head_pose_sign.pitch`. Quy ước dấu CHƯA kiểm với video thật | face_ok = 0 → giữ-suy-giảm ≤ 0,5 s rồi 0 |
| 14 | `head_yaw` | face | độ | Góc xoay đầu (độ), cùng nguồn với head_pitch, nhân `features.head_pose_sign.yaw`. Quy ước dấu CHƯA kiểm với video thật | face_ok = 0 → giữ-suy-giảm ≤ 0,5 s rồi 0 |
| 15 | `chin_vy` | face | IOD/s | (y152_t − y152_{t−1}) · fps / IOD; dương = cằm đi xuống; khung đầu tiên hoặc khi mặt vừa xuất hiện lại = 0 | face_ok = 0 → giữ-suy-giảm ≤ 0,5 s rồi 0 |
| 16 | `eye_dist_rel` | face | tỉ lệ chiều cao ảnh | \|p33 − p263\| / chiều cao ảnh; thay cho khoảng cách tới camera | face_ok = 0 → giữ-suy-giảm ≤ 0,5 s rồi 0 |
| 17 | `hand_index_mouth_dist` | hand | IOD | \|p8 − tâm miệng\| / IOD (đầu ngón trỏ) | 0 nếu hand_ok = 0 hoặc không có tham chiếu miệng (face_ok = 0) |
| 18 | `hand_thumb_mouth_dist` | hand | IOD | \|p4 − tâm miệng\| / IOD (đầu ngón cái) | 0 nếu hand_ok = 0 hoặc không có tham chiếu miệng (face_ok = 0) |
| 19 | `hand_wrist_mouth_dist` | hand | IOD | \|p0 − tâm miệng\| / IOD (cổ tay) | 0 nếu hand_ok = 0 hoặc không có tham chiếu miệng (face_ok = 0) |
| 20 | `hand_wrist_speed` | hand | IOD/s | min \|p0_t − p0_prev\| · fps / IOD, lấy trên các cổ tay của khung trước (tránh nhảy khi đổi tay được chọn); không có cổ tay khung trước (tay vừa xuất hiện) = 0 | 0 nếu hand_ok = 0 hoặc không có tham chiếu miệng (face_ok = 0) |
| 21 | `hand_pinch_dist` | hand | IOD | \|p4 − p8\| / IOD (khoảng cách kẹp ngón cái - ngón trỏ) | 0 nếu hand_ok = 0 hoặc không có tham chiếu miệng (face_ok = 0) |
| 22 | `hand_openness` | hand | - | trung bình \|p_i − p0\| với i ∈ {4, 8, 12, 16, 20}, chia cho \|p9 − p0\| (độ mở bàn tay) | hand_ok = 0 → giữ-suy-giảm ≤ 0,5 s rồi 0 |
| 23 | `pose_head_tilt` | pose | độ | Góc giữa vectơ (trung điểm vai 11,12 → mũi 0) và phương thẳng đứng trên ảnh 2D; có dấu theo chiều trái-phải. Chỉ phản ánh nghiêng bên; ngả ra sau dựa vào head_pitch | pose_ok = 0 → giữ-suy-giảm ≤ 0,5 s rồi 0 |
| 24 | `pose_elbow_angle` | pose | độ | Góc tại khuỷu (vai-khuỷu-cổ tay) của tay có cổ tay gần miệng hơn, chọn theo tâm miệng của chính Pose (trung điểm 9, 10) nên không phụ thuộc mặt: (11,13,15) hoặc (12,14,16) | pose_ok = 0 → giữ-suy-giảm ≤ 0,5 s rồi 0 |
| 25 | `pose_wrist_dx` | pose | IOD | (x cổ tay pose − x tâm miệng) / IOD của tay gần miệng hơn; dự phòng khi Hand mất | 0 nếu pose_ok = 0 hoặc không có tham chiếu miệng (face_ok = 0) |
| 26 | `pose_wrist_dy` | pose | IOD | (y cổ tay pose − y tâm miệng) / IOD; dương = xuống dưới ảnh | 0 nếu pose_ok = 0 hoặc không có tham chiếu miệng (face_ok = 0) |

## 3. Cờ mask

| # | Tên | Ý nghĩa |
|---|-----|---------|
| 27 | `yolo_ok` | 1 nếu YOLO chạy được trên khung (không phát hiện được vật nào vẫn là 1) |
| 28 | `face_ok` | 1 nếu FaceLandmarker thấy mặt |
| 29 | `hand_ok` | 1 nếu HandLandmarker thấy ít nhất một bàn tay |
| 30 | `pose_ok` | 1 nếu PoseLandmarker thấy người |

## 4. Quy tắc khi thiếu dữ liệu

1. **Giữ-suy-giảm**: khi một nhóm mất, giữ giá trị hợp lệ gần nhất tối đa `features.hold_max_sec` (mặc định 0,5 s) với trọng số giảm tuyến tính `1 − tuổi/hold`. Trong thời gian giữ, mask = 1.
2. Hết thời gian giữ: đặt **toàn bộ nhóm về 0 và mask = 0**. Bất biến: `mask = 0 ⇒ mọi đặc trưng của nhóm = 0` (kiểm bằng `count_mask_violations`).
3. Tuyệt đối không điền 0 mà không có chỉ báo: với đặc trưng vật thể, `conf = 0` là chỉ báo vắng mặt; với đặc trưng nhóm, đó là mask.
4. **Phụ thuộc tham chiếu mặt**: các đặc trưng đánh dấu ở mục 5 cần tâm miệng và IOD từ nhóm face. Trong thời gian giữ, chúng được tính theo tham chiếu mặt được giữ (không suy giảm). Khi `face_ok = 0` (sau thời gian giữ) chúng bị đặt về 0 dù nhóm chứa chúng vẫn có mask = 1; mô hình phân biệt được nhờ `face_ok = 0` cùng khung.
5. Không bao giờ dùng NaN làm giá trị thiếu.

## 5. Đặc trưng cần tham chiếu mặt (tâm miệng / IOD)

`pill_dx`, `pill_dy`, `pill_dist`, `cup_dx`, `cup_dy`, `cup_dist`, `container_dx`, `container_dy`, `container_dist`, `hand_index_mouth_dist`, `hand_thumb_mouth_dist`, `hand_wrist_mouth_dist`, `hand_wrist_speed`, `hand_pinch_dist`, `pose_wrist_dx`, `pose_wrist_dy`.

## 6. Augmentation lật trái/phải

Khi lật ảnh theo chiều ngang, đảo dấu các đặc trưng: `pill_dx`, `cup_dx`, `container_dx`, `head_yaw`, `pose_head_tilt`, `pose_wrist_dx`. Do không có đặc trưng riêng từng bàn tay nên không cần hoán đổi tay trái/phải.

## 7. Ngoài vector khung

Đặc trưng dẫn xuất theo cửa sổ (năng lượng chuyển động cằm/cổ, tỉ lệ khung có `pill_conf` > ngưỡng) tính ở `features/windowing.py` (GĐ 2), không thuộc vector này.

## 8. Chưa xác nhận

- Quy ước dấu của `head_pitch`, `head_yaw` (lấy từ ma trận biến đổi khuôn mặt) chưa kiểm với video thật; đổi dấu bằng `features.head_pose_sign` trong cấu hình.
- Chỉ số điểm mốc Pose/Hand ngoài danh sách trong đặc tả đề tài (Hand 9, 12, 16, 20; Pose 0, 9, 10, 11-16; Face-Mesh không dùng thêm điểm nào) lấy từ sơ đồ MediaPipe chuẩn, chưa đối chiếu với mô hình thật.
- Dấu hiệu nhăn mặt (grimace) không suy ra được từ các đặc trưng trên; hiện chỉ dựa vào VLM.
