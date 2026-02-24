# ✋ Hand Gesture Simulation & Control System

## 📖 Giới thiệu (Introduction)
Dự án **Hand Gesture Simulation** là một hệ thống ứng dụng Trí tuệ Nhân tạo (Computer Vision & Deep Learning) để nhận diện cử chỉ tay theo thời gian thực (Real-time) qua Webcam. Từ các cử chỉ này, hệ thống sẽ phân loại và xuất ra các lệnh điều khiển giả lập (Bật/Tắt các thiết bị đèn) hoặc gửi tín hiệu điều khiển xuống phần cứng vật lý thông qua giao thức Modbus.

**Các công nghệ cốt lõi:**
* **OpenCV:** Xử lý luồng video từ Webcam.
* **MediaPipe (Google):** Trích xuất tọa độ 3D của 21 khớp xương bàn tay (Hand Landmarks).
* **PyTorch:** Xây dựng và huấn luyện Mạng Nơ-ron nhân tạo (Multi-Layer Perceptron - MLP) để phân loại cử chỉ.
* **Pandas & NumPy:** Xử lý và biến đổi dữ liệu ma trận.

---

## 📂 Cấu trúc dự án (Project Structure)

```text
hand_gesture_project/
│
├── data/                      # Chứa tập dữ liệu tọa độ (CSV) để huấn luyện
├── models/                    # Nơi lưu trữ "Não bộ" (Trọng số mô hình) sau khi train
├── config/                    # File cấu hình nhãn (Labels)
├── src/                       # Mã nguồn chính của dự án
│   ├── generate_landmark_data.py   # Code thu thập dữ liệu
│   ├── train.py                    # Code huấn luyện AI
│   ├── detect_simulation.py        # Code chạy thực tế và mô phỏng
│   └── controller.py               # Code giao tiếp Modbus
├── requirements.txt           # Danh sách thư viện
└── README.md                  # Tài liệu dự án