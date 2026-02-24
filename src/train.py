import os
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader

# ==========================================
# 1. ĐỊNH NGHĨA CÁCH ĐỌC DỮ LIỆU (DATASET)
# ==========================================
class HandLandmarkDataset(Dataset):
    def __init__(self, csv_file):
        # Đọc file CSV bằng Pandas
        self.data = pd.read_csv(csv_file, header=None)
        
        # Cột 0 là Nhãn (Label: 0, 1, 2, 3...)
        self.labels = torch.tensor(self.data.iloc[:, 0].values, dtype=torch.long)
        
        # Cột 1 đến 63 là Đặc trưng (Features: x, y, z)
        self.features = torch.tensor(self.data.iloc[:, 1:].values, dtype=torch.float32)

    def __len__(self):
        return len(self.data) # Trả về tổng số dòng data

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx] # Bốc 1 dòng data ra

# ==========================================
# 2. BÊ NGUYÊN KIẾN TRÚC MẠNG NƠ-RON VÀO ĐÂY
# ==========================================
def label_dict_from_config_file(relative_path):
    with open(relative_path,"r") as f:
       label_tag = yaml.full_load(f)["gestures"]
    return label_tag

class NeuralNetwork(nn.Module):
    def __init__(self):
        super(NeuralNetwork, self).__init__()
        list_label = label_dict_from_config_file("../config/hand_gesture.yaml") # Sửa lại đường dẫn nếu cần
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(63, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(p=0.4),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(p=0.4),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(p=0.6),
            nn.Linear(128, len(list_label)),
        )
        
    def forward(self, x):
        return self.linear_relu_stack(x)

# ==========================================
# 3. VÒNG LẶP HUẤN LUYỆN (TRAINING LOOP)
# ==========================================
def train_model():
    # 3.1. Load Data bằng DataLoader (Cắt data thành từng cụm nhỏ Mini-batch)-
    train_dataset = HandLandmarkDataset('../data/landmark_train.csv')
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    
    # 3.2. Khởi tạo Não bộ, Hàm Phạt (Loss) và Thợ máy (Optimizer)
    model = NeuralNetwork()
    
    # Dùng CrossEntropyLoss cho bài toán Multi-class (Nó đã bao gồm Softmax)
    criterion = nn.CrossEntropyLoss() 
    
    # Dùng Adam Optimizer thay vì SGD cho tốc độ bàn thờ
    optimizer = optim.Adam(model.parameters(), lr=0.001) 
    
    epochs = 50 # Số lần cho máy học đi học lại toàn bộ quyển sách
    print("🚀 BẮT ĐẦU HUẤN LUYỆN...")
    
    for epoch in range(epochs):
        model.train() # Bật chế độ đi học (Kích hoạt Dropout)
        total_loss = 0
        
        # Lặp qua từng Batch (64 dòng data một lúc)
        for batch_features, batch_labels in train_loader:
            
            # Bước 1: Forward Pass (Đoán thử)
            outputs = model(batch_features) 
            
            # Bước 2: Tính Loss (Tính xem đoán sai bao nhiêu)
            loss = criterion(outputs, batch_labels) 
            
            # Bước 3 & 4: Backprop & Update (Nhận lỗi và Sửa não)
            optimizer.zero_grad() # Xóa đạo hàm cũ
            loss.backward()       # Tính đạo hàm mới
            optimizer.step()      # Cập nhật trọng số W và b
            
            total_loss += loss.item()
            
        # In ra tiến độ học tập
        avg_loss = total_loss / len(train_loader)
        if (epoch + 1) % 5 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}')
            
    # ==========================================
    # 4. LƯU NÃO BỘ RA FILE .PTH
    # ==========================================
    os.makedirs('../models', exist_ok=True)
    save_path = '../models/model_hand_gesture_best.pth'
    torch.save(model.state_dict(), save_path)
    print(f"✅ Đã huấn luyện xong! File não bộ lưu tại: {save_path}")

if __name__ == "__main__":
    train_model()