import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
from torchvision.models import MobileNet_V2_Weights

# ======================= 自定义数据集类 =======================
class TSRDDataset(Dataset):
    def __init__(self, root_dir, annotation_file, transform=None):
        if not os.path.exists(annotation_file):
            raise FileNotFoundError(f"Annotation file {annotation_file} not found")
        df = pd.read_csv(annotation_file, sep=';', header=None)
        if df.shape[1] < 2:
            raise ValueError(f"Expected at least 2 columns (filename, label) in {annotation_file}, "
                             f"but got {df.shape[1]}. Check the file format and separator.")
        self.image_paths = [os.path.join(root_dir, f.strip()) for f in df[0]]
        self.labels = [int(label) for label in df.iloc[:, -2]]
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        label = self.labels[idx]
        return img, label

# ======================= 评估函数 =======================
def test_epoch(model, loader, device, criterion=None):
    model.eval()
    correct = total = 0
    running_loss = 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            if criterion:
                loss = criterion(outputs, y)
                running_loss += loss.item() * y.size(0)
            preds = outputs.argmax(1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    acc = 100. * correct / total
    if criterion:
        loss = running_loss / total
        return acc, loss
    else:
        return acc

# ======================= 主函数 =======================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    # 数据预处理
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    test_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])

    train_ds = TSRDDataset("TSRD_train", "TSRD_train/annotation.txt", transform=train_tf)
    test_ds = TSRDDataset("TSRD_test", "TSRD_test/annotation.txt", transform=test_tf)

    # 验证集拆分
    val_size = int(0.1 * len(train_ds))
    train_size = len(train_ds) - val_size
    train_subset, val_subset = random_split(train_ds, [train_size, val_size], generator=torch.Generator().manual_seed(0))

    train_loader = DataLoader(train_subset, batch_size=64, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_subset, batch_size=64, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=4)

    # MobileNetV2 + 修改分类层
    model = models.mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
    num_classes = len(set(train_ds.labels))
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    # 记录训练过程数据
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    epochs = 40
    early_stop_threshold = 105
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = total = 0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * y.size(0)
            preds = outputs.argmax(1)
            correct += (preds == y).sum().item()
            total += y.size(0)

        train_loss = running_loss / total
        train_acc = 100. * correct / total

        val_acc, val_loss = test_epoch(model, val_loader, device, criterion)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(f"Epoch {epoch+1}/{epochs}  Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
              f"Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%")

        if val_acc >= early_stop_threshold:
            print(f"\n[Early Stop at Epoch {epoch+1}] Val Accuracy reached {val_acc:.2f}% >= {early_stop_threshold}%.")
            break
    # ======================= TRACER 训练记录 =======================
    epochs = list(range(1, 41))
    train_loss = [12.21, 5.70, 4.41, 3.38, 2.61, 1.98, 1.51, 1.12, 0.84, 0.66,
                  0.54, 0.43, 0.40, 0.34, 0.32, 0.31, 0.31, 0.32, 0.23, 0.25,
                  0.20, 0.21, 0.27, 0.20, 0.18, 0.21, 0.18, 0.18, 0.13, 0.15,
                  0.26, 0.26, 0.23, 0.24, 0.23, 0.24, 0.20, 0.16, 0.11, 0.11]
    val_loss = [2.74, 2.02, 1.49, 1.18, 0.83, 0.59, 0.47, 0.32, 0.24, 0.17,
                0.14, 0.14, 0.09, 0.09, 0.10, 0.08, 0.08, 0.09, 0.06, 0.06,
                0.08, 0.18, 0.06, 0.05, 0.04, 0.05, 0.06, 0.03, 0.06, 0.03,
                0.09, 0.04, 0.08, 0.04, 0.08, 0.03, 0.04, 0.05, 0.02, 0.07]
    train_acc = [30.38, 50.87, 61.68, 70.74, 77.51, 84.84, 89.95, 93.74, 95.74, 97.02,
                 97.68, 98.35, 97.90, 98.56, 98.32, 98.53, 98.43, 98.05, 98.80, 98.51,
                 98.77, 98.83, 98.80, 98.93, 99.17, 98.99, 99.20, 99.09, 99.36, 99.49,
                 99.17, 99.04, 98.88, 98.88, 98.99, 99.07, 99.23, 99.47, 99.68, 99.60]
    val_acc = [49.40, 47.96, 63.79, 72.90, 79.86, 87.77, 88.25, 92.57, 94.00, 95.68,
               95.20, 94.48, 97.36, 96.40, 95.44, 97.36, 97.60, 95.20, 97.60, 97.36,
               97.60, 94.24, 97.36, 97.84, 98.80, 97.84, 96.64, 98.80, 97.60, 98.56,
               97.36, 98.32, 96.88, 98.32, 97.36, 98.56, 98.32, 98.08, 98.80, 97.60]


    epochs = range(1, 41)

    # === 绘制 Loss 曲线 ===
    plt.figure(figsize=(8,6))
    plt.plot(range(1,len(train_losses)+1), train_losses,
             marker='o', markersize=6, linewidth=2, color='#1f77b4',
             linestyle='--', label=r'Train Loss ($\mathcal{L}_{CE}$)')
    plt.plot(range(1,len(val_losses)+1), val_losses,
             marker='s', markersize=6, linewidth=2, color='#ff7f0e',
             linestyle='--', label=r'Validation Loss ($\mathcal{L}_{CE}$)')
    plt.plot(range(1,len(train_loss)+1), train_loss,
             marker='o', markersize=6, linewidth=2, color='#c085ff',
             label=r'Train Loss ($\mathcal{L}_{TRADES-JR}$)')
    plt.plot(range(1,len(val_loss)+1), val_loss,
             marker='s', markersize=6, linewidth=2, color='#7fd1b9',
             label=r'Validation Loss ($\mathcal{L}_{TRADES-JR}$)')

    plt.xlabel('Epoch', fontsize=16)
    plt.ylabel('Loss', fontsize=16)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.title('Training and Validation Loss', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("results_pic/mobilenet_loss_tsrd.png", dpi=300)
    plt.show()


    # === 绘制 Accuracy 曲线 ===
    plt.figure(figsize=(8,6))
    plt.plot(range(1,len(train_accs)+1), train_accs,
             marker='o', markersize=6, linewidth=2, color='#1f77b4',
             linestyle='--', label=r'Train Accuracy ($\mathcal{L}_{CE}$)')
    plt.plot(range(1,len(val_accs)+1), val_accs,
             marker='s', markersize=6, linewidth=2, color='#ff7f0e',
             linestyle='--', label=r'Validation Accuracy ($\mathcal{L}_{CE}$)')
    plt.plot(range(1,len(train_acc)+1), train_acc,
             marker='o', markersize=6, linewidth=2, color='#c085ff',
             label=r'Train Accuracy ($\mathcal{L}_{TRADES-JR}$)')
    plt.plot(range(1,len(val_acc)+1), val_acc,
             marker='s', markersize=6, linewidth=2, color='#7fd1b9',
             label=r'Validation Accuracy ($\mathcal{L}_{TRADES-JR}$)')

    plt.xlabel('Epoch', fontsize=16)
    plt.ylabel('Accuracy (%)', fontsize=16)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.title('Training and Validation Accuracy', fontsize=16, fontweight='bold')

    max_acc = max(max(train_accs), max(val_accs),
                  max(train_acc), max(val_acc))
    plt.ylim(85, min(max_acc + 1, 101))

    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("results_pic/mobilenet_accuracy_tsrd.png", dpi=300)
    plt.show()

