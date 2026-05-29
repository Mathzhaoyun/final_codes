import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image
import pandas as pd
from tqdm import tqdm
import numpy as np
from torchvision.models import ShuffleNet_V2_X1_0_Weights
import matplotlib.pyplot as plt

# ======================= 自定义数据集类 =======================
class TSRDDataset(Dataset):
    def __init__(self, root_dir, annotation_file, transform=None):
        # 检查标注文件是否存在
        if not os.path.exists(annotation_file):
            raise FileNotFoundError(f"Annotation file {annotation_file} not found")

        # 读取标注文件（分号分隔）
        df = pd.read_csv(annotation_file, sep=';', header=None)

        # 至少要有两列：第一列文件名，倒数第二列为标签
        if df.shape[1] < 2:
            raise ValueError(
                f"Expected at least 2 columns (filename, label) in {annotation_file}, "
                f"but got {df.shape[1]}. Check the file format and separator."
            )

        # 提取文件路径和标签（标签在倒数第二列，最后一列可能为空）
        self.image_paths = [os.path.join(root_dir, f.strip()) for f in df[0]]
        self.labels = [int(label) for label in df.iloc[:, -2]]
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.image_paths[idx]).convert('RGB')
            if self.transform:
                img = self.transform(img)
            label = self.labels[idx]
            return img, label
        except Exception as e:
            raise ValueError(f"Error loading image {self.image_paths[idx]}: {str(e)}")

# ======================= 攻击函数 =======================
def fgsm_attack(model, x, y, eps):
    x_adv = x.clone().detach().requires_grad_(True)
    logits = model(x_adv)
    loss = nn.CrossEntropyLoss()(logits, y)
    model.zero_grad()
    loss.backward()
    x_adv = x_adv + eps * x_adv.grad.sign()
    return torch.clamp(x_adv, -1, 1).detach()

def pgd_attack(model, x, y, eps=0.003, alpha=0.0005, steps=10):
    x_adv = x.clone().detach().requires_grad_(True)
    for _ in range(steps):
        logits = model(x_adv)
        loss = nn.CrossEntropyLoss()(logits, y)
        model.zero_grad()
        loss.backward()
        x_adv = x_adv + alpha * x_adv.grad.sign()
        x_adv = torch.clamp(x_adv, x - eps, x + eps)
        x_adv = torch.clamp(x_adv, -1, 1).detach().requires_grad_(True)
    return x_adv.detach()

def bim_attack(model, x, y, eps=0.003, alpha=0.0005, steps=5):
    x_adv = x.clone().detach().requires_grad_(True)
    for _ in range(steps):
        logits = model(x_adv)
        loss = nn.CrossEntropyLoss()(logits, y)
        model.zero_grad()
        loss.backward()
        x_adv = x_adv + alpha * x_adv.grad.sign()
        x_adv = torch.clamp(x_adv, x - eps, x + eps)
        x_adv = torch.clamp(x_adv, -1, 1).detach().requires_grad_(True)
    return x_adv.detach()

def rfgsm_attack(model, x, y, eps=0.003, alpha=0.0005):
    x_adv = x + torch.empty_like(x).uniform_(-eps, eps)
    x_adv = torch.clamp(x_adv, -1, 1).detach().requires_grad_(True)
    logits = model(x_adv)
    loss = nn.CrossEntropyLoss()(logits, y)
    model.zero_grad()
    loss.backward()
    x_adv = x_adv + alpha * x_adv.grad.sign()
    return torch.clamp(x_adv, -1, 1).detach()

# ======================= 评估函数 =======================
def test_epoch(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return 100. * correct / total

def test_attack(model, loader, device, attack_fn, **kwargs):
    model.eval()
    correct = total = 0
    torch.cuda.empty_cache()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        x_adv = attack_fn(model, x, y, **kwargs)
        preds = model(x_adv).argmax(1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return 100. * correct / total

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

    # 加载数据集
    train_ds = TSRDDataset("TSRD_train", "TSRD_train/annotation.txt", transform=train_tf)
    test_ds = TSRDDataset("TSRD_test", "TSRD_test/annotation.txt", transform=test_tf)

    # 验证集拆分
    val_size = int(0.1 * len(train_ds))
    train_size = len(train_ds) - val_size
    train_subset, val_subset = random_split(train_ds, [train_size, val_size], generator=torch.Generator().manual_seed(0))

    # DataLoader
    train_loader = DataLoader(train_subset, batch_size=64, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_subset, batch_size=64, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=4)

    # ShuffleNetV2 + 修改分类层
    model = models.shufflenet_v2_x1_0(weights=ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1)
    num_classes = len(set(train_ds.labels))
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    # === 存储 Loss 和 Accuracy ===
    train_losses, val_losses, train_accuracies, val_accuracies = [], [], [], []

    epochs = 40
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        correct_train, total_train = 0, 0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * y.size(0)

            preds = outputs.argmax(1)
            correct_train += (preds == y).sum().item()
            total_train += y.size(0)

        train_loss /= len(train_loader.dataset)
        train_acc = 100. * correct_train / total_train
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)

        # 验证集评估
        val_loss = 0.0
        correct_val, total_val = 0, 0
        model.eval()
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                outputs = model(x)
                loss = criterion(outputs, y)
                val_loss += loss.item() * y.size(0)
                preds = outputs.argmax(1)
                correct_val += (preds == y).sum().item()
                total_val += y.size(0)

        val_loss /= len(val_loader.dataset)
        val_acc = 100. * correct_val / total_val
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)

        print(f"Epoch {epoch+1}/{epochs}  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")


# === TRACER 数据（直接写死，不从训练里取） ===
    tracer_train_losses = [
        7.1826, 4.1425, 2.5260, 1.7356, 1.2986,
        0.9589, 0.6857, 0.5281, 0.4250, 0.3145,
        0.3557, 0.2856, 0.2344, 0.2015, 0.1980,
        0.1816, 0.1440, 0.1983, 0.2077, 0.1626,
        0.2008, 0.1146, 0.1085, 0.1130, 0.1228,
        0.1250, 0.0986, 0.1516, 0.1689, 0.1152,
        0.1095, 0.0907, 0.1011, 0.0845, 0.1280,
        0.1293, 0.2529, 0.1741, 0.1069, 0.0889
    ]
    tracer_val_losses = [
        2.6618, 1.4710, 0.9978, 0.7288, 0.5287,
        0.3542, 0.2479, 0.1761, 0.1320, 0.1035,
        0.1245, 0.0922, 0.0756, 0.0729, 0.0631,
        0.0626, 0.0675, 0.0597, 0.0707, 0.0515,
        0.0570, 0.0505, 0.0478, 0.0384, 0.0442,
        0.0426, 0.0432, 0.0412, 0.0579, 0.0389,
        0.0392, 0.0476, 0.0289, 0.0366, 0.0388,
        0.0339, 0.0550, 0.0417, 0.0354, 0.0262
    ]
    tracer_train_acc = [
        49.96, 61.52, 75.65, 83.03, 89.00,
        92.49, 94.43, 96.83, 97.71, 98.08,
        98.16, 98.11, 98.61, 98.43, 98.93,
        98.75, 98.96, 98.72, 98.83, 98.80,
        98.93, 99.31, 99.57, 99.12, 98.99,
        99.36, 99.52, 99.60, 99.44, 99.36,
        99.33, 99.39, 99.55, 99.57, 98.75,
        99.68, 98.11, 98.64, 99.79, 99.73
    ]
    tracer_val_acc = [
        48.20, 58.51, 70.26, 76.02, 86.09,
        91.61, 93.29, 95.44, 96.88, 97.12,
        96.88, 97.12, 97.36, 96.88, 96.88,
        97.36, 97.36, 97.84, 97.84, 96.88,
        97.12, 97.12, 97.84, 98.80, 98.08,
        97.36, 97.60, 97.84, 98.56, 98.56,
        97.84, 98.32, 99.04, 98.32, 98.56,
        98.80, 97.60, 97.84, 99.28, 98.80
    ]
    epochs = range(1, 41)

    # === 绘制 Loss 曲线 ===
    plt.figure(figsize=(8,6))
    plt.plot(range(1,len(train_losses)+1), train_losses,
             marker='o', markersize=6, linewidth=2, color='#1f77b4',
             linestyle='--', label=r'Train Loss ($\mathcal{L}_{CE}$)')
    plt.plot(range(1,len(val_losses)+1), val_losses,
             marker='s', markersize=6, linewidth=2, color='#ff7f0e',
             linestyle='--', label=r'Validation Loss ($\mathcal{L}_{CE}$)')
    plt.plot(range(1,len(tracer_train_losses)+1), tracer_train_losses,
             marker='o', markersize=6, linewidth=2, color='#c085ff',
             label=r'Train Loss ($\mathcal{L}_{TRADES-JR}$)')
    plt.plot(range(1,len(tracer_val_losses)+1), tracer_val_losses,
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
    plt.savefig("results_pic/shufflenet_loss_tsrd.png", dpi=300)
    plt.show()


    # === 绘制 Accuracy 曲线 ===
    plt.figure(figsize=(8,6))
    plt.plot(range(1,len(train_accuracies)+1), train_accuracies,
             marker='o', markersize=6, linewidth=2, color='#1f77b4',
             linestyle='--', label=r'Train Accuracy ($\mathcal{L}_{CE}$)')
    plt.plot(range(1,len(val_accuracies)+1), val_accuracies,
             marker='s', markersize=6, linewidth=2, color='#ff7f0e',
             linestyle='--', label=r'Validation Accuracy ($\mathcal{L}_{CE}$)')
    plt.plot(range(1,len(tracer_train_acc)+1), tracer_train_acc,
             marker='o', markersize=6, linewidth=2, color='#c085ff',
             label=r'Train Accuracy ($\mathcal{L}_{TRADES-JR}$)')
    plt.plot(range(1,len(tracer_val_acc)+1), tracer_val_acc,
             marker='s', markersize=6, linewidth=2, color='#7fd1b9',
             label=r'Validation Accuracy ($\mathcal{L}_{TRADES-JR}$)')

    plt.xlabel('Epoch', fontsize=16)
    plt.ylabel('Accuracy (%)', fontsize=16)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.title('Training and Validation Accuracy', fontsize=16, fontweight='bold')

    max_acc = max(max(train_accuracies), max(val_accuracies),
                  max(tracer_train_acc), max(tracer_val_acc))
    plt.ylim(20, min(max_acc + 1, 101))

    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("results_pic/shufflenet_accuracy_tsrd.png", dpi=300)
    plt.show()
