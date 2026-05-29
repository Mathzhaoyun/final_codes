import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Dataset, random_split
from PIL import Image
import pandas as pd
from tqdm import tqdm
import foolbox as fb
import numpy as np
from torchvision.models import MobileNet_V2_Weights
import matplotlib.pyplot as plt

# GTSRB 测试集定义
class GTSRBTestDataset(Dataset):
    def __init__(self, root_dir, csv_file, transform=None):
        try:
            df = pd.read_csv(csv_file, sep=';')
            fn = df.columns[df.columns.str.contains('file|image|path', case=False)][0]
            lb = df.columns[df.columns.str.contains('class|label', case=False)][0]
            self.image_paths = [os.path.join(root_dir, f) for f in df[fn]]
            self.labels = df[lb].tolist()
        except Exception as e:
            raise ValueError(f"Error loading CSV file {csv_file}: {str(e)}")
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.image_paths[idx]).convert('RGB')
            if self.transform:
                img = self.transform(img)
            return img, self.labels[idx]
        except Exception as e:
            raise ValueError(f"Error loading image {self.image_paths[idx]}: {str(e)}")

# 基本攻击函数
def fgsm_attack(model, x, y, eps):
    x_adv = x.clone().detach().requires_grad_(True)
    logits = model(x_adv)
    loss = nn.CrossEntropyLoss()(logits, y)
    model.zero_grad(); loss.backward()
    x_adv = x_adv + eps * x_adv.grad.sign()
    return torch.clamp(x_adv, -1, 1).detach()

def pgd_attack(model, x, y, eps=0.003, alpha=0.0005, steps=10):
    x_adv = x.clone().detach().requires_grad_(True)
    for _ in range(steps):
        logits = model(x_adv)
        loss = nn.CrossEntropyLoss()(logits, y)
        model.zero_grad(); loss.backward()
        x_adv = x_adv + alpha * x_adv.grad.sign()
        x_adv = torch.clamp(x_adv, x - eps, x + eps)
        x_adv = torch.clamp(x_adv, -1, 1).detach().requires_grad_(True)
    return x_adv.detach()

def bim_attack(model, x, y, eps=0.003, alpha=0.0005, steps=5):
    x_adv = x.clone().detach().requires_grad_(True)
    for _ in range(steps):
        logits = model(x_adv)
        loss = nn.CrossEntropyLoss()(logits, y)
        model.zero_grad(); loss.backward()
        x_adv = x_adv + alpha * x_adv.grad.sign()
        x_adv = torch.clamp(x_adv, x, x + eps)
        x_adv = torch.clamp(x_adv, -1, 1).detach().requires_grad_(True)
    return x_adv.detach()

def rfgsm_attack(model, x, y, eps=0.003, alpha=0.0005):
    x_adv = x + torch.empty_like(x).uniform_(-eps, eps)
    x_adv = torch.clamp(x_adv, -1, 1).detach().requires_grad_(True)
    logits = model(x_adv)
    loss = nn.CrossEntropyLoss()(logits, y)
    model.zero_grad(); loss.backward()
    x_adv = x_adv + alpha * x_adv.grad.sign()
    return torch.clamp(x_adv, -1, 1).detach()

# 评估函数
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

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    # 数据预处理
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5,)*3, (0.5,)*3),
    ])
    test_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,)*3, (0.5,)*3),
    ])

    # 加载完整训练集和测试集
    train_full = ImageFolder("trainingset", train_tf)
    test_ds = GTSRBTestDataset("testset", "testset/Test.csv", transform=test_tf)

    # 从训练集中抽取 10% 作为验证集
    val_size = int(0.1 * len(train_full))
    train_size = len(train_full) - val_size
    train_ds, val_ds = random_split(train_full, [train_size, val_size], generator=torch.Generator().manual_seed(0))

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=14)
    val_loader   = DataLoader(val_ds,   batch_size=64, shuffle=False, num_workers=14)
    test_loader  = DataLoader(test_ds,  batch_size=64, shuffle=False, num_workers=14)

    # 改为 MobileNetV2，并替换分类层
    model = models.mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(train_full.classes))
    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    early_stop_threshold = 100.0
    epochs = 20
    # 在训练循环前，定义列表保存每个 epoch 的 loss 和 accuracy
    train_losses, val_losses, train_accuracies, val_accuracies = [], [], [], []

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        correct_train = total_train = 0  # 用于计算训练集准确率
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * y.size(0)

            # 计算训练集准确率
            preds = outputs.argmax(1)
            correct_train += (preds == y).sum().item()
            total_train += y.size(0)

        train_loss /= len(train_loader.dataset)
        train_acc = 100. * correct_train / total_train
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)

        # 验证集评估
        val_loss = 0.0
        correct_val = total_val = 0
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

    # ==== TRACER 的实验结果 ====
    tracer_train_losses = [0.2779,0.1920,0.1452,0.1559,0.1320,0.1392,0.1095,0.1105,0.1537,0.0927,
                           0.0896,0.1066,0.1025,0.0932,0.0825,0.0840,0.0767,0.0809,0.0882,0.0890]
    tracer_val_losses   = [0.2734,0.1924,0.1451,0.1530,0.1309,0.1424,0.1143,0.1087,0.1545,0.0896,
                           0.0886,0.1091,0.1012,0.0965,0.0822,0.0867,0.0756,0.0824,0.0916,0.0956]
    tracer_train_acc    = [94.83,95.51,97.80,96.74,97.84,97.03,97.68,98.08,96.98,98.37,
                           98.17,97.93,98.15,98.17,98.72,98.70,98.58,98.52,98.14,98.24]
    tracer_val_acc      = [94.95,95.71,97.93,96.81,98.11,96.40,97.42,98.47,96.94,98.47,
                           98.29,98.06,98.01,98.04,98.88,98.70,98.85,98.49,97.73,97.98]

    epochs = range(1, len(train_losses) + 1)

    # ==== 绘制 Loss 曲线 ====
    plt.figure(figsize=(8,6))
    plt.plot(epochs, train_losses, marker='o', linewidth=2, color='#1f77b4',
             linestyle='--', label='Train Loss ($\mathcal{L}_{CE}$)')
    plt.plot(epochs, val_losses, marker='s', linewidth=2, color='#ff7f0e',
             linestyle='--', label='Validation Loss ($\mathcal{L}_{CE}$)')

    plt.plot(epochs, tracer_train_losses, marker='o', linewidth=2, color='#c085ff',
             label='Train Loss ($\mathcal{L}_{TRADES-JR}$)')
    plt.plot(epochs, tracer_val_losses, marker='s', linewidth=2, color='#7fd1b9',
             label='Validation Loss ($\mathcal{L}_{TRADES-JR}$)')

    plt.xlabel('Epoch', fontsize=16)
    plt.ylabel('Loss', fontsize=16)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.title('Training and Validation Loss', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("results_pic/mobilenet_loss_gtsrb.png", dpi=300)
    plt.show()

    # ==== 绘制 Accuracy 曲线 ====
    plt.figure(figsize=(8,6))
    plt.plot(epochs, train_accuracies, marker='o', linewidth=2, color='#1f77b4',
             linestyle='--', label='Train Acc ($\mathcal{L}_{CE}$)')
    plt.plot(epochs, val_accuracies, marker='s', linewidth=2, color='#ff7f0e',
             linestyle='--', label='Validation Acc ($\mathcal{L}_{CE}$)')

    plt.plot(epochs, tracer_train_acc, marker='o', linewidth=2, color='#c085ff',
             label='Train Acc ($\mathcal{L}_{TRADES-JR}$)')
    plt.plot(epochs, tracer_val_acc, marker='s', linewidth=2, color='#7fd1b9',
             label='Validation Acc ($\mathcal{L}_{TRADES-JR}$)')

    plt.xlabel('Epoch', fontsize=16)
    plt.ylabel('Accuracy (%)', fontsize=16)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.title('Training and Validation Accuracy', fontsize=16, fontweight='bold')

    max_acc = max(max(train_accuracies), max(val_accuracies), max(tracer_train_acc), max(tracer_val_acc))
    plt.ylim(85, min(max_acc + 1, 101))

    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("results_pic/mobilenet_accuracy_gtsrb.png", dpi=300)
    plt.show()





