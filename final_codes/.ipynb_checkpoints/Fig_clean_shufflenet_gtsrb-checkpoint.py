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
from torchvision.models import ShuffleNet_V2_X1_0_Weights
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
            raise ValueValueError(f"Error loading image {self.image_paths[idx]}: {str(e)}")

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

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=4)
    val_loader   = DataLoader(val_ds,   batch_size=64, shuffle=False, num_workers=4)
    test_loader  = DataLoader(test_ds,  batch_size=64, shuffle=False, num_workers=4)

    # 改为 ShuffleNetV2，并替换分类层
    model = models.shufflenet_v2_x1_0(weights=ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, len(train_full.classes))
    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    # === 存储 Loss 和 Accuracy ===
    train_losses, val_losses, train_accuracies, val_accuracies = [], [], [], []

    epochs = 20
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
        5.1905, 1.8224, 1.3437, 1.1783, 1.1030,
        1.0377, 0.9807, 0.9489, 0.9054, 0.8847,
        0.8587, 0.8426, 0.8303, 0.8036, 0.7897,
        0.7676, 0.7547, 0.7358, 0.7329, 0.7202
    ]
    tracer_val_losses = [
        0.9795, 0.4028, 0.2781, 0.2986, 0.2196,
        0.1952, 0.2032, 0.1857, 0.2313, 0.2313,
        0.2193, 0.1701, 0.1557, 0.1656, 0.1306,
        0.1745, 0.1621, 0.1375, 0.1294, 0.1019
    ]
    tracer_train_acc = [
        40.98, 88.20, 93.84, 95.06, 95.55,
        96.10, 96.47, 96.76, 96.90, 97.19,
        97.30, 97.35, 97.49, 97.70, 97.66,
        97.57, 97.58, 97.94, 97.83, 97.95
    ]
    tracer_val_acc = [
        74.08, 92.58, 94.92, 93.78, 96.43,
        96.48, 96.76, 96.73, 94.74, 96.30,
        96.61, 97.27, 97.86, 97.30, 97.98,
        96.86, 97.58, 97.50, 97.09, 98.52
    ]
    epochs = range(1, 21)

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
    plt.savefig("results_pic/shufflenet_loss_gtsrb.png", dpi=300)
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
    plt.ylim(85, min(max_acc + 1, 101))

    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("results_pic/shufflenet_accuracy_gtsrb.png", dpi=300)
    plt.show()


