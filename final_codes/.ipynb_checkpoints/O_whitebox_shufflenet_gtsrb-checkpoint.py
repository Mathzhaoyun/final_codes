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

    early_stop_threshold = 100.0
    epochs = 20
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * y.size(0)
        train_loss /= len(train_loader.dataset)

        # 验证集评估
        val_acc = test_epoch(model, val_loader, device)
        print(f"Epoch {epoch+1}/{epochs}  Train Loss: {train_loss:.4f}, Val Accuracy: {val_acc:.2f}%")

        if val_acc >= early_stop_threshold:
            print(f"\n[Early Stop at Epoch {epoch+1}] Val Accuracy reached {val_acc:.2f}% >= {early_stop_threshold}%.")
            break

    # 训练结束后测试集评估
    clean_acc = test_epoch(model, test_loader, device)
    print(f"\nClean test accuracy: {clean_acc:.2f}%")

    # 白盒攻击评估
    eps_list = [(4, 255), (8, 255), (16, 255)]  # 分子和分母

    print("\n=== FGSM adversarial evaluation ===")
    for num, den in eps_list:
        eps = num / den
        acc = test_attack(model, test_loader, device, fgsm_attack, eps=eps)
        print(f"FGSM eps={num}/{den}: acc={acc:.2f}%")

    print("\n=== PGD adversarial evaluation ===")
    for num, den in eps_list:
        eps = num / den
        acc = test_attack(model, test_loader, device, pgd_attack, eps=eps, alpha=eps/10, steps=10)
        print(f"PGD eps={num}/{den}: acc={acc:.2f}%")

    print("\n=== BIM adversarial evaluation ===")
    for num, den in eps_list:
        eps = num / den
        acc = test_attack(model, test_loader, device, bim_attack, eps=eps, alpha=eps/5, steps=5)
        print(f"BIM eps={num}/{den}: acc={acc:.2f}%")

    print("\n=== R-FGSM adversarial evaluation ===")
    for num, den in eps_list:
        eps = num / den
        acc = test_attack(model, test_loader, device, rfgsm_attack, eps=eps, alpha=eps)
        print(f"R-FGSM eps={num}/{den}: acc={acc:.2f}%")

    # 保存训练好的模型
    save_path = "save_model/original_shufflenet_gtsrb.pth"
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")