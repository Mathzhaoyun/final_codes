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
from torchvision.models import MobileNet_V2_Weights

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

    # MobileNetV2 + 修改分类层
    model = models.mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
    num_classes = len(set(train_ds.labels))
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    # 训练
    early_stop_threshold = 100.0
    epochs = 40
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

        # 验证
        val_acc = test_epoch(model, val_loader, device)
        print(f"Epoch {epoch+1}/{epochs}  Train Loss: {train_loss:.4f}, Val Accuracy: {val_acc:.2f}%")

        if val_acc >= early_stop_threshold:
            print(f"\n[Early Stop at Epoch {epoch+1}] Val Accuracy reached {val_acc:.2f}% >= {early_stop_threshold}%.")
            break

    # 测试集评估
    clean_acc = test_epoch(model, test_loader, device)
    print(f"\nClean test accuracy: {clean_acc:.2f}%")

    # 对抗攻击测试
    eps_list = [(4, 255), (8, 255), (16, 255)]
    print("\n=== FGSM adversarial evaluation ===")
    for num, den in eps_list:
        eps = num / den
        acc = test_attack(model, test_loader, device, fgsm_attack, eps=eps)
        print(f"FGSM eps={num}/{den}: acc={acc:.2f}%")

    print("\n=== PGD adversarial evaluation ===")
    for num, den in eps_list:
        eps = num / den
        acc = test_attack(model, test_loader, device, pgd_attack, eps=eps, alpha=eps / 10, steps=10)
        print(f"PGD eps={num}/{den}: acc={acc:.2f}%")

    print("\n=== BIM adversarial evaluation ===")
    for num, den in eps_list:
        eps = num / den
        acc = test_attack(model, test_loader, device, bim_attack, eps=eps, alpha=eps / 5, steps=5)
        print(f"BIM eps={num}/{den}: acc={acc:.2f}%")

    print("\n=== R-FGSM adversarial evaluation ===")
    for num, den in eps_list:
        eps = num / den
        acc = test_attack(model, test_loader, device, rfgsm_attack, eps=eps, alpha=eps)
        print(f"R-FGSM eps={num}/{den}: acc={acc:.2f}%")

    # 保存模型
    save_path = "save_model/original_mobilenetv2_tsrd.pth"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")