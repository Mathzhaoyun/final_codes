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
from torchvision.models import MobileNet_V2_Weights  # 改为mobilenetv2的权重

# ======================= 自定义数据集类 =======================
class TSRDDataset(Dataset):
    def __init__(self, root_dir, annotation_file, transform=None):
        if not os.path.exists(annotation_file):
            raise FileNotFoundError(f"Annotation file {annotation_file} not found")
        df = pd.read_csv(annotation_file, sep=';', header=None)
        if df.shape[1] < 2:
            raise ValueError(
                f"Expected at least 2 columns (filename, label) in {annotation_file}, "
                f"but got {df.shape[1]}. Check the file format and separator."
            )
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

# ======================= TRADES + 对抗交叉熵 =======================
def trades_loss(model, x_natural, y, delta, beta, gamma, step_size=0.003, epsilon=0.031, perturb_steps=10):
    criterion_kl = nn.KLDivLoss(reduction='batchmean')
    ce = nn.CrossEntropyLoss()
    model.eval()
    x_adv = x_natural.detach() + 0.001 * torch.randn_like(x_natural)
    for _ in range(perturb_steps):
        x_adv.requires_grad_()
        with torch.enable_grad():
            loss_kl = criterion_kl(
                nn.LogSoftmax(dim=1)(model(x_adv)),
                nn.Softmax(dim=1)(model(x_natural))
            )
        grad = torch.autograd.grad(loss_kl, [x_adv])[0]
        x_adv = x_adv.detach() + step_size * torch.sign(grad.detach())
        x_adv = torch.min(torch.max(x_adv, x_natural - epsilon), x_natural + epsilon)
        x_adv = torch.clamp(x_adv, -1, 1)
    model.train()
    loss_natural = ce(model(x_natural), y)
    loss_robust = criterion_kl(nn.LogSoftmax(dim=1)(model(x_adv)),
                               nn.Softmax(dim=1)(model(x_natural)))
    loss_adv_ce = ce(model(x_adv), y)
    return delta * loss_natural + beta * loss_robust + gamma * loss_adv_ce

# ======================= 雅可比矩阵正则化 =======================
def jacobian_regularization(model, x):
    # 使用 Hutchinson 估计：采样随机向量 v ~ N(0,1)
    logits = model(x)
    v = torch.randn_like(logits)
    # 计算 v^T J_f(x)  = ∇_x [ v^T f(x) ]
    dot = (logits * v).sum()
    grads = torch.autograd.grad(dot, x, create_graph=True)[0]
    # Frobenius 范数的无偏估计：E[||J||_F^2] ≈ E[||J^T v||^2]
    return (grads.view(grads.size(0), -1).pow(2).sum(dim=1)).mean()

# ======================= 主函数 =======================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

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

    val_size = int(0.1 * len(train_ds))
    train_size = len(train_ds) - val_size
    train_subset, val_subset = random_split(
        train_ds, [train_size, val_size],
        generator=torch.Generator().manual_seed(0)
    )

    train_loader = DataLoader(train_subset, batch_size=32, shuffle=True, num_workers=14)
    val_loader   = DataLoader(val_subset,   batch_size=32, shuffle=False, num_workers=14)
    test_loader  = DataLoader(test_ds,      batch_size=32, shuffle=False, num_workers=14)

    model = models.mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
    num_classes = len(set(train_ds.labels))
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-4)

    delta = 1.0
    beta  = 6.0
    gamma = 1.0
    lambda_j = 0.05  # 雅可比正则化权重

    print(f"Delta: {delta}, Beta: {beta}, Gamma: {gamma}, Lambda_j: {lambda_j}")

    epochs = 30
    # 用来记录每个epoch的指标
    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        correct, total = 0, 0

        for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            x, y = x.to(device), y.to(device)
            x.requires_grad_(True)
            optimizer.zero_grad()
            # TRADES + 对抗交叉熵
            loss_trades = trades_loss(
                model, x, y, delta, beta, gamma,
                step_size=0.003, epsilon=0.031, perturb_steps=10
            )
            # 雅可比矩阵正则化
            loss_jac = lambda_j * jacobian_regularization(model, x)
            loss = loss_trades + loss_jac
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * y.size(0)

            # 统计训练集准确率
            preds = model(x).argmax(1)
            correct += (preds == y).sum().item()
            total += y.size(0)

        train_loss /= len(train_loader.dataset)
        train_acc = 100. * correct / total

        # 计算验证集loss和acc
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                outputs = model(x)
                loss = nn.CrossEntropyLoss()(outputs, y)
                val_loss += loss.item() * y.size(0)
                preds = outputs.argmax(1)
                val_correct += (preds == y).sum().item()
                val_total += y.size(0)

        val_loss /= len(val_loader.dataset)
        val_acc = 100. * val_correct / val_total

        # 保存本epoch结果
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)

        # 打印本epoch结果
        print(f"Epoch {epoch+1}/{epochs}  "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%  "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

    # 训练完成后打印所有结果
    print("\n=== Training Summary ===")
    for epoch in range(epochs):
        print(f"Epoch {epoch+1}: "
              f"Train Loss={train_losses[epoch]:.4f}, "
              f"Train Acc={train_accuracies[epoch]:.2f}%, "
              f"Val Loss={val_losses[epoch]:.4f}, "
              f"Val Acc={val_accuracies[epoch]:.2f}%")

    clean_acc = test_epoch(model, test_loader, device)
    print(f"\nClean test accuracy: {clean_acc:.2f}%")

    eps_list = [(4, 255), (8, 255), (16, 255)]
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

    # 保存模型
    save_path = "save_model/final_mobilenetv2_tsrd.pth"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")
