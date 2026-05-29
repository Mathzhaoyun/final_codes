import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.datasets import ImageFolder
from torchvision import transforms, models
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image
import pandas as pd
from tqdm import tqdm
import numpy as np
from torchvision.models import MobileNet_V2_Weights

# GTSRB 测试集定义
class GTSRBDataset(Dataset):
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

# ======================= 优化版雅可比矩阵正则化 =======================
def jacobian_regularization_fast(model, x):
    # 只在需要时开启梯度
    x_detached = x.detach().clone().requires_grad_(True)
    logits = model(x_detached)
    v = torch.randn_like(logits)  # Hutchinson 向量
    dot = (logits * v).sum()
    grads = torch.autograd.grad(dot, x_detached, create_graph=False, retain_graph=False)[0]
    # 计算 Frobenius 范数近似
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

    # 更新为 GTSRB 数据集路径
    train_ds = ImageFolder("trainingset", train_tf)
    test_ds = GTSRBDataset("testset", "testset/Test.csv", transform=test_tf)

    val_size = int(0.1 * len(train_ds))
    train_size = len(train_ds) - val_size
    train_subset, val_subset = random_split(
        train_ds, [train_size, val_size],
        generator=torch.Generator().manual_seed(0)
    )

    train_loader = DataLoader(train_subset, batch_size=32, shuffle=True, num_workers=14, persistent_workers=True)
    val_loader   = DataLoader(val_subset,   batch_size=32, shuffle=False, num_workers=14, persistent_workers=True)
    test_loader  = DataLoader(test_ds,      batch_size=32, shuffle=False, num_workers=14, persistent_workers=True)

    model = models.mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
    num_classes = len(train_ds.classes)  # 修改为使用 classes
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-4)

    delta = 1.0
    beta  = 6.0
    gamma = 1.0
    lambda_j = 0.1  # 雅可比正则化权重

    print(f"Delta: {delta}, Beta: {beta}, Gamma: {gamma}, Lambda_j: {lambda_j}")

    early_stop_threshold = 100
    epochs = 20
    # ======================= 主训练循环（修改调用处） =======================
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()

            # TRADES + 对抗交叉熵
            loss_trades = trades_loss(
                model, x, y, delta, beta, gamma,
                step_size=0.003, epsilon=0.031, perturb_steps=10
            )

            # 优化版雅可比矩阵正则化
            loss_jac = lambda_j * jacobian_regularization_fast(model, x)

            loss = loss_trades + loss_jac
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * y.size(0)

        train_loss /= len(train_loader.dataset)
        val_acc = test_epoch(model, val_loader, device)
        print(f"Epoch {epoch+1}/{epochs}  Train Loss: {train_loss:.4f}, Val Accuracy: {val_acc:.2f}%")

        if val_acc >= early_stop_threshold:
            print(f"\n[Early Stop at Epoch {epoch+1}] Val Accuracy reached {val_acc:.2f}% >= {early_stop_threshold}%.")
            break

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
    save_path = "save_model/final_mobilenetv2_gtsrb.pth"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")
