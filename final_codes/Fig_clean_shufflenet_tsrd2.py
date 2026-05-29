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

# ======================= 自定义数据集类 =======================
class TSRDDataset(Dataset):
    def __init__(self, root_dir, annotation_file, transform=None):
        if not os.path.exists(annotation_file):
            raise FileNotFoundError(f"Annotation file {annotation_file} not found")
        df = pd.read_csv(annotation_file, sep=';', header=None)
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
    logits = model(x)
    v = torch.randn_like(logits)
    dot = (logits * v).sum()
    grads = torch.autograd.grad(dot, x, create_graph=True)[0]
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
        train_ds, [train_size, val_size], generator=torch.Generator().manual_seed(0)
    )

    train_loader = DataLoader(train_subset, batch_size=64, shuffle=True, num_workers=4)
    val_loader   = DataLoader(val_subset, batch_size=64, shuffle=False, num_workers=4)
    test_loader  = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=4)

    model = models.shufflenet_v2_x1_0(weights=ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1)
    num_classes = len(set(train_ds.labels))
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-4)

    delta = 1.0
    beta  = 6.0
    gamma = 1.0
    lambda_j = 0.05

    epochs = 40
    train_losses_list, val_losses_list = [], []
    train_acc_list, val_acc_list = [], []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            x, y = x.to(device), y.to(device)
            x.requires_grad_(True)
            optimizer.zero_grad()
            loss_trades = trades_loss(model, x, y, delta, beta, gamma)
            loss_jac = lambda_j * jacobian_regularization(model, x)
            loss = loss_trades + loss_jac
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * y.size(0)

        train_loss_epoch = running_loss / len(train_loader.dataset)
        val_acc_epoch = test_epoch(model, val_loader, device)

        # 计算验证集 loss
        model.eval()
        val_loss_epoch = 0.0
        with torch.no_grad():
            for x_val, y_val in val_loader:
                x_val, y_val = x_val.to(device), y_val.to(device)
                loss_val = nn.CrossEntropyLoss()(model(x_val), y_val)
                val_loss_epoch += loss_val.item() * y_val.size(0)
        val_loss_epoch /= len(val_loader.dataset)

        # 计算训练集 acc
        train_acc_epoch = test_epoch(model, train_loader, device)

        train_losses_list.append(train_loss_epoch)
        val_losses_list.append(val_loss_epoch)
        train_acc_list.append(train_acc_epoch)
        val_acc_list.append(val_acc_epoch)

        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss_epoch:.4f}, Val Loss: {val_loss_epoch:.4f}, Train Acc: {train_acc_epoch:.2f}%, Val Acc: {val_acc_epoch:.2f}%")

    # 最终输出所有训练信息
    print("\n=== Final Training History ===")
    for e in range(len(train_losses_list)):
        print(f"Epoch {e+1}: Train Loss={train_losses_list[e]:.4f}, Val Loss={val_losses_list[e]:.4f}, Train Acc={train_acc_list[e]:.2f}%, Val Acc={val_acc_list[e]:.2f}%")
