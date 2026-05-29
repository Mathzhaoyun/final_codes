import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ShuffleNet_V2_X1_0_Weights, ResNet50_Weights
from torchvision import transforms, models
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import pandas as pd
import numpy as np
import random
from tqdm import tqdm

# 固定随机种子以确保可重现性
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# TSRD 测试集定义
class TSRDDataset(Dataset):
    def __init__(self, root_dir, annotation_file, transform=None):
        if not os.path.exists(annotation_file):
            raise FileNotFoundError(f"Annotation file {annotation_file} not found")

        df = pd.read_csv(annotation_file, sep=';', header=None)
        if df.shape[1] < 2:
            raise ValueError(f"Expected at least 2 columns (filename, label) in {annotation_file}, got {df.shape[1]}")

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

# MI-FGSM 攻击
def mi_fgsm_attack(model, x, y, eps=0.3, alpha=0.01, steps=10, mu=1.0):
    x_adv = x.clone().detach().requires_grad_(True)
    g = torch.zeros_like(x).to(x.device)
    for _ in range(steps):
        if x_adv.grad is not None:
            x_adv.grad.zero_()
        logits = model(x_adv)
        loss = nn.CrossEntropyLoss()(logits, y)
        model.zero_grad()
        loss.backward()
        grad = x_adv.grad / torch.mean(torch.abs(x_adv.grad), dim=(1,2,3), keepdim=True)
        g = mu * g + grad
        x_adv = x_adv + alpha * g.sign()
        x_adv = torch.clamp(x_adv, x - eps, x + eps)
        x_adv = torch.clamp(x_adv, -1, 1).detach().requires_grad_(True)
    return x_adv.detach()

# DI-FGSM 攻击
def di_fgsm_attack(model, x, y, eps=0.3, alpha=0.01, steps=10, p=0.7):
    _, _, H, W = x.shape
    x_adv = x.clone().detach().requires_grad_(True)
    for _ in range(steps):
        if x_adv.grad is not None:
            x_adv.grad.zero_()
        if random.random() < p:
            scale = random.uniform(0.8, 1.0)
            new_h = max(1, int(H * scale))
            new_w = max(1, int(W * scale))
            x_scaled = F.interpolate(x_adv, size=(new_h,new_w), mode='bilinear', align_corners=False)
            pad_h = H - new_h
            pad_w = W - new_w
            pad_top = random.randint(0, pad_h)
            pad_left = random.randint(0, pad_w)
            pad_bottom = pad_h - pad_top
            pad_right = pad_w - pad_left
            x_adv_transformed = F.pad(x_scaled, (pad_left,pad_right,pad_top,pad_bottom), value=0.0)
        else:
            x_adv_transformed = x_adv
        logits = model(x_adv_transformed)
        loss = nn.CrossEntropyLoss()(logits, y)
        model.zero_grad()
        loss.backward()
        grad = x_adv.grad
        if grad is None:
            raise RuntimeError("Gradient is None in DI-FGSM. Ensure transforms are differentiable.")
        x_adv = x_adv + alpha * grad.sign()
        x_adv = torch.clamp(x_adv, x - eps, x + eps)
        x_adv = torch.clamp(x_adv, -1, 1).detach().requires_grad_(True)
    return x_adv.detach()

# 黑盒迁移攻击测试
def test_blackbox_attack(target_model, surrogate_model, loader, device, attack_fn, num, den, **kwargs):
    surrogate_model.eval()
    target_model.eval()
    correct = total = 0
    torch.cuda.empty_cache()
    for x, y in tqdm(loader, desc=f"{attack_fn.__name__} eps={num}/{den}", leave=False):
        x, y = x.to(device), y.to(device)
        x_adv = attack_fn(surrogate_model, x, y, **kwargs)
        with torch.no_grad():
            preds = target_model(x_adv).argmax(1)
            correct += (preds == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total

if __name__ == "__main__":
    set_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 数据预处理
    test_tf = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,)*3, (0.5,)*3),
    ])

    # 加载测试集
    test_ds = TSRDDataset("TSRD_test", "TSRD_test/annotation.txt", transform=test_tf)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    num_classes = 58

    # 加载本地完整 ShuffleNetV2 模型
    model = models.shufflenet_v2_x1_0(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(torch.load("save_model/original_shufflenet_tsrd.pth", map_location=device))
    model = model.to(device)
    model.eval()
    print("Loaded ShuffleNetV2 model from 'original_shufflenet_tsrd.pth'")


    # ResNet50 作为代理模型
    surrogate_model = models.resnet50(weights=None)
    surrogate_model.fc = nn.Linear(surrogate_model.fc.in_features, num_classes)
    surrogate_model = surrogate_model.to(device)
    surrogate_model.eval()

    eps_list = [(16,255),(32,255),(64,255)]

    print("\n=== DI-FGSM Blackbox Attack (Surrogate: ResNet50) ===")
    for num, den in eps_list:
        eps = num/den
        acc = test_blackbox_attack(
            model, surrogate_model, test_loader, device,
            di_fgsm_attack, num=num, den=den, eps=eps, alpha=eps/10, steps=10
        )
        print(f"DI-FGSM eps={num}/{den}: acc={acc:.2f}%")

    print("\n=== MI-FGSM Blackbox Attack (Surrogate: ResNet50) ===")
    for num, den in eps_list:
        eps = num/den
        acc = test_blackbox_attack(
            model, surrogate_model, test_loader, device,
            mi_fgsm_attack, num=num, den=den, eps=eps, alpha=eps/10, steps=10, mu=1.0
        )
        print(f"MI-FGSM eps={num}/{den}: acc={acc:.2f}%")
