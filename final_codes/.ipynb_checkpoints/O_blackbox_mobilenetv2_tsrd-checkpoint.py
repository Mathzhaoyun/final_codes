import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import pandas as pd
import numpy as np
import random
from torchvision.models import MobileNet_V2_Weights, ResNet50_Weights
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
        grad = x_adv.grad / torch.mean(torch.abs(x_adv.grad), dim=(1, 2, 3), keepdim=True)
        g = mu * g + grad
        x_adv = x_adv + alpha * g.sign()
        x_adv = torch.clamp(x_adv, x - eps, x + eps)
        x_adv = torch.clamp(x_adv, -1, 1).detach().requires_grad_(True)
    return x_adv.detach()

# DI-FGSM 攻击（可微分版本）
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
            x_scaled = F.interpolate(x_adv, size=(new_h, new_w), mode='bilinear', align_corners=False)
            pad_h = H - new_h
            pad_w = W - new_w
            pad_top = random.randint(0, pad_h)
            pad_left = random.randint(0, pad_w)
            pad_bottom = pad_h - pad_top
            pad_right = pad_w - pad_left
            x_adv_transformed = F.pad(x_scaled, (pad_left, pad_right, pad_top, pad_bottom), value=0.0)
        else:
            x_adv_transformed = x_adv
        logits = model(x_adv_transformed)
        loss = nn.CrossEntropyLoss()(logits, y)
        model.zero_grad()
        loss.backward()
        grad = x_adv.grad
        if grad is None:
            raise RuntimeError("Gradient is None in DI-FGSM. Ensure all transforms are differentiable.")
        x_adv = x_adv + alpha * grad.sign()
        x_adv = torch.clamp(x_adv, x - eps, x + eps)
        x_adv = torch.clamp(x_adv, -1, 1).detach().requires_grad_(True)
    return x_adv.detach()

# 黑盒迁移攻击测试（tqdm 显示分数形式 eps）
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
    return 100. * correct / total

if __name__ == "__main__":
    set_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 数据预处理
    test_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])

    # 加载测试集
    test_ds = TSRDDataset("TSRD_test", "TSRD_test/annotation.txt", transform=test_tf)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    # 确定类别数
    num_classes = 58

    # 加载目标模型 (MobileNetV2)
    model = models.mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    # 安全加载本地权重，忽略最后分类层
    state_dict = torch.load(
        "save_model/original_mobilenetv2_tsrd.pth", 
        map_location=device  # 自动把权重加载到 GPU 或 CPU
    )
    state_dict.pop('classifier.1.weight', None)
    state_dict.pop('classifier.1.bias', None)
    model.load_state_dict(state_dict, strict=False)
    
    model = model.to(device)  # ✅ 加上这一行


    # 只使用 ResNet50 作为代理模型
    surrogate_model = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
    surrogate_model.fc = nn.Linear(surrogate_model.fc.in_features, num_classes)
    surrogate_model = surrogate_model.to(device)

    eps_list = [(16, 255), (32, 255), (64, 255)]

    print(f"\n=== DI-FGSM Blackbox Attack (Surrogate: ResNet50) ===")
    for num, den in eps_list:
        eps = num / den
        acc = test_blackbox_attack(
            model, surrogate_model, test_loader, device,
            di_fgsm_attack, num=num, den=den, eps=eps, alpha=eps/10, steps=10
        )
        print(f"DI-FGSM eps={num}/{den}: acc={acc:.2f}%")

    print(f"\n=== MI-FGSM Blackbox Attack (Surrogate: ResNet50) ===")
    for num, den in eps_list:
        eps = num / den
        acc = test_blackbox_attack(
            model, surrogate_model, test_loader, device,
            mi_fgsm_attack, num=num, den=den, eps=eps, alpha=eps/10, steps=10, mu=1.0
        )
        print(f"MI-FGSM eps={num}/{den}: acc={acc:.2f}%")