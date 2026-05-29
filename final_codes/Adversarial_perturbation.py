import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import os

# ==== 创建保存文件夹 ====
save_dir = "save_pic"
os.makedirs(save_dir, exist_ok=True)

# ==== 读取原始图片 ====
img_path = "traffic.png"  # 换成你的图片路径
orig_img = Image.open(img_path).convert("RGB")

# ==== 预处理 (ShuffleNetV2 在 ImageNet 上的预训练权重需要归一化到 mean/std) ====
transform = transforms.Compose([
    transforms.Resize((224, 224)),   # ShuffleNetV2 输入大小 224x224
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                         std=[0.229, 0.224, 0.225])
])
x = transform(orig_img).unsqueeze(0)  # shape: (1,3,224,224)

# ==== 加载预训练的 ShuffleNetV2 ====
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.shufflenet_v2_x1_0(weights=models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1)
model = model.to(device)
model.eval()

# ==== 假设真实标签 (例如 ImageNet 类别 ID 代表交通灯=920，用户可换成其他类别) ====
label = torch.tensor([920]).to(device)  # 修改成你图片的真实类别
criterion = nn.CrossEntropyLoss()

# ==== 放到 GPU 并设置可导 ====
x = x.to(device)
x.requires_grad = True

# ==== 你要测试的扰动强度 ====
epsilons = [0.01, 0.05, 0.2]

for eps in epsilons:
    # 前向传播
    outputs = model(x)
    loss = criterion(outputs, label)
    
    # 反向传播，计算输入梯度
    model.zero_grad()
    loss.backward()
    
    # FGSM 扰动: sign(grad)
    grad_sign = x.grad.data.sign()
    adv = x + eps * grad_sign
    adv = torch.clamp(adv, -2.1179, 2.6400)  # clamp 到标准化后的范围
    
    # 扰动图 (梯度方向 * eps)
    perturb = (eps * grad_sign).squeeze().detach().cpu().permute(1,2,0).numpy()
    perturb = (perturb - perturb.min()) / (perturb.max() - perturb.min())  # 归一化显示
    
    plt.imshow(perturb)
    plt.axis("off")
    plt.savefig(os.path.join(save_dir, f"perturbation_eps{eps}.png"),
                dpi=300, bbox_inches='tight')
    plt.close()
    
    # 对抗图 (反归一化再显示)
    inv_transform = transforms.Normalize(
        mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
        std=[1/0.229, 1/0.224, 1/0.225]
    )
    adv_img = inv_transform(adv.squeeze().cpu()).detach().numpy()
    adv_img = np.clip(adv_img.transpose(1,2,0), 0, 1)
    
    plt.imshow(adv_img)
    plt.axis("off")
    plt.savefig(os.path.join(save_dir, f"adversarial_image_eps{eps}.png"),
                dpi=300, bbox_inches='tight')
    plt.close()

print(f"所有 FGSM 对抗样本已保存到: {save_dir}/")
