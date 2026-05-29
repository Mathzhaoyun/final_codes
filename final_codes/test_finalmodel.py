import os
import random
import torch
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.markers import MarkerStyle
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = 58  # TSRD 类别数

# =============================
# 模型路径
# =============================
model1_path = "save_model/original_mobilenetv2_tsrd.pth"
model2_path = "save_model/final_mobilenetv2_tsrd.pth"

# =============================
# TSRD训练集文件夹路径
# =============================
train_data_dir = "TSRD_train"  # 替换成你自己的路径

# =============================
# 数据预处理
# =============================
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# =============================
# 随机抽取100张图片
# =============================
def load_random_images_and_labels(folder, num_samples=100):
    all_files = [f for f in os.listdir(folder) if f.endswith((".png", ".jpg", ".jpeg"))]
    selected_files = random.sample(all_files, min(num_samples, len(all_files)))

    images = []
    labels = []
    image_paths = []

    for filename in selected_files:
        path = os.path.join(folder, filename)
        img = Image.open(path).convert("RGB")
        images.append(transform(img))
        label = int(filename.split("_")[0])
        labels.append(label)
        image_paths.append(path)

    images = torch.stack(images).to(device)
    labels = torch.tensor(labels).to(device)
    return images, labels, image_paths

# =============================
# 攻击函数
# =============================
def pgd_attack(model, images, labels, eps=4/255, alpha=1/255, iters=10):
    ori_images = images.clone().detach()
    perturbed = ori_images.clone().detach()
    for _ in range(iters):
        perturbed.requires_grad = True
        outputs = model(perturbed)
        loss = F.cross_entropy(outputs, labels)
        model.zero_grad()
        loss.backward()
        perturbed = perturbed + alpha * perturbed.grad.sign()
        eta = torch.clamp(perturbed - ori_images, min=-eps, max=eps)
        perturbed = torch.clamp(ori_images + eta, -1,1).detach()
    return perturbed

def r_fgsm_attack(model, images, labels, eps=8/255):
    noise = torch.randn_like(images) * eps
    images_pert = images + noise
    images_pert.requires_grad = True
    outputs = model(images_pert)
    loss = F.cross_entropy(outputs, labels)
    model.zero_grad()
    loss.backward()
    adv = images_pert + eps * images_pert.grad.sign()
    return torch.clamp(adv, -1,1)

def mi_fgsm_attack(surrogate_model, target_model, images, labels, eps=64/255, alpha=1/255, iters=10, decay=1.0):
    ori_images = images.clone().detach()
    perturbed = ori_images.clone().detach()
    momentum = torch.zeros_like(images).to(device)

    for _ in range(iters):
        perturbed.requires_grad = True
        outputs = surrogate_model(perturbed)
        loss = F.cross_entropy(outputs, labels)
        surrogate_model.zero_grad()
        loss.backward()
        grad = perturbed.grad.data
        momentum = decay * momentum + grad / torch.mean(torch.abs(grad), dim=(1,2,3), keepdim=True)
        perturbed = perturbed + alpha * momentum.sign()
        eta = torch.clamp(perturbed - ori_images, min=-eps, max=eps)
        perturbed = torch.clamp(ori_images + eta, -1,1).detach()
    return perturbed

# =============================
# 评估函数
# =============================
def evaluate(model, images, labels):
    model.eval()
    with torch.no_grad():
        outputs = model(images)
        preds = outputs.argmax(1)
        correct = (preds == labels).cpu().numpy()
        acc = correct.mean()
    return correct, preds.cpu().numpy(), acc

# =============================
# 绘制散点对比图
# =============================
def plot_scatter_comparison(true_labels, preds1, preds2, correct1, correct2, title=None, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)

    # 定义朝向右上的三角形 marker
    right_up_triangle = MarkerStyle("^")
    right_up_triangle._transform.rotate_deg(45)  # 旋转 45 度

    # 坐标轴字体设置
    label_fontsize = 14
    tick_fontsize = 12
    fontweight = 'bold'

    # Model1 散点图
    for tl, p, c in zip(true_labels, preds1, correct1):
        axes[0].scatter(
            tl, p, 
            c="lime" if c else "red", 
            s=50, 
            alpha=0.7, 
            marker=right_up_triangle if c else "o"
        )
    axes[0].plot([0, num_classes], [0, num_classes], 'k--', linewidth=1)  # 对角线
    axes[0].set_title("MobilenetV2(CE) Predictions", fontsize=label_fontsize, fontweight=fontweight)
    axes[0].set_xlabel("True Labels", fontsize=label_fontsize, fontweight=fontweight)
    axes[0].set_ylabel("Predicted Labels", fontsize=label_fontsize, fontweight=fontweight)
    axes[0].tick_params(axis='both', labelsize=tick_fontsize)

    # Model2 散点图
    for tl, p, c in zip(true_labels, preds2, correct2):
        axes[1].scatter(
            tl, p, 
            c="lime" if c else "red", 
            s=50, 
            alpha=0.7, 
            marker=right_up_triangle if c else "o"
        )
    axes[1].plot([0, num_classes], [0, num_classes], 'k--', linewidth=1)  # 对角线
    axes[1].set_title("MobilenetV2(TRADES-JR) Predictions", fontsize=label_fontsize, fontweight=fontweight)
    axes[1].set_xlabel("True Labels", fontsize=label_fontsize, fontweight=fontweight)
    axes[1].tick_params(axis='both', labelsize=tick_fontsize)

    for ax in axes:
        ax.set_xlim(0, num_classes)
        ax.set_ylim(0, num_classes)
        ax.grid(True, linestyle="--", alpha=0.5)

    if title:
        plt.suptitle(title, fontsize=label_fontsize, fontweight=fontweight)

    plt.tight_layout()
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved scatter plot to {save_path}")
    plt.show()

# =============================
# 主程序
# =============================
def main():
    # 随机抽取100张训练集图片
    images, labels, image_paths = load_random_images_and_labels(train_data_dir, num_samples=100)

    # 加载目标模型
    model1 = models.mobilenet_v2(num_classes=num_classes)
    model1.load_state_dict(torch.load(model1_path, map_location=device))
    model1 = model1.to(device).eval()

    model2 = models.mobilenet_v2(num_classes=num_classes)
    model2.load_state_dict(torch.load(model2_path, map_location=device))
    model2 = model2.to(device).eval()

    # 使用 TSRD 上训练好的 MobilenetV2-CE 作为 surrogate model
    surrogate_model = models.mobilenet_v2(num_classes=num_classes)
    surrogate_model.load_state_dict(torch.load(model1_path, map_location=device))
    surrogate_model = surrogate_model.to(device).eval()

    # ---------------- 白盒 PGD ----------------
    adv_pgd1 = pgd_attack(model1, images.clone(), labels)
    adv_pgd2 = pgd_attack(model2, images.clone(), labels)
    correct_pgd1, preds_pgd1, acc_pgd1 = evaluate(model1, adv_pgd1, labels)
    correct_pgd2, preds_pgd2, acc_pgd2 = evaluate(model2, adv_pgd2, labels)
    print("PGD Attack Results:")
    print("Model1 Accuracy:", acc_pgd1)
    print("Model2 Accuracy:", acc_pgd2)
    plot_scatter_comparison(labels.cpu().numpy(), preds_pgd1, preds_pgd2, correct_pgd1, correct_pgd2, save_path="results_pic/pgd_scatter.png")

    # ---------------- 白盒 R-FGSM ----------------
    adv_rfgsm1 = r_fgsm_attack(model1, images.clone(), labels)
    adv_rfgsm2 = r_fgsm_attack(model2, images.clone(), labels)
    correct_rfgsm1, preds_rfgsm1, acc_rfgsm1 = evaluate(model1, adv_rfgsm1, labels)
    correct_rfgsm2, preds_rfgsm2, acc_rfgsm2 = evaluate(model2, adv_rfgsm2, labels)
    print("R-FGSM Attack Results:")
    print("Model1 Accuracy:", acc_rfgsm1)
    print("Model2 Accuracy:", acc_rfgsm2)
    plot_scatter_comparison(labels.cpu().numpy(), preds_rfgsm1, preds_rfgsm2, correct_rfgsm1, correct_rfgsm2, save_path="results_pic/rfgsm_scatter.png")

    # ---------------- 黑盒 MI-FGSM ----------------
    adv_mifgsm1 = mi_fgsm_attack(surrogate_model, model1, images.clone(), labels)
    adv_mifgsm2 = mi_fgsm_attack(surrogate_model, model2, images.clone(), labels)
    correct_mifgsm1, preds_mifgsm1, acc_mifgsm1 = evaluate(model1, adv_mifgsm1, labels)
    correct_mifgsm2, preds_mifgsm2, acc_mifgsm2 = evaluate(model2, adv_mifgsm2, labels)
    print("MI-FGSM Attack Results:")
    print("Model1 Accuracy:", acc_mifgsm1)
    print("Model2 Accuracy:", acc_mifgsm2)
    plot_scatter_comparison(labels.cpu().numpy(), preds_mifgsm1, preds_mifgsm2, correct_mifgsm1, correct_mifgsm2, save_path="results_pic/mifgsm_scatter.png")


if __name__ == "__main__":
    main()
