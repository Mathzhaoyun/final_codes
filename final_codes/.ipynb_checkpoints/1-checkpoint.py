import matplotlib.pyplot as plt

# === TRACER 数据 ===
epochs = list(range(1, 21))
train_loss = [0.2779,0.1920,0.1452,0.1559,0.1320,0.1392,0.1095,0.1105,0.1537,0.0927,
              0.0896,0.1066,0.1025,0.0932,0.0825,0.0840,0.0767,0.0809,0.0882,0.0890]
val_loss   = [0.2734,0.1924,0.1451,0.1530,0.1309,0.1424,0.1143,0.1087,0.1545,0.0896,
              0.0886,0.1091,0.1012,0.0965,0.0822,0.0867,0.0756,0.0824,0.0916,0.0956]
train_acc  = [94.83,95.51,97.80,96.74,97.84,97.03,97.68,98.08,96.98,98.37,
              98.17,97.93,98.15,98.17,98.72,98.70,98.58,98.52,98.14,98.24]
val_acc    = [94.95,95.71,97.93,96.81,98.11,96.40,97.42,98.47,96.94,98.47,
              98.29,98.06,98.01,98.04,98.88,98.70,98.85,98.49,97.73,97.98]

# === 绘制 Loss 曲线 ===
plt.figure(figsize=(8,6))
plt.plot(epochs, train_loss, marker='o', color='#c085ff', linewidth=2, label="Train Loss (TRACER)")
plt.plot(epochs, val_loss, marker='s', color='#7fd1b9', linewidth=2, label="Val Loss (TRACER)")
plt.xlabel("Epoch", fontsize=13)
plt.ylabel("Loss", fontsize=13)
plt.title("TRACER Training & Validation Loss", fontsize=15, fontweight="bold")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.7)
plt.tight_layout()
plt.show()

# === 绘制 Accuracy 曲线 ===
plt.figure(figsize=(8,6))
plt.plot(epochs, train_acc, marker='o', color='#c085ff', linewidth=2, label="Train Acc (TRACER)")
plt.plot(epochs, val_acc, marker='s', color='#7fd1b9', linewidth=2, label="Val Acc (TRACER)")
plt.xlabel("Epoch", fontsize=13)
plt.ylabel("Accuracy (%)", fontsize=13)
plt.title("TRACER Training & Validation Accuracy", fontsize=15, fontweight="bold")
plt.ylim(90, 100)  # 聚焦在90%以上
plt.legend()
plt.grid(True, linestyle="--", alpha=0.7)
plt.tight_layout()
plt.show()
