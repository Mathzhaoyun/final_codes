import os
import pandas as pd
from readTrafficSigns import readTrafficSigns

# 读取训练数据
train_images, train_labels = readTrafficSigns('trainingset')

# 构造 image_path 和 classId
data = []
for i in range(len(train_images)):
    class_id = train_labels[i]
    img_path = f"{int(class_id):05d}/{i:05d}.ppm"
    data.append([img_path, class_id])

# 保存为 training.csv
train_dir = "trainingset"
df = pd.DataFrame(data, columns=["image_path", "classId"])
df.to_csv(os.path.join(train_dir, "training.csv"), index=False)
print("training.csv 已生成！")