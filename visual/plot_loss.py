import re
import matplotlib.pyplot as plt
import numpy as np

# ===== 1. 日志路径（已按你提供的路径写好）=====
log_path = r"C:\Users\Administrator\Desktop\研一课程\研一下课程\深度学习\实验\实验3\full_sft_hust_15ep_train.log"

# ===== 2. 读取log并提取loss =====
steps = []
losses = []
global_step = 0

with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        # 匹配格式：Epoch:[1/15](10/107), loss: 3.8012
        match = re.search(r"Epoch:\[(\d+)/(\d+)\]\((\d+)/(\d+)\), loss:\s*([0-9\.]+)", line)

        if match:
            loss = float(match.group(5))

            global_step += 1
            steps.append(global_step)
            losses.append(loss)

# ===== 3. 平滑处理（移动平均）=====
window_size = 10  # 平滑窗口（可以改成5或20试试）
smooth_loss = np.convolve(losses, np.ones(window_size) / window_size, mode='valid')

smooth_steps = steps[:len(smooth_loss)]

# ===== 4. 绘图 =====
plt.figure(figsize=(8, 5))

# 原始曲线（透明一点）
plt.plot(steps, losses, alpha=0.3, label="Original Loss")

# 平滑曲线（主要展示）
plt.plot(smooth_steps, smooth_loss, linewidth=2, label="Smoothed Loss")

plt.xlabel("Training Step")
plt.ylabel("Loss")
plt.title("Training Loss Curve")

plt.legend()
plt.grid()
plt.tight_layout()

# ===== 5. 保存图片 =====
save_path = r"C:\Users\Administrator\Desktop\研一课程\研一下课程\深度学习\实验\实验3\loss_curve.png"
plt.savefig(save_path, dpi=300)

plt.show()

print("✅ 图已保存到：", save_path)