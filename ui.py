import tkinter as tk
from tkinter import filedialog
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import time

def select_file():
    file_path = filedialog.askopenfilename(filetypes=[("MAT files", "*.mat")])
    if file_path:
        file_var.set(file_path)

def plot_graph():
    try:
        lam = float(entry_lambda.get())
        w = float(entry_w.get())
        nr = int(entry_nr.get())
        nidt = int(entry_nidt.get())
        d = float(entry_d.get())
        start = float(entry_start.get())
        end = float(entry_end.get())
        step = float(entry_step.get())
        mat_path = file_var.get()
    except ValueError:
        time_label.config(text="请输入合法数值")
        return

    start_time = time.time()

    # 示例图：sin(lam * x)，可替换为你的稀疏矩阵可视化
    x = np.arange(start, end, step)
    y = np.sin(lam * x)

    ax.clear()
    ax.plot(x, y)
    ax.set_title(f"Plot from: {mat_path}")
    ax.grid(True)
    canvas.draw()

    end_time = time.time()
    elapsed = end_time - start_time
    time_label.config(text=f"运行时间：{elapsed:.4f} 秒")

# 创建主窗口
root = tk.Tk()
root.title("参数可视化工具")
root.geometry("1000x600")

# 左侧区域：参数输入
frame_left = tk.Frame(root)
frame_left.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)

labels = ["lambda", "w", "nr", "nidt", "d", "start", "end", "step"]
entries = []

for label in labels:
    tk.Label(frame_left, text=label).pack(anchor="w")
    entry = tk.Entry(frame_left)
    entry.pack(fill=tk.X, pady=2)
    entries.append(entry)

entry_lambda, entry_w, entry_nr, entry_nidt, entry_d, entry_start, entry_end, entry_step = entries

# 文件选择组件
tk.Label(frame_left, text="选择MAT文件：").pack(anchor="w", pady=(10, 0))
file_var = tk.StringVar()
tk.Entry(frame_left, textvariable=file_var, state="readonly").pack(fill=tk.X)
tk.Button(frame_left, text="浏览...", command=select_file).pack(pady=5)

# 绘图按钮
tk.Button(frame_left, text="运行绘图", command=plot_graph).pack(pady=10)

# 显示运行时间
time_label = tk.Label(frame_left, text="运行时间：")
time_label.pack()

# 右侧区域：图像显示
frame_right = tk.Frame(root)
frame_right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

fig, ax = plt.subplots(figsize=(6, 4))
canvas = FigureCanvasTkAgg(fig, master=frame_right)
canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

root.mainloop()
