import scipy.io
import numpy as np
import cupy as cp
import time

# 载入 .mat 文件中的矩阵（假设矩阵变量名为 'A'）
mat = scipy.io.loadmat('A11.mat')
matrix = mat['A11']

# ========== CPU 求逆 100 次 ==========
cpu_matrix = matrix.copy()
start_time_cpu = time.time()

for _ in range(100):
    cpu_matrix = np.linalg.inv(cpu_matrix)

cpu_time = time.time() - start_time_cpu
print(f"[CPU] Time taken: {cpu_time:.4f} seconds")

# ========== GPU 求逆 100 次 ==========
# GPU 预热：做一次轻量运算，避免首次调用的初始化开销影响测试
_ = cp.linalg.inv(cp.eye(10))

# 将矩阵转移到 GPU 上
gpu_matrix = cp.asarray(matrix)

# 等待 GPU 准备好（同步）
cp.cuda.Device(0).synchronize()

start_time_gpu = time.time()

for _ in range(100):
    gpu_matrix = cp.linalg.inv(gpu_matrix)

# 等待所有 GPU 操作完成（重要）
cp.cuda.Device(0).synchronize()

gpu_time = time.time() - start_time_gpu
print(f"[GPU] Time taken: {gpu_time:.4f} seconds")
