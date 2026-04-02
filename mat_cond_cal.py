import scipy.io
import numpy as np
import time

# 载入 .mat 文件中的矩阵（假设矩阵变量名为 'A'）
mat = scipy.io.loadmat('A11_BIG.mat')
matrix = mat['A11']

# 计算奇异值
U, S, Vt = np.linalg.svd(matrix)

# 输出奇异值
print("奇异值：", S)

# 计算条件数
condition_number = np.linalg.cond(matrix)
print("矩阵的条件数：", condition_number)

# 求矩阵的最大值和最小值
max_value = np.max(matrix)
min_value = np.min(matrix)

# 输出最大值和最小值
print("矩阵的最大值：", max_value)
print("矩阵的最小值：", min_value)
# 计算矩阵的非零元素数
nnz = np.count_nonzero(matrix)

# 计算矩阵的总元素数
total_elements = matrix.size

# 计算稀疏度
sparsity = nnz / total_elements

# 输出结果
print("矩阵的非零元素数：", nnz)
print("矩阵的总元素数：", total_elements)
print("矩阵的稀疏度（非零元素的比例）：", sparsity)