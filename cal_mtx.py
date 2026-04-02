import numpy as np
from scipy.io import mmread


# 读取 .mtx 文件
matrix1 = mmread('orsirr_2.mtx').toarray()  # 转换为稠密矩阵
matrix2 = mmread('af23560.mtx').toarray()  # 转换为稠密矩阵
# 计算条件数
condition_number1 = np.linalg.cond(matrix1)
condition_number2 = np.linalg.cond(matrix2)

print(f"The condition number is: {condition_number1}")
print(f"The condition number is: {condition_number2}")
