import h5py
import scipy.sparse
import time
import numpy as np
from scipy.sparse.linalg import cg

mat = 'A11.mat'

# 使用h5py读取MATLAB文件
mat_file = h5py.File(mat, 'r')

# 提取稀疏矩阵
sparse_matrix = mat_file['A11']

# 合并 'real' 和 'imag' 字段为复数数组
complex_data = sparse_matrix['data']['real'] + 1j * sparse_matrix['data']['imag']

# 转换为稀疏矩阵类型，并将数据类型设置为复数
sparse_matrix = scipy.sparse.csr_matrix((complex_data[:], sparse_matrix['ir'][:], sparse_matrix['jc'][:]), dtype=complex)

# 构造一个非零右侧向量 b
b = np.eye(sparse_matrix.shape[0], dtype=complex)

# 使用共轭梯度法求解 Ax = b
start_time = time.time()
x, info = cg(sparse_matrix, b)
end_time = time.time()

# 打印求逆所需的时间
print("求逆耗时:", end_time - start_time, "秒")
