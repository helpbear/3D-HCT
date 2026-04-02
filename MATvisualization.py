# import scipy.io
# import scipy.sparse
# import matplotlib.pyplot as plt
# import matplotlib
#
# matplotlib.rcParams['font.family'] = 'SimHei'  # 设置字体为 SimHei，支持中文
#
# # 读取 MATLAB 的旧版 .mat 文件
# mat = scipy.io.loadmat('A11.mat')
#
# # 获取矩阵对象
# sparse_matrix = mat['A11']
#
# # # 如果它已经是稀疏格式，保持原格式；否则转换为稀疏格式
# # if not scipy.sparse.issparse(sparse_matrix):
# #     sparse_matrix = scipy.sparse.csr_matrix(sparse_matrix)
# #
# # # 可视化稀疏结构
# # plt.figure(figsize=(8, 8))  # 调整图像大小
# # plt.spy(sparse_matrix, markersize=2, color='b')  # 适当增大标记的尺寸并改变颜色
# # plt.title("稀疏矩阵结构图", fontsize=16)  # 设置标题字体大小
# # plt.xlabel("列", fontsize=14)  # 设置 x 轴标签
# # plt.ylabel("行", fontsize=14)  # 设置 y 轴标签
# # plt.xticks(fontsize=12)  # 调整 x 轴刻度字体大小
# # plt.yticks(fontsize=12)  # 调整 y 轴刻度字体大小
# # plt.grid(False)  # 去掉网格
# # plt.tight_layout()  # 自动调整布局以避免标签重叠
# #
# # # 显示图像
# # plt.show()
# #
# # # 保存为高清PNG格式
# # plt.savefig("sparse_matrix_plot.png", dpi=300, bbox_inches='tight')  # 设置 dpi 和 bbox_inches 以确保图像清晰
# coo = sparse_matrix.tocoo()  # 转换为COO格式获取行列索引
# plt.figure(figsize=(10, 6))
# plt.scatter(coo.col, coo.row, s=0.1, marker='.', color='black')  # 散点图
# plt.gca().invert_yaxis()  # 反转y轴
# plt.xlim(0, sparse_matrix.shape[1])  # 设置坐标轴范围
# plt.ylim(sparse_matrix.shape[0], 0)
# plt.xlabel('列索引')
# plt.ylabel('行索引')
# plt.title('稀疏矩阵 A11 的非零元素分布')
# plt.savefig('A11_sparsity_scatter.png', dpi=300, bbox_inches='tight')
# plt.show()

import scipy.io
import scipy.sparse as sp
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
matplotlib.rcParams['font.family'] = 'SimHei'  # 支持中文

# 加载 .mat 文件
mat = scipy.io.loadmat('A11_BIG.mat')
sparse_matrix = mat['A11']

# --- 检查数据类型 ---
print("类型:", type(sparse_matrix))
print("数据类型字段:", sparse_matrix.dtype)

# --- 手动转换为 SciPy 稀疏矩阵 ---
# 提取 MATLAB 稀疏矩阵的字段（字段名可能不同，需根据实际情况调整）
if isinstance(sparse_matrix, np.ndarray) and sparse_matrix.dtype.names is not None:
    data = sparse_matrix['data'].squeeze()
    ir = sparse_matrix['ir'].squeeze()
    jc = sparse_matrix['jc'].squeeze()
    shape = sparse_matrix['shape'][0]
    # 构建 CSC 稀疏矩阵
    scipy_sparse = sp.csc_matrix((data, ir, jc), shape=shape)
else:
    # 如果已经是密集矩阵，直接转换为稀疏矩阵（备用方案）
    scipy_sparse = sp.csc_matrix(sparse_matrix)

# --- 绘制稀疏结构 ---
plt.figure(figsize=(10, 6))
plt.spy(scipy_sparse, markersize=0.5, color='black')
plt.xlabel('列索引')
plt.ylabel('行索引')
plt.title('稀疏矩阵 AII 的非零元素分布')
plt.gca().invert_yaxis()
plt.savefig('A11_sparsity.png', dpi=300, bbox_inches='tight')
plt.show()