import numpy as np
import cupy as cp
import time

# 创建两个随机矩阵
matrix_size = 5000
np_matrix_a = (np.random.rand(matrix_size, matrix_size) + 1j * np.random.rand(matrix_size, matrix_size)).astype(np.complex64)
np_matrix_b = (np.random.rand(matrix_size, matrix_size) + 1j * np.random.rand(matrix_size, matrix_size)).astype(np.complex64)
np_matrix_c = (np.random.rand(matrix_size, matrix_size) + 1j * np.random.rand(matrix_size, matrix_size)).astype(np.complex64)
np_matrix_d = (np.random.rand(matrix_size, matrix_size) + 1j * np.random.rand(matrix_size, matrix_size)).astype(np.complex64)
# np_matrix_a = (np.random.rand(matrix_size, matrix_size) + 1j * np.random.rand(matrix_size, matrix_size)).astype(np.complex128)
# np_matrix_b = (np.random.rand(matrix_size, matrix_size) + 1j * np.random.rand(matrix_size, matrix_size)).astype(np.complex128)
# np_matrix_c = (np.random.rand(matrix_size, matrix_size) + 1j * np.random.rand(matrix_size, matrix_size)).astype(np.complex128)
# np_matrix_d = (np.random.rand(matrix_size, matrix_size) + 1j * np.random.rand(matrix_size, matrix_size)).astype(np.complex128)

cp_matrix_a = cp.asarray(np_matrix_a)
cp_matrix_b = cp.asarray(np_matrix_b)
cp_matrix_c = cp.asarray(np_matrix_c)
cp_matrix_d = cp.asarray(np_matrix_d)
# print("CPU:begin")
# start_time = time.time()
# mat = np.linalg.inv(np_matrix_b)
# for ii in range(3):
#     np_result = np.dot(np_matrix_a, mat)
# numpy_time1 = time.time() - start_time
#
# start_time = time.time()
# for ii in range(3):
#     np_result = np.dot(np_matrix_a, np.linalg.inv(np_matrix_b))
# numpy_time2 = time.time() - start_time
#
# start_time = time.time()
# for ii in range(3):
#     mat1 = np.linalg.inv(np_matrix_b)
#     np_result = np.dot(np_matrix_a, mat1)
# numpy_time3 = time.time() - start_time



print("GPU:begin")

start_time = time.time()
mat2 = cp.linalg.inv(cp_matrix_b)
print("1")

for ii in range(5):
    cp_result = cp_matrix_d-cp.dot(cp.dot(cp_matrix_a, mat2),cp_matrix_c)
cupy_time1 = time.time() - start_time
print("GPU.先计算逆再点乘:",cupy_time1)

print("2")
start_time = time.time()
for ii in range(5):
    cp_result = cp_matrix_d-cp.dot(cp.dot(cp_matrix_a, cp.linalg.inv(cp_matrix_b)),cp_matrix_c)
cupy_time2 = time.time() - start_time
print("GPU.逆和点乘再一行里面:",cupy_time2)

print("3")
start_time = time.time()
for ii in range(5):
    mat3 = cp.linalg.inv(cp_matrix_b)
    cp_result = cp_matrix_d-cp.dot(cp.dot(cp_matrix_a, mat3),cp_matrix_c)
cupy_time3 = time.time() - start_time
print("GPU.逆在循环内:",cupy_time3)

print("4")
start_time = time.time()
for ii in range(5):
    mat4 = cp.linalg.inv(cp_matrix_b)
    cp_result = cp_matrix_d-cp.matmul(cp.matmul(cp_matrix_a, mat4),cp_matrix_c)
cupy_time4 = time.time() - start_time
print("GPU.逆在循环内,用matmul:",cupy_time4)

print("5")
start_time = time.time()
for ii in range(5):
    mat5 = cp.linalg.inv(cp_matrix_b)
cupy_time5 = time.time() - start_time
print("GPU.求矩阵的逆:",cupy_time5)


# print("CPU.先计算逆再点乘:",numpy_time1)
# print("CPU.逆和点乘再一行里面:",numpy_time2)
# print("CPU.逆在循环内:",numpy_time3)