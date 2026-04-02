import numpy as np
from operator import itemgetter

def Boundary_Steps(mat_file,info1, data1, K1, E1, q_dof, b_dof, f_dof):
    # 处理固定边界条件
    dofs = info1['elements']['quad']['dofs'].T
    hdf5_reference = data1['elementity'][2][0]
    ref = np.array(mat_file[hdf5_reference]).T

    # print(ref.shape)
    # print('1 ', data1.keys())
    # print('2 ', data1['elementity'])
    # print('3 ', data1['elementity'][0])
    # print('4 ', data1['elementity'][0][0])
    # print('5 ', mat_file[hdf5_reference])
    quad_idx = []

    for ii in range(len(f_dof)):  # 修改循环方式
        quad_idx.extend(np.where(ref == f_dof[ii])[0]+1)
    quad_idx = np.array(quad_idx)
    quad_idx = quad_idx.reshape(-1, 1)

    dofs_idx = []

    for ii in range(len(quad_idx)):
        dofs_idx.extend(dofs[9:33, quad_idx[ii] - 1])
    dofs_idx = np.array(dofs_idx)
    dofs_idx = dofs_idx.reshape(-1, 1)

    Xf = [x + 1 for x in dofs_idx]  # 确定固定边界上的自由度
    Xf = np.unique(Xf)
    Xf = Xf.reshape(-1, 1)
    X = np.arange(1, info1['ndofs'][0] + 1)
    X = np.setdiff1d(X, Xf)
    X = X.reshape(-1, 1)
#######################
    quad_idx = []

    for ii in range(len(q_dof)):  # 修改循环方式
        quad_idx.extend(np.where(ref == q_dof[ii])[0] + 1)
    quad_idx = np.array(quad_idx)
    quad_idx = quad_idx.reshape(-1, 1)

    dofs_idx = []

    for ii in range(len(quad_idx)):
        dofs_idx.extend(dofs[:, quad_idx[ii] - 1])
    dofs_idx = np.array(dofs_idx)
    dofs_idx = dofs_idx.reshape(-1, 1)
    dofs_front = [x + 1 for x in dofs_idx]  # 确定固定边界上的自由度
    dofs_front = np.unique(dofs_front)
    dofs_front = dofs_front.reshape(-1, 1)
    if dofs_front[0]==0:
        dofs_front = dofs_front[1:]
#################
    quad_idx = []

    for ii in range(len(b_dof)):  # 修改循环方式
        quad_idx.extend(np.where(ref == b_dof[ii])[0] + 1)
    quad_idx = np.array(quad_idx)
    quad_idx = quad_idx.reshape(-1, 1)

    dofs_idx = []

    for ii in range(len(quad_idx)):
        dofs_idx.extend(dofs[:, quad_idx[ii] - 1])
    dofs_idx = np.array(dofs_idx)
    dofs_idx = dofs_idx.reshape(-1, 1)
    dofs_back = [x + 1 for x in dofs_idx]  # 确定固定边界上的自由度
    dofs_back = np.unique(dofs_back)
    dofs_back = dofs_back.reshape(-1, 1)
    if dofs_back[0]==0:
        dofs_back = dofs_back[1:]

    # # 处理周期性边界条件
    # dofs_front = []
    # dofs_front.extend(np.where(info1['dofs']['coords'][:,1] ==0))
    # dofs_front = [x + 1 for x in dofs_front]
    # dofs_front = np.array(dofs_front)
    # dofs_front = dofs_front.reshape(-1, 1)
    #
    # dofs_back = []
    # dofs_back.extend(np.where(np.abs(info1['dofs']['coords'][:,1] - d[0, 0]) < 1e-15))
    #
    # dofs_back = [x + 1 for x in dofs_back]
    # dofs_back = np.array(dofs_back)
    # dofs_back = dofs_back.reshape(-1, 1)

    Xcoords = info1['dofs']['coords'][dofs_front.reshape(-1)-1, 2::-1]
    Xcoords = np.delete(Xcoords, 1, axis=1)
    Xcoords = np.hstack((Xcoords, dofs_front))
    Xcoords = np.around(Xcoords, decimals=9)
    # 按照第二列排序（升序）
    sortedData = sorted(Xcoords, key=itemgetter(1, 0))
    # 转换为NumPy数组
    sortedData = np.array(sortedData)
    # 最终排序后的数组
    finalSortedData_front = sortedData
    dofs_front = finalSortedData_front[:, 2]

    Xcoords = info1['dofs']['coords'][dofs_back.reshape(-1)-1, 2::-1]
    Xcoords = np.delete(Xcoords, 1, axis=1)
    Xcoords = np.hstack((Xcoords, dofs_back))
    Xcoords = np.around(Xcoords, decimals=9)
    # 按照第二列排序（升序）
    sortedData = sorted(Xcoords, key=itemgetter(1, 0))
    # 转换为NumPy数组
    sortedData = np.array(sortedData)

    # 最终排序后的数组
    finalSortedData_back = sortedData
    dofs_back = finalSortedData_back[:, 2]

    dofs_front = dofs_front.astype(int)
    dofs_back = dofs_back.astype(int)
    dofs_front -= 1
    dofs_back -= 1

    K1[dofs_front, :] = K1[dofs_front, :] + K1[dofs_back, :]
    K1[:, dofs_front] = K1[:, dofs_front] + K1[:, dofs_back]
    E1[dofs_front, :] += E1[dofs_back, :]
    E1[:, dofs_front] += E1[:, dofs_back]
    dofs_back += 1
    return K1, E1, X, Xf, dofs_back