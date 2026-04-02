import numpy as np
from operator import itemgetter

def dofs_sort(mat_file,info1, data1, dofs_back, X, Xf, l_dof,r_dof,v_dof):
    dofs = info1['elements']['quad']['dofs'].T
    hdf5_reference = data1['elementity'][2][0]
    ref = np.array(mat_file[hdf5_reference]).T
    quad_idx=[]
    quad_idx.extend(np.where(ref == v_dof)[0]+1)
    quad_idx = np.array(quad_idx)
    quad_idx = quad_idx.reshape(-1, 1)

    dofs_idx = []
    for ii in range(len(quad_idx)):
        dofs_idx.extend(dofs[0:9, quad_idx[ii] - 1])

    Xv = [x + 1 for x in dofs_idx]
    Xv = np.unique(Xv)
    Xv = np.setdiff1d(Xv, dofs_back)
    Xv = Xv.reshape(-1, 1)

    # Xl = []
    # Xl.extend(np.where(info1['dofs']['coords'][:,0] == 0)[0])
    # Xl = [x + 1 for x in Xl]
    # Xl = np.array(Xl)
    # Xl = Xl.reshape(-1, 1)
    #
    # Xr = []
    # Xr.extend(np.where(np.abs(info1['dofs']['coords'][:,0] - lam) < 1e-15)[0])
    # Xr = [x + 1 for x in Xr]
    # Xr = np.array(Xr)
    # Xr = Xr.reshape(-1, 1)
    #
    # Xl = np.setdiff1d(Xl, Xf)
    # Xl = np.setdiff1d(Xl, dofs_back)
    # Xr = np.setdiff1d(Xr, Xf)
    # Xr = np.setdiff1d(Xr, dofs_back)
    # Xl = Xl.reshape(-1, 1)
    # Xr = Xr.reshape(-1, 1)
    quad_idx = []

    for ii in range(len(l_dof)):  # 修改循环方式
        quad_idx.extend(np.where(ref == l_dof[ii])[0] + 1)
    quad_idx = np.array(quad_idx)
    quad_idx = quad_idx.reshape(-1, 1)

    dofs_idx = []

    for ii in range(len(quad_idx)):
        dofs_idx.extend(dofs[:, quad_idx[ii] - 1])
    dofs_idx = np.array(dofs_idx)
    dofs_idx = dofs_idx.reshape(-1, 1)
    Xl = [x + 1 for x in dofs_idx]  # 确定固定边界上的自由度
#######
    quad_idx = []

    for ii in range(len(r_dof)):  # 修改循环方式
        quad_idx.extend(np.where(ref == r_dof[ii])[0] + 1)
    quad_idx = np.array(quad_idx)
    quad_idx = quad_idx.reshape(-1, 1)

    dofs_idx = []
    for ii in range(len(quad_idx)):
        dofs_idx.extend(dofs[:, quad_idx[ii] - 1])
    dofs_idx = np.array(dofs_idx)
    dofs_idx = dofs_idx.reshape(-1, 1)
    Xr = [x + 1 for x in dofs_idx]

    Xl = np.setdiff1d(Xl, Xf)
    Xl = np.setdiff1d(Xl, dofs_back)
    Xl = Xl.reshape(-1, 1)

    Xr = np.setdiff1d(Xr, Xf)
    Xr = np.setdiff1d(Xr, dofs_back)
    Xr = Xr.reshape(-1, 1)
    if Xl[0] == 0:
        Xl = Xl[1:]
    if Xr[0] == 0:
        Xr = Xr[1:]

    # Sort left boundary dofs by coordinates
    Xcoords = info1['dofs']['coords'][Xl.reshape(-1)-1, 1:3]
    Xcoords = np.column_stack((Xcoords, Xl))
    Xcoords = np.around(Xcoords, decimals=8)
    sortedData = sorted(Xcoords, key=itemgetter(1, 0))
    sortedData = np.array(sortedData)
    finalSortedData1 = sortedData
    Xl = finalSortedData1[:, 2]

    # Sort right boundary dofs by coordinates
    Xcoords = info1['dofs']['coords'][Xr.reshape(-1)-1, 1:3]
    Xcoords = np.column_stack((Xcoords, Xr))
    Xcoords = np.around(Xcoords, decimals=8)
    sortedData = sorted(Xcoords, key=itemgetter(1, 0))
    sortedData = np.array(sortedData)
    finalSortedData1 = sortedData
    Xr = finalSortedData1[:, 2]

    dofs_back = dofs_back.T
    Xl = Xl.astype(np.int32)
    Xr = Xr.astype(np.int32)
    Xv = Xv.reshape(-1)
    Xi = np.setdiff1d(X, np.concatenate((Xl, Xr, Xv, dofs_back), axis=0)).reshape(-1, 1)
    Xl = Xl.reshape(-1, 1)
    Xr = Xr.reshape(-1, 1)
    Xv = Xv.reshape(-1, 1)
    return Xl, Xr, Xv, Xi