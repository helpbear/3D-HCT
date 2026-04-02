import h5py
def load_data(mat_file, num):
    data_key = f'data{num}'
    info_key = f'info{num}'
    K_key = f'K{num}'
    E_key = f'E{num}'
    q_key = f'q_dof{num}'
    b_key = f'b_dof{num}'
    f_key = f'f_dof{num}'
    l_key = f'l_dof{num}'
    r_key = f'r_dof{num}'
    data = mat_file[data_key]
    info = mat_file[info_key]

    K_real = mat_file[K_key]['real'][:]
    K_imag = mat_file[K_key]['imag'][:]
    K = K_real + 1j * K_imag

    E_real = mat_file[E_key]['real'][:]
    E_imag = mat_file[E_key]['imag'][:]
    E = E_real + 1j * E_imag

    data_dict = h5py_group_to_dict(data)
    info_dict = h5py_group_to_dict(info)
    q_dof = mat_file[q_key][:]
    b_dof = mat_file[b_key][:]
    f_dof = mat_file[f_key][:]
    l_dof = mat_file[l_key][:]
    r_dof = mat_file[r_key][:]
    return info_dict, data_dict, K, E ,q_dof,b_dof,f_dof,l_dof,r_dof

def h5py_group_to_dict(group):
    data = {}
    for key, item in group.items():
        if isinstance(item, h5py.Group):
            data[key] = h5py_group_to_dict(item)  # 递归处理子组
        else:
            data[key] = item[()]  # 读取数据集的值
    return data