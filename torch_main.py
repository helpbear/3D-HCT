import h5py
import torch
import time
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from Boundary_Steps import Boundary_Steps
from load_data import load_data
from dofs_sort import dofs_sort
from KE_sort import KE_sort
from sameB_joint import sameB_joint
from B_joint_PML_R import B_joint_PML_R
from B_joint_PML_L import B_joint_PML_L
from solver_q import solver_q
from AtoB import AtoB
from differentB_joint import differentB_joint
from convert_to_tensors_and_move_to_device32 import convert_to_tensors_and_move_to_device32
from convert_to_tensors_and_move_to_device64 import convert_to_tensors_and_move_to_device64

def get_device():
    if torch.cuda.is_available():
        # if torch.cuda.is_available() == 0:  #使用CPU
        # 获取可用的 GPU 数量
        num_gpus = torch.cuda.device_count()
        if num_gpus > 1:
            # 如果有多个 GPU 可用，选择第二个 GPU
            device = torch.device('cuda:1')
            print(f"Using {num_gpus} GPUs. Selected GPU: {device}")
        else:
            # 如果只有一个 GPU 可用，选择该 GPU
            device = torch.device('cuda:0')
            print("Using GPU.")
    else:
        # 如果没有可用的 GPU，则选择 CPU
        device = torch.device('cpu')
        print("Using CPU.")
    return device

def torch_main(Begin,End,Step,device,mat,rank):

    lambda_var = 12e-6
    mat_file = h5py.File(mat, 'r')
    replaceu = mat_file['replaceu'][:]
    v_dof1 = mat_file['v_dof1'][:]
    info1_dict, data1_dict, K1, E1, q_dof1, b_dof1, f_dof1, l_dof1, r_dof1 = load_data(mat_file, 1)
    info2_dict, data2_dict, K2, E2, q_dof2, b_dof2, f_dof2, l_dof2, r_dof2 = load_data(mat_file, 2)
    info3_dict, data3_dict, K3, E3, q_dof3, b_dof3, f_dof3, l_dof3, r_dof3 = load_data(mat_file, 3)
    info4_dict, data4_dict, K4, E4, q_dof4, b_dof4, f_dof4, l_dof4, r_dof4 = load_data(mat_file, 4)
    print(f"{rank+1}.data load successfully")

    K1, E1, X1, Xf1, dofs_back1 = Boundary_Steps(mat_file, info1_dict, data1_dict, K1, E1, q_dof1, b_dof1, f_dof1)
    K2, E2, X2, Xf2, dofs_back2 = Boundary_Steps(mat_file, info2_dict, data2_dict, K2, E2, q_dof2, b_dof2, f_dof2)
    K3, E3, X3, Xf3, dofs_back3 = Boundary_Steps(mat_file, info3_dict, data3_dict, K3, E3, q_dof3, b_dof3, f_dof3)
    K4, E4, X4, Xf4, dofs_back4 = Boundary_Steps(mat_file, info4_dict, data4_dict, K4, E4, q_dof4, b_dof4, f_dof4)
    print(f"{rank+1}.Boundary setup successfully")

    Xl1, Xr1, Xv, Xi1 = dofs_sort(mat_file, info1_dict, data1_dict, dofs_back1, X1, Xf1, l_dof1, r_dof1,v_dof1)
    Xl2, Xr2, _, Xi2 = dofs_sort(mat_file, info2_dict, data2_dict, dofs_back2, X2, Xf2, l_dof2,r_dof2, 0)
    Xl3, Xr3, _, Xi3 = dofs_sort(mat_file, info3_dict, data3_dict, dofs_back3, X3, Xf3, l_dof3 ,r_dof3, 0)
    Xl4, Xr4, _, Xi4 = dofs_sort(mat_file, info4_dict, data4_dict, dofs_back4, X4, Xf4, l_dof4,r_dof4, 0)
    print(f"{rank+1}.Dofs divided successfully")

    K1, E1 = KE_sort(K1, E1, Xl1, Xr1, Xi1, Xv)
    K2, E2 = KE_sort(K2, E2, Xl2, Xr2, Xi2, 0)
    K3, E3 = KE_sort(K3, E3, Xl3, Xr3, Xi3, 0)
    K4, E4 = KE_sort(K4, E4, Xl4, Xr4, Xi4, 0)
    print(f"{rank+1}.KE matrix sorted successfully")

    K1, E1, Xl1, Xr1, Xi1, Xv1 = convert_to_tensors_and_move_to_device32(K1, E1, Xl1, Xr1, Xi1, Xv, device)
    K2, E2, Xl2, Xr2, Xi2, _ = convert_to_tensors_and_move_to_device32(K2, E2, Xl2, Xr2, Xi2, Xv, device)
    K3, E3, Xl3, Xr3, Xi3, _ = convert_to_tensors_and_move_to_device32(K3, E3, Xl3, Xr3, Xi3, Xv, device)
    K4, E4, Xl4, Xr4, Xi4, _ = convert_to_tensors_and_move_to_device64(K4, E4, Xl4, Xr4, Xi4, Xv, device)
    print(f"{rank+1}.Tensorization successful")

    freq = np.arange(Begin, End, Step)
    D = 0.001
    Y11 = []
    Q = []
    Z11 = []
    S11 = []
    Y_value = []
    NIDT = 128
    NR = 256
    b_IDT = [index + 1 for index in range(len(bin(NIDT)[2:])) if (NIDT >> index) & 1]
    b_Re = [index +1 for index in range(len(bin(NR)[2:])) if (NR >> index) & 1] #+1 是为了保证后面的数组大小合适
    b_IDT1 = int(b_IDT[0])
    b_Re1 = int(b_Re[0])
    w = 40
    W = w * 10
    jj = 0
    qA = torch.empty((len(Xv), 0), device=device)
    time_start = time.time()
    for f in tqdm(freq, desc=f'Progress{rank+1}', bar_format='{l_bar}{bar:10}{r_bar}', colour='green'):
        B_matrix = AtoB(K1, E1, D, f, len(Xl1), len(Xi1), len(Xr1), len(Xv))
        PML_L_B_matrix = AtoB(K2, E2, D, f, len(Xl2), len(Xi2), len(Xr2), 0)
        PML_R_B_matrix = AtoB(K3, E3, D, f, len(Xl3), len(Xi3), len(Xr3), 0)
        SAWd_B_matrix = AtoB(K4, E4, D, f, len(Xl4), len(Xi4), len(Xr4), 0)
        SAWd_B_matrix= torch.tensor(SAWd_B_matrix, dtype=torch.complex64)
        B_lab1 = [None] * (max(b_IDT1, b_Re1))
        B_lab1 = [torch.zeros((max(b_IDT1,b_Re1)), device=device) if item is None else item for item in B_lab1]

        B_matrix_L = differentB_joint(B_matrix, B_matrix, len(Xl1), len(Xv), len(Xv), device)
        B_lab1[0] = B_matrix_L

        for ii in range(1, max(b_Re1, b_IDT1)):
            B_matrix_L = sameB_joint(B_matrix_L, B_matrix_L, len(Xl1), 2 * len(Xv),device)
            B_lab1[ii] = B_matrix_L

        # B_matrix_L = sameB_joint(B_lab1[6], B_lab1[5], len(Xl1), 2 * len(Xv),device)
        # B_matrix_L = sameB_joint(B_matrix_L, B_lab1[2], len(Xl1), 2 * len(Xv),device)
        # B_IDT100 = B_matrix_L
        if len(b_IDT) == 1:
            B_IDT = B_lab1[b_IDT[0]-1]
        else:
            B_matrix_L = B_lab1[b_IDT[0]-1]
            for ii in range(1, len(b_IDT)):
                B_matrix_L = sameB_joint(B_matrix_L, B_lab1[b_IDT[ii]], len(Xl1), 2 * len(Xv))
            B_IDT = B_matrix_L

        # B_matrix_L = sameB_joint(B_lab1[7], B_lab1[6], len(Xl1), 2 * len(Xv),device)
        # B_matrix_L = sameB_joint(B_matrix_L, B_lab1[3], len(Xl1), 2 * len(Xv),device)
        # B_Re200 = B_matrix_L
        if len(b_Re) == 1:
            B_Re = B_lab1[b_Re[0]-1]
        else:
            B_matrix_L = B_lab1[b_Re[0]-1]
            for ii in range(1, len(b_Re)):
                B_matrix_L = sameB_joint(B_matrix_L, B_lab1[b_Re[ii]], len(Xl1), 2 * len(Xv))
            B_Re = B_matrix_L

        B_matrix_L = B_joint_PML_R(B_IDT, SAWd_B_matrix, len(Xl1), 2 * len(Xv), device)
        B_matrix_L = B_joint_PML_R(B_matrix_L, SAWd_B_matrix, len(Xl1), 2 * len(Xv), device)
        B_matrix_L = B_joint_PML_R(B_matrix_L, SAWd_B_matrix, len(Xl1), 2 * len(Xv), device)

        B_matrix_L = B_joint_PML_L(SAWd_B_matrix, B_matrix_L, len(Xl1), 2 * len(Xv), device)
        B_matrix_L = B_joint_PML_L(SAWd_B_matrix, B_matrix_L, len(Xl1), 2 * len(Xv), device)
        B_matrix_IDT = B_joint_PML_L(SAWd_B_matrix, B_matrix_L, len(Xl1), 2 * len(Xv), device)

        B_matrix_L = differentB_joint(B_Re, B_matrix_IDT, len(Xl1), 2 * len(Xv), 2 * len(Xv), device)
        B_matrix_L = differentB_joint(B_matrix_L, B_Re, len(Xl1), 4 * len(Xv), 2 * len(Xv), device)
        B_matrix_L = B_joint_PML_L(PML_L_B_matrix, B_matrix_L, len(Xl1), 6 * len(Xv), device)
        B_matrix_L = B_joint_PML_R(B_matrix_L, PML_R_B_matrix, len(Xl1), 6 * len(Xv), device)

        qe = solver_q(len(Xl1), len(Xv), B_matrix_L,device)
        qA = torch.hstack((qA, qe[:len(Xv), 0].reshape(-1, 1)))
        Q.append(torch.sum(qA[:, jj]) * replaceu[0, 0] * replaceu[0, 0])
        Y11.append(1j * W * 2 * torch.pi * f * Q[jj])
        S11.append((1 / 50 - Y11[jj]) / (1 / 50 + Y11[jj]))
        Z11.append(torch.angle(1 / Y11[jj]))
        Yval = 20 * torch.log10(1 / torch.abs(Y11[jj])).cpu().numpy()
        Y_value.append(Yval)
        jj += 1
        # 实时图形更新
        # plt.plot(freq[:jj], Y_value[:jj], 'ro-')
        # plt.xlabel('Frequency')
        # plt.ylabel('Y_value')
        # plt.title('Y_value vs Frequency')
        # plt.pause(0.01)

    print(f'{rank+1}.Time cost = %fs' % (time.time() - time_start))
    mat_file.close()
    return Y_value

if __name__ == "__main__":
    device=get_device()
    torch_main(430e6,470e6,0.05e6,device,'matlab4.mat',0)
