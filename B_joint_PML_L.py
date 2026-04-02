import torch 
def B_joint_PML_L(B1, B2, a, b,device):
    B_matrix_L = B1
    B_matrix_R = B2

    # 对左侧 B 矩阵进行分块
    BLLA = B_matrix_L[:a, :a]
    BLRA = B_matrix_L[:a, a:2*a]

    BRLA = B_matrix_L[a:2*a, :a]
    BRRA = B_matrix_L[a:2*a, a:2*a]

    # 对右侧 B 矩阵进行分块
    BLLB = B_matrix_R[:a, :a]
    BLRB = B_matrix_R[:a, a:2*a]
    BLVB = B_matrix_R[:a, 2*a:2*a+b]

    BRLB = B_matrix_R[a:2*a, :a]
    BRRB = B_matrix_R[a:2*a, a:2*a]
    BRVB = B_matrix_R[a:2*a, 2*a:2*a+b]

    BVLB = B_matrix_R[2*a:2*a+b, :a]
    BVRB = B_matrix_R[2*a:2*a+b, a:2*a]
    BVVB = B_matrix_R[2*a:2*a+b, 2*a:2*a+b]

    # 创建全零矩阵
    zeros_a_a = torch.zeros((a, a), dtype=BLLA.dtype, device=device)
    zeros_a_b = torch.zeros((a, b), dtype=BLLA.dtype, device=device)
    zeros_b_a = torch.zeros((b, a), dtype=BLLA.dtype, device=device)

    # 使用 torch.hstack 和 torch.vstack 进行水平和垂直拼接
    top_left = torch.hstack([BLLA, zeros_a_a, zeros_a_b])
    top_right = torch.hstack([zeros_a_a, BRRB, BRVB])
    bottom_left = torch.hstack([zeros_b_a, BVRB, BVVB])
    B22 = torch.vstack([top_left, top_right, bottom_left])

    # 创建 B11
    B11 = BRRA + BLLB

    # 使用 torch.hstack 和 torch.vstack 进行水平和垂直拼接
    B12 = torch.hstack([BRLA, BLRB, BLVB])
    B21 = torch.vstack([BLRA, BRLB, BVLB])
    # 使用 np.block 组合块矩阵
    # B22 = np.block([[BLLA, np.zeros((a, a), dtype=BLLA.dtype), np.zeros((a, b), dtype=BLLA.dtype)],
    #                 [np.zeros((a, a), dtype=BLLA.dtype), BRRB, BRVB],
    #                 [np.zeros((b, a), dtype=BLLA.dtype), BVRB, BVVB]])
    #
    # B11 = BRRA + BLLB
    # B12 = np.block([[BRLA, BLRB, BLVB]])
    # B21 = np.block([[BLRA],
    #                 [BRLB],
    #                 [BVLB]])
    # 计算 B_matrix_L
    mat = torch.linalg.inv(B11)
    B_matrix_L = B22 - torch.matmul(torch.matmul(B21, mat), B12)

    return B_matrix_L
