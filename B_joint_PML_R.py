import torch 
def B_joint_PML_R(B1, B2, a, b,device):
    B_matrix_L = B1
    B_matrix_R = B2

    # 对右侧 B 矩阵进行分块
    BLLB = B_matrix_R[:a, :a]
    BLRB = B_matrix_R[:a, a:2*a]

    BRLB = B_matrix_R[a:2*a, :a]
    BRRB = B_matrix_R[a:2*a, a:2*a]

    # 对左侧 B 矩阵进行分块
    BLLA = B_matrix_L[:a, :a]
    BLRA = B_matrix_L[:a, a:2*a]
    BLVA = B_matrix_L[:a, 2*a:2*a+b]

    BRLA = B_matrix_L[a:2*a, :a]
    BRRA = B_matrix_L[a:2*a, a:2*a]
    BRVA = B_matrix_L[a:2*a, 2*a:2*a+b]

    BVLA = B_matrix_L[2*a:2*a+b, :a]
    BVRA = B_matrix_L[2*a:2*a+b, a:2*a]
    BVVA = B_matrix_L[2*a:2*a+b, 2*a:2*a+b]

    zeros_a_a = torch.zeros((a, a), dtype=BLLA.dtype, device=device)
    zeros_a_b = torch.zeros((a, b), dtype=BRRB.dtype, device=device)
    zeros_b_a = torch.zeros((b, a), dtype=BVVA.dtype, device=device)

    # 使用 torch.hstack 进行水平拼接
    top_left = torch.hstack([BLLA, zeros_a_a, BLVA])
    top_right = torch.hstack([zeros_a_a, BRRB, zeros_a_b])
    bottom_left = torch.hstack([BVLA, zeros_b_a, BVVA])
    B22 = torch.vstack([top_left, top_right, bottom_left])

    # 创建 B11
    B11 = BRRA + BLLB

    # 使用 torch.hstack 和 torch.vstack 进行水平和垂直拼接
    B12 = torch.hstack([BRLA, BLRB, BRVA])
    B21 = torch.vstack([BLRA, BRLB, BVRA])
    # 使用 np.block 组合块矩阵
    # B22 = np.block([[BLLA, np.zeros((a, a), dtype=BLLA.dtype), BLVA],
    #                 [np.zeros((a, a), dtype=BLLA.dtype), BRRB, np.zeros((a, b), dtype=BRRB.dtype)],
    #                  [BVLA, np.zeros((b, a), dtype=BVLA.dtype), BVVA]])
    #
    # B11 = BRRA + BLLB
    # B12 = np.block([[BRLA, BLRB, BRVA]])
    # B21 = np.block([[BLRA],
    #                 [BRLB],
    #                 [BVRA]])
    # 计算 B_matrix_L
    mat = torch.linalg.inv(B11)
    B_matrix_L = B22 - torch.matmul(torch.matmul(B21, mat), B12)

    return B_matrix_L
