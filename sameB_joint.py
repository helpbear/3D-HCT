import torch 
def sameB_joint(B1, B2, a, b ,device):
    B_matrix_L = B1
    B_matrix_R = B2

    # 首先将B矩阵分块
    BLLA = B_matrix_L[:a, :a]
    BLRA = B_matrix_L[:a, a:2*a]
    BLVA = B_matrix_L[:a, 2*a:2*a+b]

    BRLA = B_matrix_L[a:2*a, :a]
    BRRA = B_matrix_L[a:2*a, a:2*a]
    BRVA = B_matrix_L[a:2*a, 2*a:2*a+b]

    BVLA = B_matrix_L[2*a:2*a+b, :a]
    BVRA = B_matrix_L[2*a:2*a+b, a:2*a]
    BVVA = B_matrix_L[2*a:2*a+b, 2*a:2*a+b]

    BLLB = B_matrix_R[:a, :a]
    BLRB = B_matrix_R[:a, a:2*a]
    BLVB = B_matrix_R[:a, 2*a:2*a+b]

    BRLB = B_matrix_R[a:2*a, :a]
    BRRB = B_matrix_R[a:2*a, a:2*a]
    BRVB = B_matrix_R[a:2*a, 2*a:2*a+b]

    BVLB = B_matrix_R[2*a:2*a+b, :a]
    BVRB = B_matrix_R[2*a:2*a+b, a:2*a]
    BVVB = B_matrix_R[2*a:2*a+b, 2*a:2*a+b]

    B11 = BRRA + BLLB
    # 创建全零矩阵
    zeros_a_a = torch.zeros((a, a), dtype=BLLA.dtype, device=device)

    # 使用 torch.hstack 进行水平拼接
    B12 = torch.hstack([BRLA, BLRB, BRVA + BLVB])

    # 使用 torch.vstack 进行垂直拼接
    B21 = torch.vstack([BLRA, BRLB, BVRA + BVLB])

    # 使用 torch.hstack 和 torch.vstack 进行块拼接
    top_left = torch.hstack([BLLA, zeros_a_a, BLVA])
    top_right = torch.hstack([zeros_a_a, BRRB, BRVB])
    bottom_left = torch.hstack([BVLA, BVRB, BVVA + BVVB])
    B22 = torch.vstack([top_left, top_right, bottom_left])
    torch.block_diag()
    # B12 = np.block([[BRLA, BLRB, BRVA + BLVB]])
    # B21 = np.block([[BLRA],
    #                  [BRLB],
    #                  [BVRA + BVLB]])
    # B22 = np.block([[BLLA, np.zeros((a, a), dtype=BLLA.dtype), BLVA],
    #                 [np.zeros((a, a), dtype=BLLA.dtype), BRRB, BRVB],
    #                 [BVLA, BVRB, BVVA + BVVB]])
    mat = torch.linalg.inv(B11)
    B_matrix_L = B22 - torch.matmul(torch.matmul(B21, mat), B12)

    return B_matrix_L
