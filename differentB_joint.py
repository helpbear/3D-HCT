import torch 
def differentB_joint(B1, B2, a, b, c,device):
    B_matrix_L = B1
    B_matrix_R = B2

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
    BLVB = B_matrix_R[:a, 2*a:2*a+c]
    BRLB = B_matrix_R[a:2*a, :a]
    BRRB = B_matrix_R[a:2*a, a:2*a]
    BRVB = B_matrix_R[a:2*a, 2*a:2*a+c]
    BVLB = B_matrix_R[2*a:2*a+c, :a]
    BVRB = B_matrix_R[2*a:2*a+c, a:2*a]
    BVVB = B_matrix_R[2*a:2*a+c, 2*a:2*a+c]

    # 创建全零矩阵
    zeros_a_a = torch.zeros((a, a),device=device)
    zeros_a_c = torch.zeros((a, c),device=device)
    zeros_a_b = torch.zeros((a, b),device=device)
    zeros_b_a = torch.zeros((b, a),device=device)
    zeros_b_c = torch.zeros((b, c),device=device)
    zeros_c_a = torch.zeros((c, a),device=device)
    zeros_c_b = torch.zeros((c, b),device=device)



    # 使用 torch.hstack 进行水平拼接
    top_row = torch.hstack([BLLA, zeros_a_a, BLVA, zeros_a_c])
    middle_row = torch.hstack([zeros_a_a, BRRB, zeros_a_b, BRVB])
    bottom_row = torch.hstack([BVLA, zeros_b_a, BVVA, zeros_b_c])
    right_column = torch.hstack([zeros_c_a, BVRB, zeros_c_b, BVVB])

    # 使用 torch.vstack 进行垂直拼接
    B22 = torch.vstack([top_row, middle_row, bottom_row, right_column])
    # B22 = torch.block([[BLLA, torch.zeros((a, a)), BLVA, torch.zeros((a, c))],
    #                 [torch.zeros((a, a)), BRRB, torch.zeros((a, b)), BRVB],
    #                 [BVLA, torch.zeros((b, a)), BVVA, torch.zeros((b, c))],
    #                 [torch.zeros((c, a)), BVRB, torch.zeros((c, b)), BVVB]])

    # Calculate B11, B12, and B21
    B11 = BRRA + BLLB
    B12 = torch.hstack([BRLA, BLRB, BRVA, BLVB])
    # B12 = torch.block([[BRLA, BLRB, BRVA, BLVB]])
    B21 = torch.vstack([BLRA, BRLB, BVRA, BVLB])
    # B21 = torch.block([[BLRA],
    #                 [BRLB],
    #                 [BVRA],
    #                 [BVLB]])

    # Calculate the final B_matrix_L
    mat = torch.linalg.inv(B11)
    B_matrix_L = B22 - torch.matmul(torch.matmul(B21, mat), B12)

    return B_matrix_L