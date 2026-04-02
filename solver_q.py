import torch 
def solver_q(a, b, B_matrix_L,device):
    BLL = B_matrix_L[:a, :a]
    BLR = B_matrix_L[:a, a:2 * a]
    BLV1 = B_matrix_L[:a, 2 * a:2 * a + 2 * b]
    BLVE = B_matrix_L[:a, 2 * a + 2 * b:2 * a + 4 * b]
    BLV2 = B_matrix_L[:a, 2 * a + 4 * b:2 * a + 6 * b]

    BRL = B_matrix_L[a:2 * a, :a]
    BRR = B_matrix_L[a:2 * a, a:2 * a]
    BRV1 = B_matrix_L[a:2 * a, 2 * a:2 * a + 2 * b]
    BRVE = B_matrix_L[a:2 * a, 2 * a + 2 * b:2 * a + 4 * b]
    BRV2 = B_matrix_L[a:2 * a, 2 * a + 4 * b:2 * a + 6 * b]

    BVEL = B_matrix_L[2 * a + 2 * b:2 * a + 4 * b, :a]
    BVER = B_matrix_L[2 * a + 2 * b:2 * a + 4 * b, a:2 * a]
    BVEV1 = B_matrix_L[2 * a + 2 * b:2 * a + 4 * b, 2 * a:2 * a + 2 * b]
    BVEVE = B_matrix_L[2 * a + 2 * b:2 * a + 4 * b, 2 * a + 2 * b:2 * a + 4 * b]
    BVEV2 = B_matrix_L[2 * a + 2 * b:2 * a + 4 * b, 2 * a + 4 * b:2 * a + 6 * b]

    # 使用 torch.hstack 进行水平拼接
    top_row = torch.hstack([BLL, BLR])
    bottom_row = torch.hstack([BRL, BRR])

    # 使用 torch.vstack 进行垂直拼接
    C11 = torch.vstack([top_row, bottom_row])
    # C11 = np.block([[BLL, BLR],
    #                 [BRL, BRR]])

    Ve = torch.zeros(2 * b,dtype=torch.complex64,device=device).reshape(-1, 1)
    Ve[:b] = 1
    V1 = torch.zeros(2 * b,dtype=torch.complex64,device=device).reshape(-1, 1)
    V2 = torch.zeros(2 * b,dtype=torch.complex64,device=device).reshape(-1, 1)

    block11 = torch.hstack([BLV1, BLVE, BLV2])
    block12 = torch.hstack([BRV1, BRVE, BRV2])
    block1 = torch.vstack([block11, block12])
    # 计算第二个 np.block
    block2 = torch.vstack([V1, Ve, V2])

    #X = ((C11)^-1)*(-[BLV1,BLVE,BLV2;BRV1,BRVE,BRV2]*[V1;Ve;V2]);
    C11 = torch.linalg.inv(C11)
    X = torch.matmul(C11,torch.matmul(-block1, block2))

    # X = np.linalg.inv(C11).matmul(-np.block([[BLV1, BLVE, BLV2], [BRV1, BRVE, BRV2]]).matmul(np.block([[V1], [Ve], [V2]])))
    # X = np.linalg.solve(C11, -np.block([BLV1, BLVE, BLV2, BRV1, BRVE, BRV2]).matmul(np.block([V1, Ve, V2])))

    # 计算 np.block
    block1 = torch.hstack([BVEL, BVER, BVEV1, BVEVE, BVEV2])
    block2 = torch.vstack([X, V1, Ve, V2])

    # 使用 matmul 进行矩阵相乘
    qe = -block1.matmul(block2)
    # qe = -np.block([[BVEL, BVER, BVEV1, BVEVE, BVEV2]]).matmul(np.block([[X], [V1], [Ve], [V2]]))

    return qe
