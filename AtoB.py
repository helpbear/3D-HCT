import torch

def AtoB(K, E, D, f, a, b, c, d):
    # a = len(Xl); b = len(Xi); c = len(Xr); d = len(Xv);

    A = (1 + 1j * D) * K - 4 * torch.pi ** 2 * f ** 2 * E  # Assemble the IDT_A matrix
    # Check if d is not zero
    if d != 0:
        ALL = A[0:a, 0:a]
        ALI = A[0:a, a:a + b]
        ALR = A[0:a, a + b:a + b + c]
        ALV = A[0:a, a + b + c:a + b + c + d]

        AIL = A[a:a + b, 0:a]
        AII = A[a:a + b, a:a + b]
        AIR = A[a:a + b, a + b:a + b + c]
        AIV = A[a:a + b, a + b + c:a + b + c + d]

        ARL = A[a + b:a + b + c, 0:a]
        ARI = A[a + b:a + b + c, a:a + b]
        ARR = A[a + b:a + b + c, a + b:a + b + c]
        ARV = A[a + b:a + b + c, a + b + c:a + b + c + d]

        AVL = A[a + b + c:a + b + c + d, 0:a]
        AVI = A[a + b + c:a + b + c + d, a:a + b]
        AVR = A[a + b + c:a + b + c + d, a + b:a + b + c]
        AVV = A[a + b + c:a + b + c + d, a + b + c:a + b + c + d]

        A11 = AII
        A21 = torch.vstack((ALI, ARI, AVI))
        A12 = torch.hstack((AIL, AIR, AIV))
        H1 = torch.hstack((ALL, ALR, ALV))
        # 水平拼接 ALR, ARR, ARV
        H2 = torch.hstack((ARL, ARR, ARV))
        # 水平拼接 ALL, ARL, AVL
        H3 = torch.hstack((AVL, AVR, AVV))
        # 垂直拼接 H3, H2, H1
        A22 = torch.vstack((H1, H2, H3))
        mat = torch.linalg.inv(A11)
        B_matrix = A22 - torch.matmul(torch.matmul(A21, mat), A12)

    else:
        ALL = A[0:a, 0:a]
        ALI = A[0:a, a:a + b]
        ALR = A[0:a, a + b:a + b + c]

        AIL = A[a:a + b, 0:a]
        AII = A[a:a + b, a:a + b]
        AIR = A[a:a + b, a + b:a + b + c]

        ARL = A[a + b:a + b + c, 0:a]
        ARI = A[a + b:a + b + c, a:a + b]
        ARR = A[a + b:a + b + c, a + b:a + b + c]

        A11 = AII
        A21 = torch.vstack((ALI, ARI))
        A12 = torch.hstack((AIL, AIR))
        H1 = torch.hstack((ALL, ALR))
        H2 = torch.hstack((ARL, ARR))
        A22 = torch.vstack((H1, H2))

        mat= torch.linalg.inv(A11)


        # test1 = torch.matmul(A21, mat)
        # test2 = torch.matmul(torch.matmul(A21, mat), A12)
        B_matrix = A22 - torch.matmul(torch.matmul(A21, mat), A12)  # Compute the Schur complement B_matrix
    return B_matrix