import numpy as np
import torch

def KE_sort(K1, E1, Xl, Xr, Xi, Xv):
    K = np.array(K1)
    E = np.array(E1)
    Xl -= 1
    Xr -= 1
    Xi -= 1
    Xi = Xi.astype(int)
    if np.all(Xv == 0):
        Xv -=1
        KLL = K[Xl[:, None], Xl][:, :, 0]
        KLI = K[Xl[:, None], Xi][:, :, 0]
        KLR = K[Xl[:, None], Xr][:, :, 0]
        KIL = K[Xi[:, None], Xl][:, :, 0]
        KII = K[Xi[:, None], Xi][:, :, 0]
        KIR = K[Xi[:, None], Xr][:, :, 0]
        KRL = K[Xr[:, None], Xl][:, :, 0]
        KRI = K[Xr[:, None], Xi][:, :, 0]
        KRR = K[Xr[:, None], Xr][:, :, 0]

        ELL = E[Xl[:, None], Xl][:, :, 0]
        ELI = E[Xl[:, None], Xi][:, :, 0]
        ELR = E[Xl[:, None], Xr][:, :, 0]
        EIL = E[Xi[:, None], Xl][:, :, 0]
        EII = E[Xi[:, None], Xi][:, :, 0]
        EIR = E[Xi[:, None], Xr][:, :, 0]
        ERL = E[Xr[:, None], Xl][:, :, 0]
        ERI = E[Xr[:, None], Xi][:, :, 0]
        ERR = E[Xr[:, None], Xr][:, :, 0]

        IDT_K = np.block([[KLL, KLI, KLR],
                          [KIL, KII, KIR],
                          [KRL, KRI, KRR]])

        IDT_E = np.block([[ELL, ELI, ELR],
                          [EIL, EII, EIR],
                          [ERL, ERI, ERR]])
    else:
        Xv -= 1
        KLL = np.squeeze(K[Xl[:, None], Xl])
        KLI = np.squeeze(K[Xl[:, None], Xi])
        KLR = np.squeeze(K[Xl[:, None], Xr])
        KLV = np.squeeze(K[Xl[:, None], Xv])
        KIL = np.squeeze(K[Xi[:, None], Xl])
        KII = np.squeeze(K[Xi[:, None], Xi])
        KIR = np.squeeze(K[Xi[:, None], Xr])
        KIV = np.squeeze(K[Xi[:, None], Xv])
        KRL = np.squeeze(K[Xr[:, None], Xl])
        KRI = np.squeeze(K[Xr[:, None], Xi])
        KRR = np.squeeze(K[Xr[:, None], Xr])
        KRV = np.squeeze(K[Xr[:, None], Xv])
        KVL = np.squeeze(K[Xv[:, None], Xl])
        KVI = np.squeeze(K[Xv[:, None], Xi])
        KVR = np.squeeze(K[Xv[:, None], Xr])
        KVV = np.squeeze(K[Xv[:, None], Xv])

        ELL = np.squeeze(E[Xl[:, None], Xl])
        ELI = np.squeeze(E[Xl[:, None], Xi])
        ELR = np.squeeze(E[Xl[:, None], Xr])
        ELV = np.squeeze(E[Xl[:, None], Xv])
        EIL = np.squeeze(E[Xi[:, None], Xl])
        EII = np.squeeze(E[Xi[:, None], Xi])
        EIR = np.squeeze(E[Xi[:, None], Xr])
        EIV = np.squeeze(E[Xi[:, None], Xv])
        ERL = np.squeeze(E[Xr[:, None], Xl])
        ERI = np.squeeze(E[Xr[:, None], Xi])
        ERR = np.squeeze(E[Xr[:, None], Xr])
        ERV = np.squeeze(E[Xr[:, None], Xv])
        EVL = np.squeeze(E[Xv[:, None], Xl])
        EVI = np.squeeze(E[Xv[:, None], Xi])
        EVR = np.squeeze(E[Xv[:, None], Xr])
        EVV = np.squeeze(E[Xv[:, None], Xv])

        IDT_K = np.block([[KLL, KLI, KLR, KLV],
                          [KIL, KII, KIR, KIV],
                          [KRL, KRI, KRR, KRV],
                          [KVL, KVI, KVR, KVV]])
        IDT_E = np.block([[ELL, ELI, ELR, ELV],
                          [EIL, EII, EIR, EIV],
                          [ERL, ERI, ERR, ERV],
                          [EVL, EVI, EVR, EVV]])

    return IDT_K,IDT_E