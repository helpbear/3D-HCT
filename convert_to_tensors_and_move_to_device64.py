import torch

def convert_to_tensors_and_move_to_device64(K, E, Xl, Xr, Xi, Xv, device):
    K_tensor = torch.tensor(K, dtype=torch.complex128).to(device)
    E_tensor = torch.tensor(E, dtype=torch.complex128).to(device)
    Xl_tensor = torch.tensor(Xl).to(device)
    Xr_tensor = torch.tensor(Xr).to(device)
    Xi_tensor = torch.tensor(Xi).to(device)
    Xv_tensor = torch.tensor(Xv).to(device)

    return K_tensor, E_tensor, Xl_tensor, Xr_tensor, Xi_tensor, Xv_tensor