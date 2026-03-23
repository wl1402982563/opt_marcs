import torch
import os
import time
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# device = torch.device("cpu")
# ============================================数据加载及处理============================================
def load_tensor_data(tensor_path):
    if not os.path.exists(tensor_path):
        raise FileNotFoundError(f"张量文件不存在: {tensor_path}")

    tensor_data = torch.load(tensor_path, weights_only=True)
    print(f"数据加载完成，形状: {tensor_data.shape}")

    return tensor_data


def replace_material_with_nk_simple(wavelengths, material_seq, thickness_seq, materials_tensor):
    material_seq = to_torch_double(material_seq)
    wavelengths = to_torch_double(wavelengths)

    lambda0, lambda1 = wavelengths[0].item(), wavelengths[1].item()  # [batch_size] 波长值
    material_seq = torch.round(material_seq).long().to(device)

    wavelength_indices0 = torch.arange(
        lambda0,
        lambda1,
        max(0.05, round((lambda1 - lambda0) / 70 * 100) / 100)
    )

    # 正确计算索引：索引 = (波长值 - 1) / 0.01
    wavelength_indices = (wavelength_indices0 / 0.01).long()

    # 确保索引在有效范围内 [0, 1400]
    wavelength_indices = torch.clamp(wavelength_indices, 0, materials_tensor.shape[1] - 1)

    # 处理不同维度的输入
    if material_seq.dim() == 1:  # 一维：单层材料序列
        material_seq = material_seq.unsqueeze(0).unsqueeze(-1)
    elif material_seq.dim() == 2:  # 二维：批次处理
        material_seq = material_seq
    else:
        raise ValueError(f"不支持的material_seq维度: {material_seq.dim()}")

    pop_size, num_layers = material_seq.shape[0], material_seq.shape[-1]
    num_wavelengths = len(wavelength_indices)

    material_idx = material_seq.unsqueeze(2)  # [pop_size, num_layers, 1]
    wavelength_idx = wavelength_indices.view(1, 1, -1)  # [1, 1, num_wavelengths]

    # 扩展索引形状以便索引
    material_idx_expanded = material_idx.expand(pop_size, num_layers,
                                                num_wavelengths)  # [pop_size, num_layers, num_wavelengths]
    wavelength_idx_expanded = wavelength_idx.expand(pop_size, num_layers,
                                                    num_wavelengths)  # [pop_size, num_layers, num_wavelengths]

    # 索引 material_tensor
    material_idx_expanded = material_idx_expanded.to(device)
    wavelength_idx_expanded = wavelength_idx_expanded.to(device)
    materials_tensor = materials_tensor.to(device)

    materials_nk = materials_tensor[material_idx_expanded, wavelength_idx_expanded, :]
    # [pop_size, num_layers, num_wavelengths, 2]
    n = materials_nk[:, :, :, 0]
    k = materials_nk[:, :, :, 1]
    complex_n = n - 1j * k

    return wavelength_indices0.to(device), complex_n.to(device), thickness_seq.to(device)


def calculate_batch_rta(wavelength_indices0, materials_nk, thickness_seq):
    """
    计算多层薄膜的光谱特性
    参数:
        materials_nk: [batch_size, film_layers, num_length]
        thickness_seq: [batch_size, num_thickness_combinations, film_layers]
        wavelength_indices0: [num_length]
    """
    batch_size = materials_nk.shape[0]
    film_layers = materials_nk.shape[1]
    num_length = materials_nk.shape[2]
    num_thickness_combinations = thickness_seq.shape[1]

    materials_nk_expanded = materials_nk.unsqueeze(1).expand(
        batch_size, num_thickness_combinations, film_layers, num_length
    )
    thickness_seq_expanded = thickness_seq.unsqueeze(-1).expand(
        batch_size, num_thickness_combinations, film_layers, num_length
    )
    wavelength_expanded = wavelength_indices0.view(1, 1, 1, -1).expand(
        batch_size, num_thickness_combinations, film_layers, num_length
    )

    n0 = torch.ones([batch_size, num_thickness_combinations, num_length],
                    dtype=torch.complex64, device=device)
    M_total = torch.eye(2, dtype=torch.complex64, device=device
                        ).unsqueeze(0).unsqueeze(0).unsqueeze(0).expand(
        batch_size, num_thickness_combinations, num_length, 2, 2
    )
    theta = torch.zeros([batch_size, num_thickness_combinations, num_length],
                        dtype=torch.complex64, device=device)
    last_complex_n = n0

    eps = 1e-12  # 防止除零的小量

    for layer_idx in range(film_layers - 1):
        layer_thickness = thickness_seq_expanded[:, :, layer_idx, :]
        layer_complex_n = materials_nk_expanded[:, :, layer_idx, :]

        # 安全处理：避免除零
        layer_complex_n_safe = layer_complex_n + eps

        # 计算折射角相关量
        sin_theta = torch.sin(theta)
        ratio = last_complex_n * sin_theta / layer_complex_n_safe

        # 限制 ratio 的模长，防止 arcsin 溢出
        ratio_abs = torch.abs(ratio)
        max_ratio = 1e5
        ratio = torch.where(ratio_abs > max_ratio,
                            ratio / ratio_abs * max_ratio,
                            ratio)

        # 计算新 theta，并替换 NaN/Inf
        new_theta = torch.arcsin(ratio)
        theta = torch.where(torch.isnan(new_theta) | torch.isinf(new_theta),
                            theta,  # 保留原角度（或可替换为 0）
                            new_theta)

        # 相位厚度
        delta = 2 * torch.pi * layer_complex_n * layer_thickness * torch.cos(theta) / wavelength_expanded[:, :,
                                                                                      layer_idx, :]

        # 单层传输矩阵
        cos_delta = torch.cos(delta)
        sin_delta = torch.sin(delta)
        M11 = cos_delta
        M12 = 1j * sin_delta / layer_complex_n_safe  # 此处已安全处理
        M21 = 1j * layer_complex_n * sin_delta
        M22 = cos_delta

        M_layer = torch.stack([
            torch.stack([M11, M12], dim=-1),
            torch.stack([M21, M22], dim=-1)
        ], dim=-2)

        M_total = torch.matmul(M_total, M_layer)
        last_complex_n = layer_complex_n

    # 提取矩阵元素
    M11 = M_total[..., 0, 0]
    M12 = M_total[..., 0, 1]
    M21 = M_total[..., 1, 0]
    M22 = M_total[..., 1, 1]

    # 计算反射系数
    B = M11 + M12 * materials_nk_expanded[..., -1, :]
    C = M21 + M22 * materials_nk_expanded[..., -1, :]

    b1, b2, c1, c2 = B.real, B.imag, C.real, C.imag
    y = (c1 + 1j * c2) / (b1 + 1j * b2 + eps)  # 分母加 eps
    r = (n0 - y) / (n0 + y + eps)

    # 计算透过率系数 fai，保护分母实部
    denom = (b1 + 1j * b2) * (c1 - 1j * c2)
    denom_real = denom.real
    denom_real = torch.where(torch.abs(denom_real) < eps, eps, denom_real)
    fai = materials_nk_expanded[..., -1, :].real / denom_real

    # 反射率和透过率
    R = r.real ** 2 + r.imag ** 2
    T = (1 - R) * fai
    A = 1 - R - T

    return R, T, A


def to_torch_double(data):
    if isinstance(data, torch.Tensor):
        return data.double().to(device)
    elif isinstance(data, (list, tuple, np.ndarray)):
        data = np.array(data, dtype=np.float16)
        tensor = torch.from_numpy(data)
    elif isinstance(data, (int, float)):
        tensor = torch.tensor([data], dtype=torch.float16)
    else:
        raise TypeError(f"不支持的数据类型: {type(data)}")
    return tensor.to(device)


if __name__ == "__main__":
    start_time = time.time()
    config = {
        'state_dim': 64,
        'start_wavelength': 3,
        'end_wavelength': 5,
        'num_layers': 4,
        'substrate_idx': 7,
        'global_lr': 0.001,
        'strategy_lr': 0.001,
        'min_thickness': 0.00,
        'max_thickness': 1.0
    }
    material_tensor = load_tensor_data('material_tensor/material_tensor.pt')
    wavelengths = [config['start_wavelength'], config['end_wavelength']]
    substrate = config['substrate_idx']
    num_layers = config['num_layers']
    # material_seq = torch.randint(0, material_tensor.shape[0], (pop_size, num_layers))
    material_seq = torch.tensor([0, 0, 0, 5]).unsqueeze(0)
    thickness_seq = torch.rand(material_seq.shape[0], 300, num_layers)
    print("material_seq 形状", material_seq.shape)
    print("thickness_seq 形状", thickness_seq.shape)
    wavelengths_calc, materials_nk, thicknesses = replace_material_with_nk_simple(
        wavelengths, material_seq, thickness_seq, material_tensor
    )

    R, T, A = calculate_batch_rta(wavelengths_calc, materials_nk, thicknesses)
    print("R 形状", R.shape)
    print(f"计算耗时{time.time() - start_time}")
