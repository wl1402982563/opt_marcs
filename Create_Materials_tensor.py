import pandas as pd
import numpy as np
import torch
import os
from scipy.interpolate import interp1d
import pickle


def read_material_data(material_name, base_directory):
    file_path = os.path.join(base_directory, f"{material_name}.xlsx")

    try:
        df = pd.read_excel(file_path)
        # 假设数据格式为三列：波长(L), n, k
        wavelengths = df.iloc[:, 0].values  # 第一列为波长
        n_values = df.iloc[:, 1].values  # 第二列为n值
        k_values = df.iloc[:, 2].values  # 第三列为k值

        return wavelengths, n_values, k_values
    except Exception as e:
        print(f"读取材料 {material_name} 数据时出错: {e}")
        return None, None, None


def interpolate_material_data(wavelengths, n_values, k_values, target_wavelengths):
    # 创建插值函数
    n_interp = interp1d(wavelengths, n_values, kind='linear',
                        bounds_error=False, fill_value='extrapolate')
    k_interp = interp1d(wavelengths, k_values, kind='linear',
                        bounds_error=False, fill_value='extrapolate')

    # 插值到目标波长
    n_interpolated = n_interp(target_wavelengths)
    k_interpolated = k_interp(target_wavelengths)

    return n_interpolated, k_interpolated


def create_material_tensor(base_directory, kinds_materials, wavelength_start=0,
                           wavelength_end=15.0, wavelength_step=0.01):
    print("创建材料属性...")

    # 生成目标波长数组
    num_wavelengths = int((wavelength_end - wavelength_start) / wavelength_step) + 1
    target_wavelengths = np.linspace(wavelength_start, wavelength_end, num_wavelengths)
    print(f"波长范围: {wavelength_start}-{wavelength_end} μm, 步长: {wavelength_step} μm")
    print(f"波长点数: {num_wavelengths}")

    # 初始化材料张量
    tensor_data = torch.zeros(len(kinds_materials), num_wavelengths, 2, dtype=torch.float32)

    # 为每种材料处理数据
    for material_idx, material_name in enumerate(kinds_materials):
        # print(f"处理材料: {material_name} (索引: {material_idx})")

        # 读取原始数据
        wavelengths, n_values, k_values = read_material_data(material_name, base_directory)

        if wavelengths is not None:
            # 插值到目标波长
            n_interpolated, k_interpolated = interpolate_material_data(
                wavelengths, n_values, k_values, target_wavelengths
            )

            # 填充到张量中
            tensor_data[material_idx, :, 0] = torch.tensor(n_interpolated, dtype=torch.float32)
            tensor_data[material_idx, :, 1] = torch.tensor(k_interpolated, dtype=torch.float32)
        else:
            print(f"警告: 材料 {material_name} 数据读取失败，使用零填充")

    print(f"材料属性创建完成，形状: {tensor_data.shape}")
    return tensor_data


def save_material_tensor(tensor_data, output_folder, file_name):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # 保存张量
    tensor_file = os.path.join(output_folder, file_name)
    torch.save(tensor_data, tensor_file)
    print(f"材料张量已保存到: {tensor_file}")


# ------------------------- 主函数 -------------------------
def CM_main(nk_directory, kinds_materials, pkl_name):
    # 创建材料张量
    tensor_materials = create_material_tensor(
        base_directory=nk_directory,
        kinds_materials=kinds_materials,
        wavelength_start=0,
        wavelength_end=15.0,
        wavelength_step=0.01
    )
    n_means = torch.mean(tensor_materials[:, :, 0], dim=1)  # 形状: [14]

    # 获取排序索引（从小到大）
    sorted_indices = torch.argsort(n_means)

    # 按照排序索引重新排列整个张量
    tensor_materials_ = tensor_materials[sorted_indices]

    tensor_materials_ = torch.clamp(tensor_materials_, min=0)

    # 按照排序索引重新排列材料名称
    sorted_material_names = tuple(kinds_materials[i] for i in sorted_indices.tolist())

    # 保存到文件
    tensor_path = os.path.join('material_tensor', pkl_name)
    with open(tensor_path, 'wb') as f:
        pickle.dump(sorted_material_names, f)

    # 打印张量信息
    # print(f"\n最终材料张量信息:")
    # print(f"形状: {tensor_materials.shape}")
    # print(f"数据类型: {tensor_materials.dtype}")
    # print(f"设备: {tensor_materials.device}")

    # 打印部分材料的数据范围

    # print(f"\n 初始各材料n值范围:")
    # for idx, material in enumerate(kinds_materials):
    #     n_values = tensor_materials[idx, :, 0]
    #     print(f"  {material}: {n_values.min():.3f} - {n_values.max():.3f}")
    #
    print(f"\n 排序后各材料n值范围:")
    for idx, material in enumerate(sorted_material_names):
        n_values = tensor_materials_[idx, :, 0]
        print(f"  {material}: {n_values.min():.3f} - {n_values.max():.3f}")

    return tensor_materials_


if __name__ == "__main__":
    nk_directory = "G:\\Good_Good_Study\\Python_wl\\MARCs\\MARCs_GRU+Self-Attention\\材料库"
    output_folder = "material_tensor"

    # 定义所有材料列表
    kinds_materials = ("MgF2", "GaSb", "ZnSe", "ZnS", 'SiO2', "Al2O3", "InAs", "GaAs",
                       "Ta2O5", 'Si3N4', "TiO2", "ZrO2", "Glass")
    new_materials = ("CaF2", "GaN", "Fe2O3", "Si", "Ge", "BaF2", "InSb", "Kbr", "PbS", "PbSe2")

    percent_to_materials = {
        10: ("CaF2", "MgF2", "ZrO2", "ZnSe", "ZnS", 'SiO2', "Al2O3", "InAs", "GaAs", "Ta2O5"),
        20: ("CaF2", "GaN", "MgF2", "ZrO2", "ZnSe", "ZnS", 'SiO2', "Al2O3", "InAs", "GaAs"),
        30: ("CaF2", "GaN", "Fe2O3", "MgF2", "ZrO2", "ZnSe", "ZnS", 'SiO2', "Al2O3", "InAs"),
        40: ("CaF2", "GaN", "Fe2O3", "Si", "MgF2", "ZrO2", "ZnSe", "ZnS", 'SiO2', "Al2O3"),
        50: ("CaF2", "GaN", "Fe2O3", "Si", "Ge", "MgF2", "ZnSe", "ZnS", 'SiO2', "Al2O3"),
        60: ("CaF2", "GaN", "Fe2O3", "Si", "Ge", "BaF2", "MgF2", "ZnSe", "ZnS", 'SiO2'),
        70: ("CaF2", "GaN", "Fe2O3", "Si", "Ge", "BaF2", "InSb", "MgF2", "ZnSe", "ZnS"),
        80: ("CaF2", "GaN", "Fe2O3", "Si", "Ge", "BaF2", "InSb", "Kbr", "MgF2", "ZnSe"),
        90: ("CaF2", "GaN", "Fe2O3", "Si", "Ge", "BaF2", "InSb", "Kbr", "PbS", "MgF2"),
        100: ("CaF2", "GaN", "Fe2O3", "Si", "Ge", "BaF2", "InSb", "Kbr", "PbS", "PbSe2")
    }

    for per in percent_to_materials:
        tensor_name = percent_to_materials[per]
        sorted_name = f'sorted_material_names_{per}percent.pkl'
        material_to_index = {material: idx for idx, material in enumerate(tensor_name)}
        material_tensor = CM_main(nk_directory, tensor_name, sorted_name)
        save_material_tensor(material_tensor, output_folder, file_name=f"new_materials_{per}percent.pt")
