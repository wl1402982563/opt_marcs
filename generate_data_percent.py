import torch
import os
from Multi_Strategy_Thickness_batch import main_T
import pandas as pd
import time
import gc
import glob
import random

start_time = time.time()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

gc.collect()
torch.cuda.empty_cache()


def load_tensor_data(tensor_path):
    if not os.path.exists(tensor_path):
        raise FileNotFoundError(f"材料张量文件不存在: {tensor_path}")
    tensor_data = torch.load(tensor_path, weights_only=True)
    print(f"加载materials_tensor-->{tensor_data.shape}")
    return tensor_data


class MaterialStrategy:
    def __init__(self, config, materials_tensor):
        self.materials_tensor = materials_tensor
        self.num_materials = materials_tensor.shape[0]
        self.config = config

    def generate_M_sequence(self, num_data, num_layers, substrate_idx):
        candidate_values = torch.tensor([i for i in range(self.num_materials) if i != substrate_idx])
        indices = torch.randint(0, len(candidate_values), (num_data, num_layers))
        random_tensor = candidate_values[indices]
        return random_tensor.to(device)

    def forward(self, num_data, num_layer, max_layers, PAD_VALUE):
        num_layers = num_layer + 1
        optional_materials = torch.tensor([i for i in range(self.num_materials)])

        random_idx = torch.randperm(int(self.num_materials / 3))

        selected = optional_materials[random_idx]
        random_seq = torch.zeros(num_layers).unsqueeze(dim=0).to(device)

        for sub_idx in selected:
            random_tensor = self.generate_M_sequence(num_data, num_layers, sub_idx)
            random_seq = torch.cat([random_seq, random_tensor], dim=0)
        mat_seq = random_seq[1:, :]

        min_bandwidth = 0.1
        max_bandwidth = 10
        bandwidth = min_bandwidth + (max_bandwidth - min_bandwidth) * torch.rand(1).item()

        max_start = self.config['end_wavelength'] - bandwidth
        start = self.config['start_wavelength'] + (max_start - self.config['start_wavelength']) * torch.rand(1).item()
        end = start + bandwidth
        start = round(start, 2)
        end = round(end, 2)

        config_in = {
            'state_dim': 64,
            'start_wavelength': start,
            'end_wavelength': end,
            'num_layers': num_layers,
            'num_materials': materials_tensor.shape[0],
            'global_lr': 0.001,
            'strategy_lr': 0.001,
            'min_thickness': 0.00,
            'max_thickness': 1.0

        }
        thickness_seq, fitness = main_T(config_in, materials_tensor, mat_seq, max_generations=100, min_Stable=15)

        pad_mat = max_layers - num_layer
        thickness_seq = thickness_seq.to(device)
        batch_size = mat_seq.shape[0]
        if pad_mat > 0:
            pad_tensor = torch.full((batch_size, pad_mat), PAD_VALUE,
                                    dtype=mat_seq.dtype, device=device)
            mat_padded = torch.cat([mat_seq, pad_tensor], dim=1)  # (batch, max_layers)

            thick_padded = torch.cat([thickness_seq, pad_tensor], dim=1)  # (batch, max_layers)
        else:
            mat_padded = mat_seq
            thick_padded = thickness_seq

        start = torch.full([mat_seq.shape[0], 1], start, dtype=torch.float32).to(device)
        end = torch.full([mat_seq.shape[0], 1], end, dtype=torch.float32).to(device)
        all_data = torch.cat([start, end, mat_padded, thick_padded, fitness.unsqueeze(-1)],
                             dim=-1)
        print(f"\n已生成{len(all_data)}个{num_layer}层材料序列")
        return all_data


def save_material_tensor(tensor_data, output_folder, file_name):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # 保存张量
    tensor_file = os.path.join(output_folder, file_name)
    torch.save(tensor_data, tensor_file)
    # print(f"材料张量已保存到: {tensor_file}")


tensor_path = os.path.join('material_tensor', 'material_tensor.pt')
materials_tensor = load_tensor_data(tensor_path).to(device)
config = {
    'state_dim': 64,
    'start_wavelength': 0.5,
    'end_wavelength': 14,
    'num_materials': materials_tensor.shape[0],
    'global_lr': 0.001,
    'strategy_lr': 0.001,
    'min_thickness': 0.00,
    'max_thickness': 1.0

}

# ==================== 新增：对不同比例新材料生成验证数据 ====================
# 定义百分比列表（根据实际文件命名调整，例如 10,20,...,100）
percent_list = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]

# 目标样本数（每种百分比生成 200 个样本）
target_samples = 200
num_layers_list = [2, 3, 5, 6, 7, 8, 10, 11, 12, 13]
max_layers = max(num_layers_list)
PAD_VALUE = 2097

# 创建保存目录
output_base_dir = 'train_data_percent'
if not os.path.exists(output_base_dir):
    os.makedirs(output_base_dir)

for percent in percent_list:
    print(f"\n========== 开始处理 {percent}% 新材料 ==========")
    mat_file = f'new_materials_{percent}percent.pt'
    tensor_path = os.path.join('material_tensor', mat_file)
    if not os.path.exists(tensor_path):
        print(f"警告：文件 {tensor_path} 不存在，跳过")
        continue
    else:
        print(f"已加载文件 {tensor_path}")

    # 加载当前百分比的材料张量
    new_mat_tensor = load_tensor_data(tensor_path).to(device)
    print(f"材料张量形状: {new_mat_tensor.shape}")

    # 计算每层需要生成的样本数（向上取整，确保总样本数 >= target_samples）
    samples_per_layer = 5

    all_data_list = []  # 收集当前百分比所有层的 CPU 数据
    for num_layer in num_layers_list:
        time1 = time.time()
        # 生成该层的数据
        strategy = MaterialStrategy(config, new_mat_tensor)
        all_data = strategy.forward(samples_per_layer, num_layer, max_layers, PAD_VALUE)
        all_data_cpu = all_data.cpu()
        all_data_list.append(all_data_cpu)

        # 清理 GPU 显存
        del all_data
        gc.collect()
        torch.cuda.empty_cache()

        elapsed = time.time() - time1
        print(f"    {percent}% - {num_layer}层 生成完成，耗时 {elapsed:.2f}秒")

    # 合并所有层的数据
    combined = torch.cat(all_data_list, dim=0)  # (总样本数, 特征维度)
    print(f"    {percent}% 总样本数: {combined.shape[0]}")

    # 保存最终数据
    save_filename = f'train_data_{percent}percent.pt'
    save_path = os.path.join(output_base_dir, save_filename)
    torch.save(combined, save_path)
    print(f"    {percent}% 数据已保存到 {save_path}, 形状: {combined.shape}")

print("\n所有百分比数据处理完成。")
