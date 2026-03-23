import torch
from Calculate_ATR_Thickness import replace_material_with_nk_simple, calculate_batch_rta

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ThicknessDEOptimizer:
    def __init__(self, material_tensor, start_wl, end_wl, material_seq,
                 num_layers=6, pop_size=200, max_generations=100,
                 crossover_rate=0.7, mutation_factor=0.8,
                 min_thickness=0.0, max_thickness=1):
        """
        厚度序列差分进化优化器（移植自 DifferentialEvolutionStrategy 的核心算法）
        Args:
            material_tensor: 完整材料光学常数张量 [num_materials, 1501, 2]
            start_wl: 起始波长
            end_wl: 结束波长
            material_seq: 优化得到的材料序列（长度为 num_layers，不含填充）
            num_layers: 有效层数
            pop_size: 种群大小（固定）
            max_generations: 最大迭代次数
            crossover_rate: 交叉概率
            mutation_factor: 变异因子
            min_thickness: 厚度最小值
            max_thickness: 厚度最大值
        """
        self.material_tensor = material_tensor.to(device)
        self.start_wl = start_wl
        self.end_wl = end_wl
        self.material_seq = material_seq.to(device).unsqueeze(0)  # [1, num_layers]
        self.num_layers = num_layers
        self.min_thickness = min_thickness
        self.max_thickness = max_thickness

        # DE参数
        self.pop_size = pop_size
        self.max_generations = max_generations
        self.crossover_rate = crossover_rate
        self.mutation_factor = mutation_factor

        # 种群管理
        self.population = None
        self.fitness = None
        self.best_fitness_history = []
        self.best_individual_history = []

        # 初始化种群
        self.init_population()

    def init_population(self):
        """初始化厚度种群 [pop_size, num_layers]"""
        population = torch.rand(self.pop_size, self.num_layers, device=device)
        population = population * (self.max_thickness - self.min_thickness) + self.min_thickness
        self.population = population
        self.fitness = self.evaluate_population(population)

    def evaluate_population(self, population):
        """
        批量评估种群适应度
        population: [pop_size, num_layers]
        returns: [pop_size] 适应度值
        """

        wavelengths = [self.start_wl, self.end_wl]
        wavelengths_calc, materials_nk, thicknesses = replace_material_with_nk_simple(
            wavelengths, self.material_seq, population.unsqueeze(0), self.material_tensor
        )

        R, T, A = calculate_batch_rta(wavelengths_calc, materials_nk, thicknesses)

        mid_idx = R.shape[-1] // 2

        # 反射率最小计算适应度
        # avg = R.mean(dim=-1)  # [pop_size]
        # M = R.max(dim=-1).values  # [pop_size]
        # mid = R[..., mid_idx]  # [pop_size]
        # fitness = torch.abs(1-(avg + M + mid) / 3)

        # 透射率最大计算适应度
        avg = T.mean(dim=-1)  # [pop_size]
        M = T.min(dim=-1).values  # [pop_size]
        mid = T[..., mid_idx]  # [pop_size]
        fitness = (avg + M + mid) / 3

        # # 吸收率最大计算适应度
        # avg = A.mean(dim=-1)  # [pop_size]
        # M = A.min(dim=-1).values  # [pop_size]
        # mid = A[..., mid_idx]  # [pop_size]
        # fitness = (avg + M + mid) / 3

        return fitness.squeeze(0)

    def vectorized_replace(self, new_population, new_fitness, population, fitness):
        """
        合并新旧种群，排序后保留最优的 pop_size 个个体
        """
        Disturbance_pop_size = 500
        Disturbance_population = torch.rand(Disturbance_pop_size, self.num_layers, device=device)
        Disturbance_population = Disturbance_population * (self.max_thickness - self.min_thickness) + self.min_thickness
        Disturbance_fitness = self.evaluate_population(population)

        all_population = torch.cat([population, new_population, Disturbance_population], dim=0)  # [2*pop_size, num_layers]
        all_fitness = torch.cat([fitness, new_fitness, Disturbance_fitness], dim=0)           # [2*pop_size]

        # 按适应度降序排序
        sorted_fitness, sorted_indices = torch.sort(all_fitness, descending=True)
        sorted_population = all_population[sorted_indices]

        # 保留前 pop_size 个
        best_fitness = sorted_fitness[:self.pop_size]
        best_population = sorted_population[:self.pop_size]

        return best_population, best_fitness

    def differential_mutation(self):
        """
        差分变异（移植自 DifferentialEvolutionStrategy.differential_mutation）
        返回供体种群 [pop_size, num_layers]
        """
        pop_size = self.pop_size

        # 为每个个体选择三个不同的随机索引
        indices = torch.randint(0, pop_size - 1, (pop_size, 3), device=device)
        positions = torch.arange(pop_size, device=device).unsqueeze(1)
        indices = torch.where(indices >= positions, indices + 1, indices)
        indices = indices % pop_size

        r1, r2, r3 = indices[:, 0], indices[:, 1], indices[:, 2]

        # 供体向量 = x_r1 + mutation_factor * (x_r2 - x_r3)
        donor = self.population[r1] + self.mutation_factor * (self.population[r2] - self.population[r3])

        # 边界约束
        donor = torch.clamp(donor, self.min_thickness, self.max_thickness)

        return donor

    def crossover(self, donor):
        """
        二项式交叉（移植自 DifferentialEvolutionStrategy 的交叉部分）
        返回试验种群 [pop_size, num_layers]
        """
        pop_size, num_layers = self.pop_size, self.num_layers

        # 生成交叉掩码
        cross_mask = torch.rand(pop_size, num_layers, device=device) < self.crossover_rate

        # 确保至少有一个维度来自 donor
        j_rand = torch.randint(0, num_layers, (pop_size,), device=device)
        row_indices = torch.arange(pop_size, device=device)
        cross_mask[row_indices, j_rand] = True

        # 生成试验种群
        trial = torch.where(cross_mask, donor, self.population)

        return trial

    def merge_and_select(self):
        """一次迭代：变异、交叉、评估、合并选择"""
        # 变异
        donor = self.differential_mutation()
        # 交叉
        trial = self.crossover(donor)
        # 评估试验种群
        trial_fitness = self.evaluate_population(trial)

        # 合并选择（使用 vectorized_replace）
        self.population, self.fitness = self.vectorized_replace(
            trial, trial_fitness,
            self.population, self.fitness
        )

        # 记录最优
        best_idx = torch.argmax(self.fitness)
        best_fitness = self.fitness[best_idx].item()
        best_individual = self.population[best_idx].clone()
        self.best_fitness_history.append(best_fitness)
        self.best_individual_history.append(best_individual)

    def optimize(self):
        """执行优化主循环"""
        # print("Starting thickness optimization with DE (ported from DifferentialEvolutionStrategy)...")

        for gen in range(self.max_generations):
            self.merge_and_select()

            # if (gen + 1) % 10 == 0:
            #     print(f"Thickness Gen {gen+1}: Best fitness = {self.best_fitness_history[-1]:.6f}")

        # 返回最优个体和最优适应度
        best_idx = torch.argmax(self.fitness)
        best_individual = self.population[best_idx].clone()
        best_fitness = self.fitness[best_idx].item()
        return best_individual, best_fitness