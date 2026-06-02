import numpy as np
from scipy.special import erfinv

# ========== 黑白风格配置 ==========
PLOT_STYLE = {
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.edgecolor': 'black',
    'axes.labelcolor': 'black',
    'xtick.color': 'black',
    'ytick.color': 'black',
    'text.color': 'black',
    'legend.facecolor': 'white',
    'legend.edgecolor': 'black',
    'savefig.facecolor': 'white',
    'font.size': 11,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
}

# 模型名称映射
MODEL_LABELS = {
    'free_space': '自由空间',
    'probabilistic': '概率信道 (LoS/NLoS)',
    'rician': '莱斯 (简化)',
    'rician_fading': '莱斯衰落 (随机)',
    'nakagami_fading': 'Nakagami-m 衰落',
    'height_dependent': '高度依赖 (GBS-UAV)',
    'angle_dependent': '角度依赖 (仰角θ)',
    'prob_los_angle': '概率LoS (角度)',
    'shadowing': '阴影衰落 (正弦波叠加)',
    'gaussian_shadow': '高斯阴影',
    '3gpp_uma': '3GPP 混合信道 (UMa)',
}

ENV_LABELS = {'open': '空旷', 'suburban': '郊区', 'urban': '城市'}

# 场景参数 (3GPP TR 36.777)
SCENARIOS = {
    '城市密集区': {'a': 9.61, 'b': 0.16, 'eta_LoS': 1.0, 'eta_NLoS': 20},
    '郊区': {'a': 4.88, 'b': 0.43, 'eta_LoS': 1.0, 'eta_NLoS': 15},
    '乡村开阔地': {'a': 3.5, 'b': 0.8, 'eta_LoS': 1.0, 'eta_NLoS': 8},
}

# 系统默认参数
SYS_DEFAULTS = {
    'Pt': 20.0, 'Gt': 2.0, 'Gr': 2.0,
    'Bandwidth': 10.0, 'NoiseFigure': 5.0,
}

# 每个模型对应的可调参数定义
MODEL_PARAMS = {
    'free_space': [],
    'probabilistic': [
        {'name': 'eta_LoS', 'label': 'LoS附加损耗(dB)', 'type': 'float', 'value': 1.0, 'min': 0, 'max': 10, 'step': 0.5},
        {'name': 'eta_NLoS', 'label': 'NLoS附加损耗(dB)', 'type': 'float', 'value': 20.0, 'min': 5, 'max': 40, 'step': 1},
    ],
    'rician': [
        {'name': 'K_dB', 'label': 'Rician K因子(dB)', 'type': 'float', 'value': 10.0, 'min': -10, 'max': 40, 'step': 1},
    ],
    'rician_fading': [
        {'name': 'K_dB', 'label': 'Rician K因子(dB)', 'type': 'float', 'value': 10.0, 'min': -10, 'max': 40, 'step': 1},
        {'name': 'seed', 'label': '随机种子', 'type': 'int', 'value': 123, 'min': 0, 'max': 9999, 'step': 1},
    ],
    'nakagami_fading': [
        {'name': 'm', 'label': 'Nakagami m参数', 'type': 'float', 'value': 2.0, 'min': 0.5, 'max': 20, 'step': 0.5},
        {'name': 'seed', 'label': '随机种子', 'type': 'int', 'value': 456, 'min': 0, 'max': 9999, 'step': 1},
    ],
    'height_dependent': [
        {'name': 'p1', 'label': '路径损耗指数系数p1', 'type': 'float', 'value': 4.5, 'min': 2, 'max': 10, 'step': 0.1},
        {'name': 'p2', 'label': '高度衰减系数p2', 'type': 'float', 'value': 0.8, 'min': 0.1, 'max': 2, 'step': 0.1},
    ],
    'angle_dependent': [
        {'name': 'A', 'label': '角度系数A', 'type': 'float', 'value': -12.0, 'min': -30, 'max': 0, 'step': 0.5},
        {'name': 'B', 'label': '角度系数B', 'type': 'float', 'value': 15.0, 'min': 1, 'max': 50, 'step': 0.5},
        {'name': 'theta0', 'label': '参考仰角(度)', 'type': 'float', 'value': 10.0, 'min': 0, 'max': 90, 'step': 1},
        {'name': 'eta0', 'label': '基准附加损耗(dB)', 'type': 'float', 'value': 2.0, 'min': 0, 'max': 20, 'step': 0.5},
    ],
    'prob_los_angle': [
        {'name': 'alpha', 'label': '路径损耗指数', 'type': 'float', 'value': 2.7, 'min': 2, 'max': 6, 'step': 0.1},
        {'name': 'kappa', 'label': 'NLoS衰减系数', 'type': 'float', 'value': 0.5, 'min': 0.1, 'max': 0.9, 'step': 0.05},
        {'name': 'a_prob', 'label': 'LoS概率参数a', 'type': 'float', 'value': 9.6, 'min': 1, 'max': 50, 'step': 0.1},
        {'name': 'b_prob', 'label': 'LoS概率参数b', 'type': 'float', 'value': 0.28, 'min': 0.01, 'max': 1, 'step': 0.01},
        {'name': 'theta0_prob', 'label': 'LoS参考仰角(度)', 'type': 'float', 'value': 15.0, 'min': 0, 'max': 90, 'step': 1},
    ],
    'shadowing': [
        {'name': 'sigma_shadow', 'label': '阴影标准差(dB)', 'type': 'float', 'value': 8.0, 'min': 1, 'max': 20, 'step': 0.5},
        {'name': 'N_sin', 'label': '正弦波数量', 'type': 'int', 'value': 16, 'min': 4, 'max': 50, 'step': 1},
        {'name': 'seed', 'label': '随机种子', 'type': 'int', 'value': 42, 'min': 0, 'max': 9999, 'step': 1},
    ],
    'gaussian_shadow': [
        {'name': 'sigma_shadow', 'label': '阴影标准差(dB)', 'type': 'float', 'value': 8.0, 'min': 1, 'max': 20, 'step': 0.5},
        {'name': 'dc', 'label': '相关距离(m)', 'type': 'float', 'value': 30.0, 'min': 5, 'max': 200, 'step': 1},
        {'name': 'N_sin', 'label': '正弦波数量', 'type': 'int', 'value': 16, 'min': 4, 'max': 50, 'step': 1},
        {'name': 'seed', 'label': '随机种子', 'type': 'int', 'value': 42, 'min': 0, 'max': 9999, 'step': 1},
    ],
    '3gpp_uma': [
        {'name': 'h_BS', 'label': '基站高度(m)', 'type': 'float', 'value': 25.0, 'min': 10, 'max': 100, 'step': 1},
        {'name': 'h_UT', 'label': '终端高度(m)', 'type': 'float', 'value': 1.5, 'min': 1, 'max': 10, 'step': 0.5},
        {'name': 'sigma_SF', 'label': '阴影衰落标准差(dB)', 'type': 'float', 'value': 4.0, 'min': 0, 'max': 12, 'step': 0.5},
        {'name': 'K_factor', 'label': 'Rician K因子', 'type': 'float', 'value': 10.0, 'min': 0, 'max': 100, 'step': 0.5},
        {'name': 'seed', 'label': '随机种子', 'type': 'int', 'value': 123, 'min': 0, 'max': 9999, 'step': 1},
    ],
}

# ========== 通用计算函数 ==========
def compute_pLoS(h_uav, d_g, h_bs, scen_params):
    a, b = scen_params['a'], scen_params['b']
    theta = np.arctan2(h_uav - h_bs, d_g) * 180 / np.pi
    return 1.0 / (1.0 + a * np.exp(-b * (theta - a)))

def K_factor_dB(pLoS):
    eps = 0.001
    K_lin = pLoS / (1 - pLoS + eps)
    return 10 * np.log10(K_lin + eps) + 5

def free_space_loss(distance, freq_ghz):
    lam = 3e8 / (freq_ghz * 1e9)
    return 20 * np.log10(4 * np.pi * distance / lam)

def elevation(height, distance):
    return np.degrees(np.arctan2(height, distance))

def noise_power(B_MHz, NF_dB):
    return -174 + 10 * np.log10(B_MHz * 1e6) + NF_dB

# 伪随机数生成器
def mulberry32(seed):
    s = int(seed)
    def rand():
        nonlocal s
        s += 0x6D2B79F5
        t = (s ^ (s >> 15)) * (1 | s)
        t ^= t + (t ^ (t >> 7)) * (61 | t)
        return ((t ^ (t >> 14)) >> 0) / 4294967296
    return rand

def randn(rand_func):
    u1 = max(rand_func(), 1e-15)
    u2 = rand_func()
    return np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2)

def gamma_rand(shape, scale, rand_func):
    if shape < 1:
        u = rand_func()
        return gamma_rand(1 + shape, scale, rand_func) * u ** (1 / shape)
    d = shape - 1 / 3
    c = 1 / np.sqrt(9 * d)
    while True:
        x = randn(rand_func)
        v = (1 + c * x) ** 3
        if v <= 0:
            continue
        u = rand_func()
        if u < 1 - 0.0331 * x**4:
            return d * v * scale
        if np.log(u) < 0.5 * x**2 + d * (1 - v + np.log(v)):
            return d * v * scale
