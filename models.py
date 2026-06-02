"""
信道模型模块 - 所有模型合并在一个文件中
通过 register_model 装饰器注册
"""
import numpy as np
from utils import free_space_loss, compute_pLoS, SCENARIOS, mulberry32, randn, gamma_rand

_registered_models = {}

def register_model(name):
    """注册信道模型计算函数"""
    def decorator(func):
        _registered_models[name] = func
        return func
    return decorator

def get_model(name):
    if name not in _registered_models:
        raise ValueError(f"未找到模型: {name}。可用模型: {list(_registered_models.keys())}")
    return _registered_models[name]

def list_models():
    return list(_registered_models.keys())

# ========== 1. 自由空间模型 ==========
@register_model('free_space')
def model_free_space(height, distance, env, freq_ghz, custom_params):
    """自由空间路径损耗模型"""
    pl = free_space_loss(distance, freq_ghz)
    return {'pathloss_dB': pl, 'pLoS': 1.0, 'PL_fs': pl}

# ========== 2. 概率 LoS/NLoS 模型 (3GPP TR 36.777) ==========
@register_model('probabilistic')
def model_probabilistic(height, distance, env, freq_ghz, custom_params):
    """概率LoS/NLoS信道模型"""
    fspl = free_space_loss(distance, freq_ghz)
    scen_map = {'urban': '城市密集区', 'suburban': '郊区', 'open': '乡村开阔地'}
    scen_name = scen_map.get(env, '城市密集区')
    scen_params = SCENARIOS[scen_name]
    pLoS = compute_pLoS(height, distance, 25, scen_params)
    eta_LoS = custom_params.get('eta_LoS', scen_params['eta_LoS'])
    eta_NLoS = custom_params.get('eta_NLoS', scen_params['eta_NLoS'])
    pl = fspl + pLoS * eta_LoS + (1 - pLoS) * eta_NLoS
    return {'pathloss_dB': pl, 'pLoS': pLoS, 'PL_fs': fspl}

# ========== 3. 简化 Rician ==========
@register_model('rician')
def model_rician(height, distance, env, freq_ghz, custom_params):
    """简化Rician模型"""
    fspl = free_space_loss(distance, freq_ghz)
    pl = fspl + 2
    return {'pathloss_dB': pl, 'pLoS': 1.0, 'PL_fs': fspl}

# ========== 4. Rician 衰落 (随机) ==========
@register_model('rician_fading')
def model_rician_fading(height, distance, env, freq_ghz, custom_params):
    """Rician衰落模型"""
    fspl = free_space_loss(distance, freq_ghz)
    K_dB = custom_params.get('K_dB', 10.0)
    K = 10 ** (K_dB / 10)
    seed = custom_params.get('seed', 123)
    rand = mulberry32(seed + int(distance * 1000))
    s = np.sqrt(2 * K / (K + 1))
    sigma = np.sqrt(1 / (2 * (K + 1)))
    real = s + sigma * randn(rand)
    imag = sigma * randn(rand)
    r = np.sqrt(real**2 + imag**2)
    pl = fspl - 20 * np.log10(max(r, 1e-15))
    return {'pathloss_dB': pl, 'pLoS': 1.0, 'PL_fs': fspl}

# ========== 5. Nakagami-m 衰落 ==========
@register_model('nakagami_fading')
def model_nakagami_fading(height, distance, env, freq_ghz, custom_params):
    """Nakagami-m 衰落模型"""
    fspl = free_space_loss(distance, freq_ghz)
    m = custom_params.get('m', 2.0)
    seed = custom_params.get('seed', 456)
    rand = mulberry32(seed + int(distance * 1000) + 999)
    g = gamma_rand(m, 1 / m, rand)
    r = np.sqrt(max(g, 1e-15))
    pl = fspl - 20 * np.log10(r)
    return {'pathloss_dB': pl, 'pLoS': 1.0, 'PL_fs': fspl}

# ========== 6. 高度依赖模型 ==========
@register_model('height_dependent')
def model_height_dependent(height, distance, env, freq_ghz, custom_params):
    """高度依赖路径损耗模型"""
    p1 = custom_params.get('p1', 4.5)
    p2 = custom_params.get('p2', 0.8)
    a = max(p1 - p2 * np.log10(max(height, 1)), 2)
    lam = 3e8 / (freq_ghz * 1e9)
    ref_loss = 20 * np.log10(4 * np.pi / lam)
    pl = 10 * a * np.log10(max(distance, 1)) + ref_loss
    return {'pathloss_dB': pl, 'pLoS': 1.0, 'PL_fs': free_space_loss(distance, freq_ghz)}

# ========== 7. 角度依赖模型 ==========
@register_model('angle_dependent')
def model_angle_dependent(height, distance, env, freq_ghz, custom_params):
    """角度依赖路径损耗模型"""
    from utils import elevation
    fspl = free_space_loss(distance, freq_ghz)
    theta = elevation(height, distance)
    A = custom_params.get('A', -12.0)
    B = custom_params.get('B', 15.0)
    th0 = custom_params.get('theta0', 10.0)
    eta0 = custom_params.get('eta0', 2.0)
    delta = theta - th0
    eta = A * delta * np.exp(-delta / B) + eta0
    pl = fspl + eta
    return {'pathloss_dB': pl, 'pLoS': 1.0, 'PL_fs': fspl}

# ========== 8. 概率 LoS (角度) ==========
@register_model('prob_los_angle')
def model_prob_los_angle(height, distance, env, freq_ghz, custom_params):
    """概率LoS角度模型"""
    from utils import elevation
    theta = elevation(height, distance)
    alpha = custom_params.get('alpha', 2.7)
    kappa = custom_params.get('kappa', 0.5)
    a_prob = custom_params.get('a_prob', 9.6)
    b_prob = custom_params.get('b_prob', 0.28)
    th0_prob = custom_params.get('theta0_prob', 15.0)
    PLos = 1 / (1 + a_prob * np.exp(-b_prob * (theta - th0_prob)))
    beta0_dB = 20 * np.log10(4 * np.pi / (3e8 / (freq_ghz * 1e9)))
    pl = beta0_dB + 10 * alpha * np.log10(max(distance, 1)) - 10 * np.log10(PLos + kappa * (1 - PLos))
    return {'pathloss_dB': pl, 'pLoS': PLos, 'PL_fs': beta0_dB + 10 * alpha * np.log10(max(distance, 1))}

# ========== 9. 阴影衰落 ==========
@register_model('shadowing')
def model_shadowing(height, distance, env, freq_ghz, custom_params):
    """阴影衰落模型"""
    alpha = custom_params.get('alpha', 2.0)
    sigma = custom_params.get('sigma_shadow', 8.0)
    N = int(custom_params.get('N_sin', 16))
    seed = custom_params.get('seed', 42)
    rand = mulberry32(seed)
    v = 0
    cn = np.sqrt(2 / N)
    for n in range(N):
        sn = (n + 1) * 0.05
        phase = rand() * 2 * np.pi
        v += cn * np.cos(2 * np.pi * sn * distance + phase)
    shadow = sigma * v
    lam = 3e8 / (freq_ghz * 1e9)
    pl_fs = 10 * alpha * np.log10(max(distance, 1)) + 20 * np.log10(4 * np.pi / lam)
    pl = pl_fs + shadow
    return {'pathloss_dB': pl, 'pLoS': 1.0, 'PL_fs': pl_fs}

# ========== 10. 高斯阴影 ==========
@register_model('gaussian_shadow')
def model_gaussian_shadow(height, distance, env, freq_ghz, custom_params):
    """高斯阴影模型"""
    alpha = custom_params.get('alpha', 2.0)
    sigma = custom_params.get('sigma_shadow', 8.0)
    dc = custom_params.get('dc', 30.0)
    N = int(custom_params.get('N_sin', 16))
    seed = custom_params.get('seed', 42)
    rand = mulberry32(seed)
    v = 0
    for n in range(N):
        fn = (n + 1) * 0.5 / dc
        sn = fn
        S = sigma**2 * dc * np.sqrt(np.pi) * np.exp(-(np.pi * dc * fn)**2)
        amp = np.sqrt(2 * S * (0.5 / dc))
        phase = rand() * 2 * np.pi
        v += amp * np.cos(2 * np.pi * sn * distance + phase)
    lam = 3e8 / (freq_ghz * 1e9)
    pl_fs = 10 * alpha * np.log10(max(distance, 1)) + 20 * np.log10(4 * np.pi / lam)
    pl = pl_fs + v
    return {'pathloss_dB': pl, 'pLoS': 1.0, 'PL_fs': pl_fs}

# ========== 11. 3GPP UMa ==========
@register_model('3gpp_uma')
def model_3gpp_uma(height, distance, env, freq_ghz, custom_params):
    """3GPP UMa/RMa 混合信道模型"""
    hBS = custom_params.get('h_BS', 25.0)
    hUT = custom_params.get('h_UT', 1.5)
    sigmaSF = custom_params.get('sigma_SF', 4.0)
    Kfac = custom_params.get('K_factor', 10.0)
    seed = custom_params.get('seed', 123)
    d2D = distance
    d3D = np.sqrt(d2D**2 + (hBS - hUT)**2)
    fc = freq_ghz

    if d2D <= 18:
        PLos = 1.0
    else:
        C = ((hUT - 13) / 10)**1.5 if hUT > 13 else 0
        PLos = (18 / d2D + np.exp(-d2D / 63) * (1 - 18 / d2D)) *                (1 + C * 1.25 * (d2D / 100)**3 * np.exp(-d2D / 150))
    PLos = min(1, max(0, PLos))

    hE = 1.0
    dBP = 4 * (hBS - hE) * (hUT - hE) * fc / 0.3
    if d2D <= dBP:
        plLos = 28.0 + 22 * np.log10(d3D) + 20 * np.log10(fc)
    else:
        plLos = 28.0 + 40 * np.log10(d3D) + 20 * np.log10(fc) -                 9 * np.log10(dBP**2 + (hBS - hUT)**2)
    plNlos = 13.54 + 39.08 * np.log10(d3D) + 20 * np.log10(fc) - 0.6 * (hUT - 1.5)
    pathloss = PLos * plLos + (1 - PLos) * plNlos

    rand = mulberry32(seed + int(d2D))
    shadow = sigmaSF * randn(rand)
    pathloss += shadow

    s = np.sqrt(2 * Kfac / (Kfac + 1))
    sigma = np.sqrt(1 / (2 * (Kfac + 1)))
    real = s + sigma * randn(rand)
    imag = sigma * randn(rand)
    r = np.sqrt(real**2 + imag**2)
    pathloss -= 20 * np.log10(max(r, 1e-15))

    return {'pathloss_dB': pathloss, 'pLoS': PLos, 'PL_fs': plLos if PLos > 0.5 else plNlos}


def compute_pathloss(model_name, height, distance, env, freq_ghz, custom_params, sys_params):
    """统一接口：调用指定模型计算路径损耗"""
    from utils import noise_power
    model_func = get_model(model_name)
    result = model_func(height, distance, env, freq_ghz, custom_params)

    Pt = sys_params.get('Pt', 20)
    Gt = sys_params.get('Gt', 2)
    Gr = sys_params.get('Gr', 2)
    B_MHz = sys_params.get('Bandwidth', 10)
    NF = sys_params.get('NoiseFigure', 5)

    Pr = Pt + Gt + Gr - result['pathloss_dB']
    Pn = noise_power(B_MHz, NF)
    SNR = Pr - Pn
    cap = B_MHz * 1e6 * np.log2(1 + 10 ** (SNR / 10)) / 1e6

    result.update({'Pr_dBm': Pr, 'SNR_dB': SNR, 'capacity_mbps': cap})
    return result
