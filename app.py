import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import io
import pandas as pd

plt.rcParams['font.family'] = ['WenQuanYi Zen Hei', 'Noto Sans CJK JP', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

from utils import (
    PLOT_STYLE, MODEL_LABELS, ENV_LABELS, SCENARIOS, SYS_DEFAULTS, MODEL_PARAMS,
    compute_pLoS, K_factor_dB, free_space_loss, elevation, noise_power
)
from models import compute_pathloss, list_models

for k, v in PLOT_STYLE.items():
    rcParams[k] = v

st.set_page_config(page_title="无人机信道仿真平台", page_icon="📡", layout="wide")

st.markdown("""
<style>
.stApp { background-color: #ffffff !important; color: #000000 !important; }
.stSidebar { background-color: #f5f5f5 !important; }
.stButton>button { background-color: #000000 !important; color: #ffffff !important;
    border: 1px solid #000000 !important; border-radius: 0 !important; }
.stButton>button:hover { background-color: #333333 !important; }
.stTabs [data-baseweb="tab-list"] { border-bottom: 2px solid #000000 !important; }
.stTabs [data-baseweb="tab"] { color: #000000 !important; }
.stTabs [aria-selected="true"] { border-bottom: 3px solid #000000 !important; font-weight: bold !important; }
hr { border-color: #000000 !important; }
.stDownloadButton>button { background-color: #000000 !important; color: #ffffff !important; border-radius: 0 !important; }
.stNumberInput input, .stTextInput input { border: 1px solid #000000 !important; border-radius: 0 !important; }
.stSelectbox>div>div { border: 1px solid #000000 !important; border-radius: 0 !important; }
h1, h2, h3 { color: #000000 !important; }
</style>
""", unsafe_allow_html=True)

if 'history' not in st.session_state:
    st.session_state.history = []
if 'model_params' not in st.session_state:
    st.session_state.model_params = {}
if 'sys_params' not in st.session_state:
    st.session_state.sys_params = SYS_DEFAULTS.copy()

st.title("◈ 无人机信道仿真平台")
st.caption("基于 3GPP TR 36.777 / ITU-R P.1411 的空地信道建模仿真系统")

with st.sidebar:
    st.header("□ 物理参数")
    height = st.slider("无人机高度 (m)", 20, 500, 120, 1)
    distance = st.slider("水平距离 (m)", 50, 2000, 500, 10)
    env = st.selectbox("环境类型", ['urban', 'suburban', 'open'], format_func=lambda x: ENV_LABELS[x])
    freq_ghz = st.selectbox("载频 (GHz)", [0.9, 2.4, 3.5, 5.8, 28.0], index=1)

    st.divider()
    st.header("◌ 系统参数")
    col1, col2 = st.columns(2)
    with col1:
        Pt = st.number_input("发射功率 (dBm)", -10.0, 50.0, float(SYS_DEFAULTS['Pt']), 1.0)
        Gt = st.number_input("发射增益 (dBi)", 0.0, 30.0, float(SYS_DEFAULTS['Gt']), 1.0)
    with col2:
        Gr = st.number_input("接收增益 (dBi)", 0.0, 30.0, float(SYS_DEFAULTS['Gr']), 1.0)
        B_MHz = st.number_input("带宽 (MHz)", 1.0, 100.0, float(SYS_DEFAULTS['Bandwidth']), 1.0)
    NF = st.number_input("噪声系数 (dB)", 0.0, 15.0, float(SYS_DEFAULTS['NoiseFigure']), 0.5)
    sys_params = {'Pt': Pt, 'Gt': Gt, 'Gr': Gr, 'Bandwidth': B_MHz, 'NoiseFigure': NF}
    st.session_state.sys_params = sys_params

    st.divider()
    st.header("◌ 信道模型")
    model = st.selectbox("模型选择", list_models(), format_func=lambda x: MODEL_LABELS.get(x, x))

    st.divider()
    st.subheader("模型参数")
    custom_params = {}
    if model in MODEL_PARAMS and MODEL_PARAMS[model]:
        for param_def in MODEL_PARAMS[model]:
            pname, plabel, ptype = param_def['name'], param_def['label'], param_def['type']
            pval, pmin, pmax, pstep = param_def['value'], param_def.get('min'), param_def.get('max'), param_def.get('step', 0.1)
            key = f"param_{model}_{pname}"
            if ptype == 'float':
                custom_params[pname] = st.number_input(plabel, float(pmin) if pmin is not None else None,
                    float(pmax) if pmax is not None else None, float(pval), float(pstep), key=key)
            elif ptype == 'int':
                custom_params[pname] = st.number_input(plabel, int(pmin) if pmin is not None else None,
                    int(pmax) if pmax is not None else None, int(pval), int(pstep), key=key)
    else:
        st.info("当前模型无可调参数")
    st.session_state.model_params = custom_params

    st.divider()
    col_run, col_clear = st.columns(2)
    with col_run:
        if st.button("▸ 运行仿真", use_container_width=True):
            try:
                result = compute_pathloss(model, height, distance, env, freq_ghz, custom_params, sys_params)
                entry = {
                    'id': len(st.session_state.history) + 1,
                    'height': height, 'distance': distance,
                    'env': ENV_LABELS[env], 'freq_ghz': freq_ghz,
                    'model': MODEL_LABELS[model],
                    'pathloss_dB': result['pathloss_dB'],
                    'pLoS': result.get('pLoS', 1.0),
                    'PL_fs': result.get('PL_fs', result['pathloss_dB']),
                    'Pr_dBm': result['Pr_dBm'],
                    'SNR_dB': result['SNR_dB'],
                    'capacity_mbps': result['capacity_mbps'],
                }
                st.session_state.history.append(entry)
                st.success(f"仿真完成！容量: {result['capacity_mbps']:.2f} Mbps")
            except Exception as e:
                st.error(f"计算错误: {e}")
    with col_clear:
        if st.button("× 清空", use_container_width=True):
            st.session_state.history = []
            st.rerun()

tab1, tab2, tab3 = st.tabs(["= 历史记录", "▲ 图表分析", "◉ 结论"])

with tab1:
    if st.session_state.history:
        df = pd.DataFrame(st.session_state.history)
        st.dataframe(df, use_container_width=True, hide_index=True)
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button("↓ 导出 CSV", csv, "simulation_history.csv", "text/csv", use_container_width=True)
    else:
        st.info("尚无仿真记录，请运行仿真。")

with tab2:
    if not st.session_state.history:
        st.info("请先运行仿真并积累数据。")
    else:
        df = pd.DataFrame(st.session_state.history)
        x_options = {'distance': '距离(m)', 'height': '高度(m)', 'freq_ghz': '载频(GHz)'}
        y_options = {'Pr_dBm': '接收功率(dBm)', 'capacity_mbps': '信道容量(Mbps)',
                     'pathloss_dB': '路径损耗(dB)', 'SNR_dB': 'SNR(dB)'}
        col_x, col_y = st.columns(2)
        with col_x:
            x_axis = st.selectbox("X轴", list(x_options.keys()), format_func=lambda x: x_options[x], key='x_axis')
        with col_y:
            y_axis = st.selectbox("Y轴", list(y_options.keys()), format_func=lambda x: y_options[x], key='y_axis')

        fig, ax = plt.subplots(figsize=(8, 5))
        for mname in df['model'].unique():
            sub = df[df['model'] == mname]
            ax.scatter(sub[x_axis], sub[y_axis], label=mname, s=60, edgecolors='black', linewidths=0.8, alpha=0.8)
            if len(sub) > 1:
                sub_sorted = sub.sort_values(x_axis)
                ax.plot(sub_sorted[x_axis], sub_sorted[y_axis], linestyle='--', alpha=0.5, color='black')
        ax.set_xlabel(x_options[x_axis], fontweight='bold')
        ax.set_ylabel(y_options[y_axis], fontweight='bold')
        ax.set_title(f"{x_options[x_axis]} 对 {y_options[y_axis]} 的影响", fontweight='bold')
        ax.legend(loc='best', frameon=True, fancybox=False, edgecolor='black')
        ax.grid(True, linestyle='--', alpha=0.5, color='gray')
        st.pyplot(fig)

        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=300, bbox_inches='tight')
        buf.seek(0)
        st.download_button("↓ 下载图表 (PNG)", buf, f"chart_{x_axis}_{y_axis}.png", "image/png", use_container_width=True)
        plt.close(fig)

with tab3:
    if len(st.session_state.history) < 2:
        st.info("至少需要两个数据点才能生成结论。")
    else:
        df = pd.DataFrame(st.session_state.history)
        x_options = {'distance': '距离(m)', 'height': '高度(m)', 'freq_ghz': '载频(GHz)'}
        x = st.selectbox("分析变量", list(x_options.keys()), key='x_conclusion', format_func=lambda x: x_options[x])
        y, y_name = 'capacity_mbps', '信道容量'
        if pd.api.types.is_numeric_dtype(df[x]):
            corr = df[x].corr(df[y])
            if abs(corr) > 0.7:
                trend = "强" + ("正" if corr > 0 else "负")
                st.success(f"{x_options[x]} 与 {y_name} 呈**{trend}相关** (r={corr:.2f})。")
            elif abs(corr) > 0.3:
                trend = "弱" + ("正" if corr > 0 else "负")
                st.info(f"{x_options[x]} 与 {y_name} 呈**{trend}相关** (r={corr:.2f})。")
            else:
                st.warning(f"{x_options[x]} 与 {y_name} 无明显线性关系 (r={corr:.2f})。")
        else:
            st.write(f"{x_options[x]} 为非数值列，无法计算相关性。")
        st.caption("建议保持其他参数固定（控制变量）再运行多次以观察清晰趋势。")

st.divider()
st.header("▯ 批量仿真")
st.caption("一键生成论文级仿真图表")

batch_options = {
    'fig1': '4.1 不同场景下路径损耗随无人机高度变化',
    'fig2': '4.2 不同载波频率下路径损耗随无人机高度变化',
    'fig3': '4.3 不同地面距离下路径损耗随无人机高度变化',
    'fig4': '4.4 不同场景下视距概率随无人机高度变化',
    'fig5': '4.5 总路径损耗与自由空间路径损耗对比',
    'fig6': '4.6 不同飞行高度下接收功率随地面距离变化',
    'fig7': '4.7 不同飞行高度下信道容量随地面距离变化',
    'fig8': '4.8 不同场景下信道容量随地面距离变化',
    'fig9': '4.9 不同场景下路径损耗随载波频率变化',
    'fig10': '4.10 不同场景下信道容量随载波频率变化',
    'fig11': '4.11 不同载波频率下信道容量随无人机高度变化',
    'fig12': '4.12 不同飞行高度下Rician衰落包络PDF',
    'fig13': '4.13 不同飞行高度下Rician衰落包络CDF',
    'fig14': '4.14 不同场景下等效Rician K因子随高度变化',
    'fig15': '4.15 城市密集区覆盖概率等高线图',
    'fig16': '4.16 不同场景下覆盖概率随高度变化',
    'fig17': '4.17 城市密集区频谱效率等高线图',
    'fig18': '4.18 不同频率下中断概率随高度变化',
    'fig19': '4.19 不同场景下平均频谱效率随高度变化',
}

selected_batch = st.multiselect("选择图表", list(batch_options.keys()), format_func=lambda x: batch_options[x], key='batch_select')

if st.button("▸ 生成选中图表", use_container_width=True):
    from scipy.stats import rice, norm
    from scipy.integrate import quad
    sigma_shadow = 4

    for fig_key in selected_batch:
        st.subheader(batch_options[fig_key])

        if fig_key == 'fig1':
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            h_range = np.linspace(10, 500, 300)
            colors, linestyles = ['#000000', '#444444', '#888888'], ['-', '--', '-.']
            for i, (name, params) in enumerate(SCENARIOS.items()):
                PL, _, _ = compute_pathloss('probabilistic', h_range, 500, 'urban', 2.4,
                    {'eta_LoS': params['eta_LoS'], 'eta_NLoS': params['eta_NLoS']}, sys_params)
                ax.plot(h_range, PL, color=colors[i], linestyle=linestyles[i], linewidth=1.8, label=name,
                    marker='o', markevery=30, markersize=4, markerfacecolor='white', markeredgewidth=1.2)
            ax.set_xlabel('无人机高度 $h$ (m)', fontweight='bold')
            ax.set_ylabel('路径损耗 $PL$ (dB)', fontweight='bold')
            ax.set_title('不同场景下路径损耗随无人机高度变化曲线')
            ax.legend(loc='upper right', frameon=True, fancybox=False, edgecolor='black')
            ax.grid(True, linestyle='--', alpha=0.5, color='gray')
            ax.set_xlim(10, 500); ax.set_ylim(90, 145)

        elif fig_key == 'fig2':
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            h_range = np.linspace(10, 500, 300)
            freqs, freq_labels = [0.9, 2.4, 5.8, 28], ['0.9 GHz', '2.4 GHz', '5.8 GHz', '28 GHz']
            linestyles_f, colors_f = ['-', '--', '-.', ':'], ['#000000', '#333333', '#666666', '#999999']
            for i, f in enumerate(freqs):
                PL, _, _ = compute_pathloss('probabilistic', h_range, 500, 'urban', f,
                    {'eta_LoS': 1.0, 'eta_NLoS': 20}, sys_params)
                ax.plot(h_range, PL, color=colors_f[i], linestyle=linestyles_f[i], linewidth=1.8, label=freq_labels[i],
                    marker='s', markevery=35, markersize=4, markerfacecolor='white', markeredgewidth=1.2)
            ax.set_xlabel('无人机高度 $h$ (m)', fontweight='bold')
            ax.set_ylabel('路径损耗 $PL$ (dB)', fontweight='bold')
            ax.set_title('不同载波频率下路径损耗随无人机高度变化曲线')
            ax.legend(loc='upper right', frameon=True, fancybox=False, edgecolor='black')
            ax.grid(True, linestyle='--', alpha=0.5, color='gray')
            ax.set_xlim(10, 500); ax.set_ylim(85, 160)

        elif fig_key == 'fig3':
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            h_range = np.linspace(10, 500, 300)
            distances, dist_labels = [200, 500, 1000, 2000], ['200 m', '500 m', '1000 m', '2000 m']
            linestyles_d, colors_d = ['-', '--', '-.', ':'], ['#000000', '#333333', '#666666', '#999999']
            for i, d in enumerate(distances):
                PL, _, _ = compute_pathloss('probabilistic', h_range, d, 'urban', 2.4,
                    {'eta_LoS': 1.0, 'eta_NLoS': 20}, sys_params)
                ax.plot(h_range, PL, color=colors_d[i], linestyle=linestyles_d[i], linewidth=1.8, label=dist_labels[i],
                    marker='^', markevery=35, markersize=4, markerfacecolor='white', markeredgewidth=1.2)
            ax.set_xlabel('无人机高度 $h$ (m)', fontweight='bold')
            ax.set_ylabel('路径损耗 $PL$ (dB)', fontweight='bold')
            ax.set_title('不同地面距离下路径损耗随无人机高度变化曲线')
            ax.legend(loc='upper right', frameon=True, fancybox=False, edgecolor='black')
            ax.grid(True, linestyle='--', alpha=0.5, color='gray')
            ax.set_xlim(10, 500); ax.set_ylim(80, 160)

        elif fig_key == 'fig4':
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            h_range = np.linspace(10, 500, 300)
            colors, linestyles = ['#000000', '#444444', '#888888'], ['-', '--', '-.']
            for i, (name, params) in enumerate(SCENARIOS.items()):
                pLoS = compute_pLoS(h_range, 500, 25, params)
                ax.plot(h_range, pLoS * 100, color=colors[i], linestyle=linestyles[i], linewidth=1.8, label=name,
                    marker='o', markevery=30, markersize=4, markerfacecolor='white', markeredgewidth=1.2)
            ax.set_xlabel('无人机高度 $h$ (m)', fontweight='bold')
            ax.set_ylabel('视距概率 $P_{LoS}$ (%)', fontweight='bold')
            ax.set_title('不同场景下视距概率随无人机高度变化曲线')
            ax.legend(loc='lower right', frameon=True, fancybox=False, edgecolor='black')
            ax.grid(True, linestyle='--', alpha=0.5, color='gray')
            ax.set_xlim(10, 500); ax.set_ylim(0, 105)

        elif fig_key == 'fig5':
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            h_range = np.linspace(10, 500, 300)
            PL, pLoS, PLfs = compute_pathloss('probabilistic', h_range, 500, 'urban', 2.4,
                {'eta_LoS': 1.0, 'eta_NLoS': 20}, sys_params)
            extra_loss = PL - PLfs
            ax.plot(h_range, PL, color='#000000', linestyle='-', linewidth=2.0, label='总路径损耗',
                marker='o', markevery=30, markersize=4, markerfacecolor='white', markeredgewidth=1.2)
            ax.plot(h_range, PLfs, color='#666666', linestyle='--', linewidth=1.8, label='自由空间路径损耗',
                marker='s', markevery=30, markersize=4, markerfacecolor='white', markeredgewidth=1.2)
            ax.plot(h_range, extra_loss, color='#999999', linestyle='-.', linewidth=1.8, label='附加损耗',
                marker='^', markevery=30, markersize=4, markerfacecolor='white', markeredgewidth=1.2)
            ax.set_xlabel('无人机高度 $h$ (m)', fontweight='bold')
            ax.set_ylabel('路径损耗 (dB)', fontweight='bold')
            ax.set_title('总路径损耗与自由空间路径损耗对比')
            ax.legend(loc='upper right', frameon=True, fancybox=False, edgecolor='black')
            ax.grid(True, linestyle='--', alpha=0.5, color='gray')
            ax.set_xlim(10, 500); ax.set_ylim(70, 145)

        elif fig_key == 'fig6':
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            d_range = np.linspace(50, 2000, 300)
            heights, h_labels = [50, 150, 300], ['50 m', '150 m', '300 m']
            linestyles_h, colors_h = ['-', '--', '-.'], ['#000000', '#444444', '#888888']
            for i, h in enumerate(heights):
                Pr_vals = []
                for d in d_range:
                    res = compute_pathloss('probabilistic', h, d, 'urban', 2.4, {'eta_LoS': 1.0, 'eta_NLoS': 20}, sys_params)
                    Pr_vals.append(res['Pr_dBm'])
                ax.plot(d_range, Pr_vals, color=colors_h[i], linestyle=linestyles_h[i], linewidth=1.8, label=h_labels[i],
                    marker='o', markevery=40, markersize=4, markerfacecolor='white', markeredgewidth=1.2)
            ax.set_xlabel('地面距离 $d$ (m)', fontweight='bold')
            ax.set_ylabel('接收功率 $P_r$ (dBm)', fontweight='bold')
            ax.set_title('不同飞行高度下接收功率随地面距离变化曲线')
            ax.legend(loc='upper right', frameon=True, fancybox=False, edgecolor='black')
            ax.grid(True, linestyle='--', alpha=0.5, color='gray')
            ax.set_xlim(50, 2000); ax.set_ylim(-110, -50)

        elif fig_key == 'fig7':
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            d_range = np.linspace(50, 2000, 300)
            heights, h_labels = [50, 150, 300], ['50 m', '150 m', '300 m']
            linestyles_h, colors_h = ['-', '--', '-.'], ['#000000', '#444444', '#888888']
            for i, h in enumerate(heights):
                C_vals = []
                for d in d_range:
                    res = compute_pathloss('probabilistic', h, d, 'urban', 2.4, {'eta_LoS': 1.0, 'eta_NLoS': 20}, sys_params)
                    C_vals.append(res['capacity_mbps'])
                ax.plot(d_range, C_vals, color=colors_h[i], linestyle=linestyles_h[i], linewidth=1.8, label=h_labels[i],
                    marker='s', markevery=40, markersize=4, markerfacecolor='white', markeredgewidth=1.2)
            ax.set_xlabel('地面距离 $d$ (m)', fontweight='bold')
            ax.set_ylabel('信道容量 $C$ (Mbps)', fontweight='bold')
            ax.set_title('不同飞行高度下信道容量随地面距离变化曲线')
            ax.legend(loc='upper right', frameon=True, fancybox=False, edgecolor='black')
            ax.grid(True, linestyle='--', alpha=0.5, color='gray')
            ax.set_xlim(50, 2000); ax.set_ylim(0, 120)

        elif fig_key == 'fig8':
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            d_range = np.linspace(50, 2000, 300)
            h_fixed = 300
            scen_names, colors_s, linestyles_s = ['城市密集区', '郊区', '乡村开阔地'], ['#000000', '#444444', '#888888'], ['-', '--', '-.']
            scen_map = {'城市密集区': 'urban', '郊区': 'suburban', '乡村开阔地': 'open'}
            for i, name in enumerate(scen_names):
                C_vals = []
                for d in d_range:
                    res = compute_pathloss('probabilistic', h_fixed, d, scen_map[name], 2.4,
                        {'eta_LoS': SCENARIOS[name]['eta_LoS'], 'eta_NLoS': SCENARIOS[name]['eta_NLoS']}, sys_params)
                    C_vals.append(res['capacity_mbps'])
                ax.plot(d_range, C_vals, color=colors_s[i], linestyle=linestyles_s[i], linewidth=1.8, label=name,
                    marker='^', markevery=40, markersize=4, markerfacecolor='white', markeredgewidth=1.2)
            ax.set_xlabel('地面距离 $d$ (m)', fontweight='bold')
            ax.set_ylabel('信道容量 $C$ (Mbps)', fontweight='bold')
            ax.set_title('不同场景下信道容量随地面距离变化曲线')
            ax.legend(loc='upper right', frameon=True, fancybox=False, edgecolor='black')
            ax.grid(True, linestyle='--', alpha=0.5, color='gray')
            ax.set_xlim(50, 2000); ax.set_ylim(0, 120)

        elif fig_key == 'fig9':
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            freq_range = np.linspace(0.7, 30, 300)
            colors, linestyles = ['#000000', '#444444', '#888888'], ['-', '--', '-.']
            scen_map = {'城市密集区': 'urban', '郊区': 'suburban', '乡村开阔地': 'open'}
            for i, (name, params) in enumerate(SCENARIOS.items()):
                PL_vals = []
                for f in freq_range:
                    res = compute_pathloss('probabilistic', 300, 500, scen_map[name], f,
                        {'eta_LoS': params['eta_LoS'], 'eta_NLoS': params['eta_NLoS']}, sys_params)
                    PL_vals.append(res['pathloss_dB'])
                ax.plot(freq_range, PL_vals, color=colors[i], linestyle=linestyles[i], linewidth=1.8, label=name,
                    marker='o', markevery=50, markersize=4, markerfacecolor='white', markeredgewidth=1.2)
            ax.set_xlabel('载波频率 $f$ (GHz)', fontweight='bold')
            ax.set_ylabel('路径损耗 $PL$ (dB)', fontweight='bold')
            ax.set_title('不同场景下路径损耗随载波频率变化曲线')
            ax.legend(loc='upper left', frameon=True, fancybox=False, edgecolor='black')
            ax.grid(True, linestyle='--', alpha=0.5, color='gray')
            ax.set_xlim(0.7, 30); ax.set_ylim(90, 145)

        elif fig_key == 'fig10':
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            freq_range = np.linspace(0.7, 30, 300)
            colors, linestyles = ['#000000', '#444444', '#888888'], ['-', '--', '-.']
            scen_map = {'城市密集区': 'urban', '郊区': 'suburban', '乡村开阔地': 'open'}
            for i, (name, params) in enumerate(SCENARIOS.items()):
                C_vals = []
                for f in freq_range:
                    res = compute_pathloss('probabilistic', 300, 500, scen_map[name], f,
                        {'eta_LoS': params['eta_LoS'], 'eta_NLoS': params['eta_NLoS']}, sys_params)
                    C_vals.append(res['capacity_mbps'])
                ax.plot(freq_range, C_vals, color=colors[i], linestyle=linestyles[i], linewidth=1.8, label=name,
                    marker='s', markevery=50, markersize=4, markerfacecolor='white', markeredgewidth=1.2)
            ax.set_xlabel('载波频率 $f$ (GHz)', fontweight='bold')
            ax.set_ylabel('信道容量 $C$ (Mbps)', fontweight='bold')
            ax.set_title('不同场景下信道容量随载波频率变化曲线')
            ax.legend(loc='upper right', frameon=True, fancybox=False, edgecolor='black')
            ax.grid(True, linestyle='--', alpha=0.5, color='gray')
            ax.set_xlim(0.7, 30); ax.set_ylim(0, 120)

        elif fig_key == 'fig11':
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            h_range = np.linspace(10, 500, 300)
            freqs, freq_labels = [0.9, 2.4, 5.8, 28], ['0.9 GHz', '2.4 GHz', '5.8 GHz', '28 GHz']
            linestyles_f, colors_f = ['-', '--', '-.', ':'], ['#000000', '#333333', '#666666', '#999999']
            for i, f in enumerate(freqs):
                C_vals = []
                for h in h_range:
                    res = compute_pathloss('probabilistic', h, 500, 'urban', f, {'eta_LoS': 1.0, 'eta_NLoS': 20}, sys_params)
                    C_vals.append(res['capacity_mbps'])
                ax.plot(h_range, C_vals, color=colors_f[i], linestyle=linestyles_f[i], linewidth=1.8, label=freq_labels[i],
                    marker='o', markevery=35, markersize=4, markerfacecolor='white', markeredgewidth=1.2)
            ax.set_xlabel('无人机高度 $h$ (m)', fontweight='bold')
            ax.set_ylabel('信道容量 $C$ (Mbps)', fontweight='bold')
            ax.set_title('不同载波频率下信道容量随无人机高度变化曲线')
            ax.legend(loc='upper right', frameon=True, fancybox=False, edgecolor='black')
            ax.grid(True, linestyle='--', alpha=0.5, color='gray')
            ax.set_xlim(10, 500); ax.set_ylim(0, 120)

        elif fig_key == 'fig12':
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            r = np.linspace(0, 3, 500)
            Omega = 1.0
            heights, h_labels = [50, 100, 200, 300], ['50 m', '100 m', '200 m', '300 m']
            linestyles, colors = ['-', '--', '-.', ':'], ['#000000', '#444444', '#888888', '#bbbbbb']
            for i, h in enumerate(heights):
                pLoS = compute_pLoS(h, 500, 25, SCENARIOS['城市密集区'])
                K_dB = K_factor_dB(pLoS)
                K = 10**(K_dB / 10)
                b = np.sqrt(2 * K)
                scale = np.sqrt(Omega / (2 * (K + 1)))
                pdf = rice.pdf(r, b, scale=scale)
                ax.plot(r, pdf, color=colors[i], linestyle=linestyles[i], linewidth=1.8, label=h_labels[i],
                    marker='o', markevery=80, markersize=4, markerfacecolor='white', markeredgewidth=1.2)
            ax.set_xlabel('归一化包络 $r / \sqrt{\Omega}$', fontweight='bold')
            ax.set_ylabel('概率密度 $f(r)$', fontweight='bold')
            ax.set_title('不同飞行高度下Rician衰落包络概率密度函数')
            ax.legend(loc='upper right', frameon=True, fancybox=False, edgecolor='black')
            ax.grid(True, linestyle='--', alpha=0.5, color='gray')
            ax.set_xlim(0, 3); ax.set_ylim(0, 3.5)

        elif fig_key == 'fig13':
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            r = np.linspace(0, 3, 500)
            Omega = 1.0
            heights, h_labels = [50, 100, 200, 300], ['50 m', '100 m', '200 m', '300 m']
            linestyles, colors = ['-', '--', '-.', ':'], ['#000000', '#444444', '#888888', '#bbbbbb']
            for i, h in enumerate(heights):
                pLoS = compute_pLoS(h, 500, 25, SCENARIOS['城市密集区'])
                K_dB = K_factor_dB(pLoS)
                K = 10**(K_dB / 10)
                b = np.sqrt(2 * K)
                scale = np.sqrt(Omega / (2 * (K + 1)))
                cdf = rice.cdf(r, b, scale=scale)
                ax.plot(r, cdf, color=colors[i], linestyle=linestyles[i], linewidth=1.8, label=h_labels[i],
                    marker='s', markevery=80, markersize=4, markerfacecolor='white', markeredgewidth=1.2)
            ax.set_xlabel('归一化包络 $r / \sqrt{\Omega}$', fontweight='bold')
            ax.set_ylabel('累积分布 $F(r)$', fontweight='bold')
            ax.set_title('不同飞行高度下Rician衰落包络累积分布函数')
            ax.legend(loc='lower right', frameon=True, fancybox=False, edgecolor='black')
            ax.grid(True, linestyle='--', alpha=0.5, color='gray')
            ax.set_xlim(0, 3); ax.set_ylim(0, 1.05)

        elif fig_key == 'fig14':
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            h_range = np.linspace(10, 500, 300)
            colors, linestyles = ['#000000', '#444444', '#888888'], ['-', '--', '-.']
            for i, (name, params) in enumerate(SCENARIOS.items()):
                K_vals = []
                for h in h_range:
                    pLoS = compute_pLoS(h, 500, 25, params)
                    K_vals.append(K_factor_dB(pLoS))
                ax.plot(h_range, K_vals, color=colors[i], linestyle=linestyles[i], linewidth=1.8, label=name,
                    marker='o', markevery=30, markersize=4, markerfacecolor='white', markeredgewidth=1.2)
            ax.set_xlabel('无人机高度 $h$ (m)', fontweight='bold')
            ax.set_ylabel('Rician K因子 (dB)', fontweight='bold')
            ax.set_title('不同场景下等效Rician K因子随无人机高度变化曲线')
            ax.legend(loc='lower right', frameon=True, fancybox=False, edgecolor='black')
            ax.grid(True, linestyle='--', alpha=0.5, color='gray')
            ax.set_xlim(10, 500); ax.set_ylim(-15, 40)

        elif fig_key == 'fig15':
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            h_grid = np.linspace(10, 500, 100)
            d_grid = np.linspace(50, 2000, 100)
            H, D = np.meshgrid(h_grid, d_grid)
            gamma_th = 15
            CP = np.zeros_like(H)
            for i in range(H.shape[0]):
                for j in range(H.shape[1]):
                    res = compute_pathloss('probabilistic', H[i,j], D[i,j], 'urban', 2.4,
                        {'eta_LoS': 1.0, 'eta_NLoS': 20}, sys_params)
                    z = (gamma_th - res['SNR_dB']) / sigma_shadow
                    CP[i,j] = 1 - norm.cdf(z)
            levels = np.linspace(0, 1, 11)
            contourf = ax.contourf(D, H, CP, levels=levels, cmap='Greys', alpha=0.7)
            contour = ax.contour(D, H, CP, levels=[0.1, 0.3, 0.5, 0.7, 0.9, 0.95], colors='black', linewidths=1.2)
            ax.clabel(contour, inline=True, fontsize=9, fmt='%.2f')
            cbar = fig.colorbar(contourf, ax=ax, shrink=0.8)
            cbar.set_label('覆盖概率', fontweight='bold')
            cbar.ax.tick_params(color='black')
            ax.set_xlabel('地面距离 $d$ (m)', fontweight='bold')
            ax.set_ylabel('无人机高度 $h$ (m)', fontweight='bold')
            ax.set_title('城市密集区覆盖概率随高度与距离的联合分布')
            ax.set_xlim(50, 2000); ax.set_ylim(10, 500)
            ax.grid(True, linestyle='--', alpha=0.3, color='gray')

        elif fig_key == 'fig16':
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            h_range = np.linspace(10, 500, 300)
            gamma_th = 15
            colors, linestyles = ['#000000', '#444444', '#888888'], ['-', '--', '-.']
            scen_map = {'城市密集区': 'urban', '郊区': 'suburban', '乡村开阔地': 'open'}
            for i, (name, params) in enumerate(SCENARIOS.items()):
                CP_vals = []
                for h in h_range:
                    res = compute_pathloss('probabilistic', h, 500, scen_map[name], 2.4,
                        {'eta_LoS': params['eta_LoS'], 'eta_NLoS': params['eta_NLoS']}, sys_params)
                    z = (gamma_th - res['SNR_dB']) / sigma_shadow
                    CP_vals.append(1 - norm.cdf(z))
                ax.plot(h_range, CP_vals, color=colors[i], linestyle=linestyles[i], linewidth=1.8, label=name,
                    marker='o', markevery=30, markersize=4, markerfacecolor='white', markeredgewidth=1.2)
            ax.set_xlabel('无人机高度 $h$ (m)', fontweight='bold')
            ax.set_ylabel('覆盖概率 $P_{cov}$', fontweight='bold')
            ax.set_title('不同场景下覆盖概率随无人机高度变化曲线')
            ax.legend(loc='lower right', frameon=True, fancybox=False, edgecolor='black')
            ax.grid(True, linestyle='--', alpha=0.5, color='gray')
            ax.set_xlim(10, 500); ax.set_ylim(0, 1.05)

        elif fig_key == 'fig17':
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            h_grid = np.linspace(10, 500, 100)
            f_grid = np.linspace(0.7, 30, 100)
            H, F = np.meshgrid(h_grid, f_grid)
            SE = np.zeros_like(H)
            for i in range(H.shape[0]):
                for j in range(H.shape[1]):
                    res = compute_pathloss('probabilistic', H[i,j], 500, 'urban', F[i,j],
                        {'eta_LoS': 1.0, 'eta_NLoS': 20}, sys_params)
                    SE[i,j] = np.log2(1 + 10**(res['SNR_dB']/10))
            levels = np.linspace(0, 8, 17)
            contourf = ax.contourf(H, F, SE, levels=levels, cmap='Greys', alpha=0.7)
            contour = ax.contour(H, F, SE, levels=[1, 2, 3, 4, 5, 6], colors='black', linewidths=1.2)
            ax.clabel(contour, inline=True, fontsize=9, fmt='%.1f')
            cbar = fig.colorbar(contourf, ax=ax, shrink=0.8)
            cbar.set_label('频谱效率 (bps/Hz)', fontweight='bold')
            cbar.ax.tick_params(color='black')
            ax.set_xlabel('无人机高度 $h$ (m)', fontweight='bold')
            ax.set_ylabel('载波频率 $f$ (GHz)', fontweight='bold')
            ax.set_title('城市密集区频谱效率随高度与频率的联合分布')
            ax.set_xlim(10, 500); ax.set_ylim(0.7, 30)
            ax.grid(True, linestyle='--', alpha=0.3, color='gray')

        elif fig_key == 'fig18':
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            h_range = np.linspace(10, 500, 300)
            gamma_th = 15
            freqs, freq_labels = [0.9, 2.4, 5.8, 28], ['0.9 GHz', '2.4 GHz', '5.8 GHz', '28 GHz']
            linestyles_f, colors_f = ['-', '--', '-.', ':'], ['#000000', '#333333', '#666666', '#999999']
            for i, f in enumerate(freqs):
                Pout_vals = []
                for h in h_range:
                    res = compute_pathloss('probabilistic', h, 500, 'urban', f, {'eta_LoS': 1.0, 'eta_NLoS': 20}, sys_params)
                    z = (gamma_th - res['SNR_dB']) / sigma_shadow
                    Pout_vals.append(norm.cdf(z))
                ax.plot(h_range, Pout_vals, color=colors_f[i], linestyle=linestyles_f[i], linewidth=1.8, label=freq_labels[i],
                    marker='o', markevery=35, markersize=4, markerfacecolor='white', markeredgewidth=1.2)
            ax.set_xlabel('无人机高度 $h$ (m)', fontweight='bold')
            ax.set_ylabel('中断概率 $P_{out}$', fontweight='bold')
            ax.set_title('不同频率下中断概率随无人机高度变化曲线')
            ax.legend(loc='upper right', frameon=True, fancybox=False, edgecolor='black')
            ax.grid(True, linestyle='--', alpha=0.5, color='gray')
            ax.set_xlim(10, 500); ax.set_ylim(0, 1.05)

        elif fig_key == 'fig19':
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            h_range = np.linspace(10, 500, 300)
            colors, linestyles = ['#000000', '#444444', '#888888'], ['-', '--', '-.']
            scen_map = {'城市密集区': 'urban', '郊区': 'suburban', '乡村开阔地': 'open'}
            for i, (name, params) in enumerate(SCENARIOS.items()):
                SE_avg_vals = []
                for h in h_range:
                    res = compute_pathloss('probabilistic', h, 500, scen_map[name], 2.4,
                        {'eta_LoS': params['eta_LoS'], 'eta_NLoS': params['eta_NLoS']}, sys_params)
                    SNR_dB = res['SNR_dB']
                    def integrand(x):
                        snr_inst = SNR_dB + x
                        snr_lin = 10**(snr_inst/10)
                        return np.log2(1 + snr_lin) * norm.pdf(x, 0, sigma_shadow)
                    se, _ = quad(integrand, -20, 20, limit=100)
                    SE_avg_vals.append(se)
                ax.plot(h_range, SE_avg_vals, color=colors[i], linestyle=linestyles[i], linewidth=1.8, label=name,
                    marker='^', markevery=30, markersize=4, markerfacecolor='white', markeredgewidth=1.2)
            ax.set_xlabel('无人机高度 $h$ (m)', fontweight='bold')
            ax.set_ylabel('平均频谱效率 $\bar{C}$ (bps/Hz)', fontweight='bold')
            ax.set_title('不同场景下平均频谱效率随无人机高度变化曲线')
            ax.legend(loc='upper right', frameon=True, fancybox=False, edgecolor='black')
            ax.grid(True, linestyle='--', alpha=0.5, color='gray')
            ax.set_xlim(10, 500); ax.set_ylim(0, 10)

        plt.tight_layout()
        st.pyplot(fig)

        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=300, bbox_inches='tight')
        buf.seek(0)
        st.download_button(f"↓ 下载 {batch_options[fig_key]} (PNG)", buf, f"{fig_key}.png", "image/png", use_container_width=True)

        buf_pdf = io.BytesIO()
        fig.savefig(buf_pdf, format='pdf', bbox_inches='tight')
        buf_pdf.seek(0)
        st.download_button(f"↓ 下载 {batch_options[fig_key]} (PDF)", buf_pdf, f"{fig_key}.pdf", "application/pdf", use_container_width=True)

        plt.close(fig)
