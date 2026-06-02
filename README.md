# 无人机信道仿真平台

基于 3GPP TR 36.777 / ITU-R P.1411 的空地信道建模仿真系统。

## 在线访问

https://share.streamlit.io/你的用户名/你的仓库名/main/app.py

## 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 文件结构（单文件夹）

```
uav_channel_sim_single/
├── app.py           # 主应用
├── models.py        # 11种信道模型
├── utils.py         # 工具函数与配置
├── requirements.txt # 依赖
└── README.md        # 说明
```

## 批量仿真图表

| 章节 | 图表 |
|:---|:---|
| 4.1 无人机高度对路径损耗的影响 | fig1-fig5 |
| 4.2 距离对接收功率和容量的影响 | fig6-fig8 |
| 4.3 环境与频率敏感性 | fig9-fig11 |
| 4.4 小尺度衰落统计验证 | fig12-fig14 |
| 4.5 3GPP 综合仿真 | fig15-fig19 |
