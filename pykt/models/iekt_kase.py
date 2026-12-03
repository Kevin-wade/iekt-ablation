"""MovKASE 移除获取敏感度估计与获取策略损失。"""

from .iekt_ablation import IEKTAblation


class MovKASE(IEKTAblation):
    use_acquisition_policy = False
