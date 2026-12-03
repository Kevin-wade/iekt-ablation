"""MovCE 移除认知估计与认知策略损失。"""

from .iekt_ablation import IEKTAblation


class MovCE(IEKTAblation):
    use_cognition_policy = False
