"""MovRL 关闭两项策略梯度损失，保留前向的 CE 和 KASE。"""

from .iekt_ablation import IEKTAblation


class MovRL(IEKTAblation):
    use_policy_gradient = False
