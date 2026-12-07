"""移除 CE 模块及两项策略梯度损失，保留 KASE 前向采样。"""

from .iekt_ce import MovCE


class IEKTWithoutCERL(MovCE):
    use_policy_gradient = False
