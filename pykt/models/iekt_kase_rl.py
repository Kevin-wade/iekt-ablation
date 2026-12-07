"""移除 KASE 模块及两项策略梯度损失，保留 CE 前向采样。"""

from .iekt_kase import MovKASE


class IEKTWithoutKASERL(MovKASE):
    use_policy_gradient = False
