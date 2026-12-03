"""MovCK 同时移除 CE、KASE 及对应策略损失。"""

from .iekt_ablation import IEKTAblation


class MovCK(IEKTAblation):
    use_cognition_policy = False
    use_acquisition_policy = False
    use_policy_gradient = False
