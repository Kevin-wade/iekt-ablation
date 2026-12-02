"""MovCK 同时移除 CE 和 KASE。"""
from .iekt_ce import MovCE
from .iekt_kase import MovKASE


class MovCK(MovCE, MovKASE):
    # 复用 MovCE 的预测和 MovKASE 的状态更新，两个策略项都被省略。
    pass
