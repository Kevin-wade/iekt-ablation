"""MovCE 移除认知估计与 L_m。"""
from .iekt_rl import IEKTAblation
from .iekt_utils import funcs


class MovCE(IEKTAblation):
    use_cognition_policy = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 预测只需要 h_t 和 v_t，移除认知选择网络和向量矩阵。
        predictor = self.model.predictor
        self.model.predictor = funcs(len(predictor.lins), self.model.emb_size * 3, 1,
                                     predictor.dropout.p).to(self.device)
        del self.model.select_preemb, self.model.cog_matrix

    def select_cognition(self, ques_h):
        # 不采样认知向量，预测头只接收状态和题目表示。
        return None, None
