"""MovKASE 移除获取敏感度估计与 L_s。"""
import torch

from .iekt_rl import IEKTAblation


class MovKASE(IEKTAblation):
    use_acquisition_policy = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 移除敏感度选择网络和向量矩阵。
        del self.model.checker_emb, self.model.acq_matrix

    def update_knowledge_state(self, h, v, h_v, answer, predicted_answer):
        # 答对用 [v_t, 0]，答错用 [0, v_t]，沿用一层 GRU。
        inputs = torch.cat((v * answer, v * (1 - answer)), dim=1)
        return self.model.gru_h(inputs, h), None, None
