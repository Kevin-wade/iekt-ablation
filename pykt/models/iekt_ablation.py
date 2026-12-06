"""四个 IEKT 消融模型共用的题目级计算。"""

import torch
from torch.distributions import Categorical

from .iekt import IEKT
from .iekt_utils import funcs


class IEKTAblation(IEKT):
    use_cognition_policy = True
    use_acquisition_policy = True
    use_policy_gradient = True

    def __init__(
        self, num_q, num_c, emb_size, max_concepts, lamb=40, n_layer=1,
        cog_levels=10, acq_levels=10, dropout=0, gamma=0.93, emb_type="qid",
        emb_path="", pretrain_dim=768, device="cpu", seed=0,
        cog_selection="reinforce", gumbel_tau=1.0,
    ):
        # 末尾两个形参兼容原有调用，消融始终采用默认的离散采样。
        super().__init__(
            num_q, num_c, emb_size, max_concepts, lamb=lamb, n_layer=n_layer,
            cog_levels=cog_levels, acq_levels=acq_levels, dropout=dropout,
            gamma=gamma, emb_type=emb_type, emb_path=emb_path,
            pretrain_dim=pretrain_dim, device=device, seed=seed,
            cog_selection="reinforce", gumbel_tau=1.0,
        )
        if not self.use_acquisition_policy:
            del self.model.checker_emb, self.model.acq_matrix

        if not self.use_cognition_policy:
            # 移除 CE 后，预测头只接收学生状态 h 和题目表示 v。
            predictor = self.model.predictor
            self.model.predictor = funcs(
                len(predictor.lins), self.model.emb_size * 3, 1, predictor.dropout.p
            ).to(self.device)
            del self.model.select_preemb, self.model.cog_matrix

    def select_cognition(self, ques_h):
        if not self.use_cognition_policy:
            return None, None
        index = Categorical(self.model.pi_cog_func(ques_h)).sample()
        return index, self.model.cog_matrix[index]

    def update_knowledge_state(self, h, v, h_v, answer, predicted_answer):
        if not self.use_acquisition_policy:
            inputs = torch.cat((v * answer, v * (1 - answer)), dim=1)
            return self.model.gru_h(inputs, h), None, None

        # 保持本地 KASE 的输入顺序，真实作答在前，预测作答在后。
        observed = torch.cat((h_v * answer, h_v * (1 - answer)), dim=1)
        predicted = torch.cat((h_v * predicted_answer, h_v * (1 - predicted_answer)), dim=1)
        selection_input = torch.cat((observed, predicted), dim=1)
        index = Categorical(self.model.pi_sens_func(selection_input)).sample()
        vector = self.model.acq_matrix[index]
        return self.model.update_state(h, v, vector, answer), selection_input, index

    def _discounted_returns(self, rewards):
        running = 0.0
        returns = []
        for reward in rewards.detach().cpu().numpy()[::-1]:
            running = self.model.gamma * running + reward
            returns.append(running)
        returns.reverse()
        return torch.tensor(returns, dtype=torch.float, device=self.device).unsqueeze(1)

    def train_one_step(self, data, process=True):
        # 使用有效相邻作答掩码恢复长度，不能把合法题号 0 当作 padding。
        lengths = data["masks"].sum(dim=-1) + 1
        use_cog_policy_loss = self.use_policy_gradient and self.use_cognition_policy
        use_sens_policy_loss = self.use_policy_gradient and self.use_acquisition_policy
        collect_rewards = use_cog_policy_loss or use_sens_policy_loss
        (
            batch, acquisition_actions, cognition_actions, acquisition_inputs,
            cognition_inputs, rewards, step_logits, step_answers,
        ) = self.predict_one_step(
            data, return_details=True, process=process, collect_rewards=collect_rewards
        )
        logits = torch.stack(step_logits, dim=1)
        answers = torch.stack(step_answers, dim=1)
        seq_len = batch["cc"].size(1)
        bce = torch.nn.BCEWithLogitsLoss()
        if not collect_rewards:
            valid = torch.arange(seq_len, device=lengths.device) < lengths.unsqueeze(1)
            y = logits[valid]
            return y, bce(y, answers[valid])

        if use_cog_policy_loss:
            cog_indices = torch.stack(cognition_actions, dim=1)
            cog_states = torch.stack(cognition_inputs, dim=1)
        if use_sens_policy_loss:
            acq_indices = torch.stack(acquisition_actions, dim=1)
            acq_states = torch.stack(acquisition_inputs, dim=1)
        rewards = torch.stack(rewards, dim=1).float() / lengths.unsqueeze(1).float()

        policy_losses = []
        valid_logits = []
        valid_answers = []
        for i, length in enumerate(lengths.tolist()):
            returns = self._discounted_returns(rewards[i, :length])
            if use_cog_policy_loss:
                probabilities = self.model.pi_cog_func(cog_states[i, :length])
                chosen = probabilities.gather(1, cog_indices[i, :length].unsqueeze(1))
                policy_losses.append((-torch.log(chosen) * returns).sum())
            if use_sens_policy_loss:
                probabilities = self.model.pi_sens_func(acq_states[i, :length])
                chosen = probabilities.gather(1, acq_indices[i, :length].unsqueeze(1))
                policy_losses.append((-torch.log(chosen) * returns).sum())
            valid_logits.append(logits[i, :length])
            valid_answers.append(answers[i, :length])

        y = torch.cat(valid_logits)
        targets = torch.cat(valid_answers)
        prediction_loss = bce(y, targets)
        loss = self.model.lamb * (sum(policy_losses) / targets.size(0)) + prediction_loss
        return y, loss

    def predict_one_step(self, data, return_details=False, process=True, collect_rewards=True):
        batch = self.batch_to_device(data, process)
        batch_size, seq_len = batch["cc"].shape[:2]
        emb_size = self.model.emb_size
        h = torch.zeros(batch_size, emb_size, device=self.device)
        rt_x = torch.zeros(batch_size, 1, emb_size * 2, device=self.device)
        probabilities = []
        acquisition_actions, cognition_actions = [], []
        acquisition_inputs, cognition_inputs = [], []
        rewards, step_logits, step_answers = [], [], []

        for t in range(seq_len):
            question = batch["cq"][:, t]
            concepts = batch["cc"][:, t]
            question_vector = self.model.get_ques_representation(q=question, c=concepts)
            ques_h = torch.cat((question_vector, h), dim=1)
            cog_index, cog_vector = self.select_cognition(ques_h)
            if cog_vector is None:
                v = ques_h[:, :emb_size * 2]
                h_v = torch.cat((h, v), dim=1)
                logits = self.model.predictor(h_v)
            else:
                h_v, v, logits, rt_x = self.model.obtain_v(
                    q=question, c=concepts, h=h, x=rt_x, emb=cog_vector
                )
            probability = torch.sigmoid(logits)
            predicted = (probability > 0.5).float()
            answer = batch["cr"][:, t]
            h, acq_input, acq_index = self.update_knowledge_state(
                h, v, h_v, answer.unsqueeze(1), predicted
            )

            if not return_details:
                probabilities.append(probability.detach())
                continue

            acquisition_actions.append(acq_index)
            cognition_actions.append(cog_index)
            acquisition_inputs.append(acq_input)
            cognition_inputs.append(ques_h)
            step_logits.append(logits.squeeze(1))
            step_answers.append(answer)
            if collect_rewards:
                rewards.append((predicted.squeeze(1) == answer).long())

        if return_details:
            return (
                batch, acquisition_actions, cognition_actions, acquisition_inputs,
                cognition_inputs, rewards, step_logits, step_answers,
            )
        return torch.cat(probabilities, dim=1)[:, 1:]
