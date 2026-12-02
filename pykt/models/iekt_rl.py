"""MovRL 关闭两项策略梯度损失，保留前向的 CE 和 KASE。"""
import torch
from torch.distributions import Categorical

from .iekt import IEKT


class IEKTAblation(IEKT):
    # 四个消融共用本地 IEKT 的逐题流程，并由各模型控制删去的模块和损失。
    use_cognition_policy = True
    use_acquisition_policy = True
    use_policy_gradient = True

    def select_cognition(self, ques_h):
        return self.model.select_cognition(ques_h)

    def update_knowledge_state(self, h, v, h_v, answer, predicted_answer):
        # 构造 KASE 的输入，分别编码真实作答和当前预测。
        out_x_groundtruth = torch.cat([h_v * answer, h_v * (1 - answer)], dim=1)
        out_x_logits = torch.cat([h_v * predicted_answer, h_v * (1 - predicted_answer)], dim=1)
        out_x = torch.cat([out_x_groundtruth, out_x_logits], dim=1)
        emb_a = Categorical(self.model.pi_sens_func(out_x)).sample()
        emb = self.model.acq_matrix[emb_a, :]
        return self.model.update_state(h, v, emb, answer), out_x, emb_a

    def train_one_step(self,data,process=True):
        # self.step+=1
        # debug_print(f"step is {self.step},data is {data}","train_one_step")
        # debug_print(f"step is {self.step}","train_one_step")
        BCELoss = torch.nn.BCEWithLogitsLoss()
        
        # 训练序列长度沿用本地 IEKT 的计算口径。
        seq_num = torch.where(data['qseqs']!=0,1,0).sum(axis=-1)+1
        use_cog_policy_loss = (
            self.use_policy_gradient and self.use_cognition_policy
            and self.model.cog_selection == "reinforce"
        )
        use_sens_policy_loss = self.use_policy_gradient and self.use_acquisition_policy
        collect_rewards = use_cog_policy_loss or use_sens_policy_loss
        data_new,emb_action_list,p_action_list,states_list,pre_state_list,reward_list,predict_list,ground_truth_list = self.predict_one_step(
            data, return_details=True, process=process, collect_rewards=collect_rewards
        )
        logits_tensor = torch.stack(predict_list, dim=1)
        ground_truth_tensor = torch.stack(ground_truth_list, dim=1)
        seq_len = data_new['cc'].shape[1]
        if not collect_rewards:
            # 只保留原 BCE 使用的位置，省去奖励计算和逐序列的 CPU 传输。
            valid = torch.arange(seq_len, device=seq_num.device) < seq_num.unsqueeze(1)
            y = logits_tensor[valid]
            return y, BCELoss(y, ground_truth_tensor[valid])

        # 有策略损失的变体继续使用本地 IEKT 的折扣回报。
        if use_sens_policy_loss:
            emb_action_tensor = torch.stack(emb_action_list, dim=1)
            state_tensor = torch.stack(states_list, dim=1)
        if use_cog_policy_loss:
            p_action_tensor = torch.stack(p_action_list, dim=1)
            pre_state_tensor = torch.stack(pre_state_list, dim=1)
        reward_tensor = torch.stack(reward_list, dim = 1).float() / (seq_num.unsqueeze(-1).repeat(1, seq_len)).float()#equation15
        loss = []
        tracat_logits = []
        tracat_ground_truth = []
        
        for i, this_seq_len in enumerate(seq_num.tolist()):
            this_reward_list = reward_tensor[i]
            # 两个选行策略使用相同的折扣回报。
            rewards = this_reward_list[:this_seq_len].detach().cpu().numpy()
            returns = []
            discounted_return = 0.0
            for reward in rewards[::-1]:
                discounted_return = self.model.gamma * discounted_return + reward
                returns.append(discounted_return)
            returns.reverse()
            policy_returns = torch.tensor(returns, dtype=torch.float, device=self.device).unsqueeze(1)

            if use_cog_policy_loss:
                pi_cog = self.model.pi_cog_func(pre_state_tensor[i, :this_seq_len])
                pi_a_cog = pi_cog.gather(1, p_action_tensor[i, :this_seq_len].unsqueeze(1))
                loss.append((-torch.log(pi_a_cog) * policy_returns).sum())

            if use_sens_policy_loss:
                pi_sens = self.model.pi_sens_func(state_tensor[i, :this_seq_len])
                pi_a_sens = pi_sens.gather(1, emb_action_tensor[i, :this_seq_len].unsqueeze(1))
                loss_sens = -torch.log(pi_a_sens) * policy_returns
                loss.append(torch.sum(loss_sens))

            this_prob = logits_tensor[i][0: this_seq_len]
            this_groud_truth = ground_truth_tensor[i][0: this_seq_len]

            tracat_logits.append(this_prob)
            tracat_ground_truth.append(this_groud_truth)

        bce = BCELoss(torch.cat(tracat_logits, dim = 0), torch.cat(tracat_ground_truth, dim = 0))   
        y = torch.cat(tracat_logits, dim = 0)
        label_len = torch.cat(tracat_ground_truth, dim = 0).size()[0]
        loss_l = sum(loss)
        loss = self.model.lamb * (loss_l / label_len) +  bce#equation21
        return y,loss

    def predict_one_step(self,data,return_details=False,process=True,collect_rewards=True):
        sigmoid_func = torch.nn.Sigmoid()
        data_new = self.batch_to_device(data,process)
        
        data_len = data_new['cc'].shape[0]
        seq_len = data_new['cc'].shape[1]
        h = torch.zeros(data_len, self.model.emb_size).to(self.device)
        batch_probs, uni_prob_list, actual_label_list, states_list, reward_list =[], [], [], [], []
        p_action_list, pre_state_list, emb_action_list, op_action_list, actual_label_list, predict_list, ground_truth_list = [], [], [], [], [], [], []

        rt_x = torch.zeros(data_len, 1, self.model.emb_size * 2).to(self.device)
        for seqi in range(0, seq_len):#序列长度
            #debug_print(f"start data_new, c is {data_new}",fuc_name='train_one_step')
            ques_h = torch.cat([
                self.model.get_ques_representation(q=data_new['cq'][:,seqi], c=data_new['cc'][:,seqi]),
                h], dim = 1)#equation4
            # d = 64*3 [题目,知识点,h]
            emb_ap, emb_p = self.select_cognition(ques_h)

            if emb_p is None:
                v = ques_h[:, :self.model.emb_size * 2]
                h_v = torch.cat([h, v], dim=1)
                logits = self.model.predictor(h_v)
            else:
                h_v, v, logits, rt_x = self.model.obtain_v(q=data_new['cq'][:,seqi], c=data_new['cc'][:,seqi],
                                                            h=h, x=rt_x, emb=emb_p)
            prob = sigmoid_func(logits)#equation 7 sigmoid

            ground_truth = data_new['cr'][:,seqi]
            out_operate_logits = (prob > 0.5).float()
            h, out_x, emb_a = self.update_knowledge_state(
                h, v, h_v, ground_truth.unsqueeze(1), out_operate_logits
            )

            uni_prob_list.append(prob.detach())
            
            emb_action_list.append(emb_a)#s_t 列表
            p_action_list.append(emb_ap)#m_t
            states_list.append(out_x)
            pre_state_list.append(ques_h)#上一个题目的状态
            
            ground_truth_list.append(ground_truth)
            predict_list.append(logits.squeeze(1))
            if return_details and collect_rewards:
                reward_list.append((out_operate_logits.squeeze(1) == ground_truth).long())
        prob_tensor = torch.cat(uni_prob_list, dim = 1)
        if return_details:
            return data_new,emb_action_list,p_action_list,states_list,pre_state_list,reward_list,predict_list,ground_truth_list
        else:
            return prob_tensor[:,1:]



class MovRL(IEKTAblation):
    use_policy_gradient = False
