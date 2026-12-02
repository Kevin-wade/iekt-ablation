import os
import torch
import numpy as np
from .evaluate_model import evaluate
from ..datasets.init_dataset import prepare_iekt_batch
from pykt.config import que_type_models


def model_forward(model, data, rel=None):
    model_name = model.model_name
    if model_name in que_type_models:
        y,loss = model.train_one_step(prepare_iekt_batch(data, model.device))
    else:
        raise ValueError(f"未知模型：{model_name}")
    return loss


def train_model(model, train_loader, valid_loader, num_epochs, opt, ckpt_path, test_loader=None, test_window_loader=None, save_model=False, data_config=None, fold=None):
    max_auc, best_epoch = float("-inf"), -1

    for i in range(1, num_epochs + 1):
        loss_mean = []
        for data in train_loader:
            if model.model_name in que_type_models:
                model.model.train()
            loss = model_forward(model, data)
            opt.zero_grad()
            loss.backward()#compute gradients
            opt.step()#update model’s parameters
                
            loss_mean.append(loss.detach().cpu().numpy())
        loss_mean = np.mean(loss_mean)
        
        auc, acc = evaluate(model, valid_loader, model.model_name)

        if auc > max_auc+1e-3:
            if save_model:
                torch.save(model.state_dict(), os.path.join(ckpt_path, model.emb_type+"_model.ckpt"))
            max_auc = auc
            best_epoch = i
            testauc, testacc = -1, -1
            window_testauc, window_testacc = -1, -1
            if not save_model:
                if test_loader != None:
                    save_test_path = os.path.join(ckpt_path, model.emb_type+"_test_predictions.txt")
                    testauc, testacc = evaluate(model, test_loader, model.model_name, save_path=save_test_path)
                if test_window_loader != None:
                    save_test_path = os.path.join(ckpt_path, model.emb_type+"_test_window_predictions.txt")
                    window_testauc, window_testacc = evaluate(model, test_window_loader, model.model_name, save_path=save_test_path)
            validauc, validacc = auc, acc
        print(f"Epoch: {i}, validauc: {validauc:.4}, validacc: {validacc:.4}, best epoch: {best_epoch}, best auc: {max_auc:.4}, train loss: {loss_mean}, emb_type: {model.emb_type}, model: {model.model_name}, save_dir: {ckpt_path}")
        print(f"            testauc: {round(testauc,4)}, testacc: {round(testacc,4)}, window_testauc: {round(window_testauc,4)}, window_testacc: {round(window_testacc,4)}")


        if i - best_epoch >= 10:
            break
    return testauc, testacc, window_testauc, window_testacc, validauc, validacc, best_epoch
