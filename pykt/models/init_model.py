import torch
import os

from .iekt import IEKT
from .iekt_ce import MovCE
from .iekt_kase import MovKASE
from .iekt_rl import MovRL
from .iekt_ck import MovCK
from .iekt_ce_rl import IEKTWithoutCERL
from .iekt_kase_rl import IEKTWithoutKASERL

device = "cpu" if not torch.cuda.is_available() else "cuda"


def init_model(model_name, model_config, data_config, emb_type, dataset_name=None):
    if model_name == "iekt":
        model = IEKT(num_q=data_config['num_q'], num_c=data_config['num_c'],
                max_concepts=data_config['max_concepts'], **model_config, emb_type=emb_type, emb_path=data_config["emb_path"],device=device).to(device)
    elif model_name == "iekt_ce":
        model = MovCE(num_q=data_config['num_q'], num_c=data_config['num_c'],
                max_concepts=data_config['max_concepts'], **model_config, emb_type=emb_type, emb_path=data_config["emb_path"],device=device).to(device)
    elif model_name == "iekt_kase":
        model = MovKASE(num_q=data_config['num_q'], num_c=data_config['num_c'],
                max_concepts=data_config['max_concepts'], **model_config, emb_type=emb_type, emb_path=data_config["emb_path"],device=device).to(device)
    elif model_name == "iekt_rl":
        model = MovRL(num_q=data_config['num_q'], num_c=data_config['num_c'],
                max_concepts=data_config['max_concepts'], **model_config, emb_type=emb_type, emb_path=data_config["emb_path"],device=device).to(device)
    elif model_name == "iekt_ck":
        model = MovCK(num_q=data_config['num_q'], num_c=data_config['num_c'],
                max_concepts=data_config['max_concepts'], **model_config, emb_type=emb_type, emb_path=data_config["emb_path"],device=device).to(device)
    elif model_name in {"iekt_ce_rl", "iekt_kase_rl"}:
        cls = IEKTWithoutCERL if model_name == "iekt_ce_rl" else IEKTWithoutKASERL
        model = cls(num_q=data_config["num_q"], num_c=data_config["num_c"],
                    max_concepts=data_config["max_concepts"], **model_config,
                    emb_type=emb_type, emb_path=data_config["emb_path"], device=device).to(device)
    else:
        raise ValueError(f"未知模型：{model_name}")
    model.model_name = model_name
    return model


def load_model(model_name, model_config, data_config, emb_type, ckpt_path, dataset_name=None):
    model = init_model(model_name, model_config, data_config, emb_type, dataset_name)
    net = torch.load(os.path.join(ckpt_path, emb_type+"_model.ckpt"), map_location=device, weights_only=True)
    model.load_state_dict(net)
    return model
