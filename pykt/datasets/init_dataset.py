import os

import torch
from torch.utils.data import DataLoader

from .que_data_loader import KTQueDataset
from pykt.config import que_type_models


def prepare_iekt_batch(data, device):
    batch = {key: value.to(device) for key, value in data.items() if torch.is_tensor(value)}
    # IEKT 不使用时间戳，为没有时间戳的数据补齐原版题级基类所需字段。
    if "tseqs" not in batch:
        batch["tseqs"] = torch.zeros_like(batch["qseqs"])
        batch["shft_tseqs"] = torch.zeros_like(batch["shft_qseqs"])
    return batch


def init_test_datasets(data_config, model_name, batch_size, diff_level=None, args=None, re_mapping=False, split="both"):
    if split not in {"test", "both"}:
        raise ValueError(f"Unknown test split: {split}")
    dataset_name = data_config["dataset_name"]
    print(f"model_name is {model_name}, dataset_name is {dataset_name}")
    test_question_loader, test_question_window_loader = None, None
    if model_name in que_type_models:
        if not {"questions", "concepts"}.issubset(data_config["input_type"]):
            raise ValueError(f"数据集 {dataset_name} 需要同时包含题号和知识点")
        test_dataset = KTQueDataset(os.path.join(data_config["dpath"], data_config["test_file_quelevel"]),
                        input_type=data_config["input_type"], folds=[-1],
                        concept_num=data_config['num_c'], max_concepts=data_config['max_concepts'])
        test_window_dataset = None
        if split == "both":
            test_window_dataset = KTQueDataset(os.path.join(data_config["dpath"], data_config["test_window_file_quelevel"]),
                            input_type=data_config["input_type"], folds=[-1],
                            concept_num=data_config['num_c'], max_concepts=data_config['max_concepts'])
    else:
        raise ValueError(f"未知模型：{model_name}")
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    test_window_loader = DataLoader(test_window_dataset, batch_size=batch_size, shuffle=False) if test_window_dataset is not None else None
    return test_loader, test_window_loader, test_question_loader, test_question_window_loader


def init_dataset4train(dataset_name, model_name, data_config, i, batch_size, diff_level=None, args=None, not_select_dataset=None, re_mapping=False):
    print(f"dataset_name:{dataset_name}")
    print(f"data_config:{data_config}")
    data_config = data_config[dataset_name]
    all_folds = set(data_config["folds"])
    if model_name in que_type_models:
        if i not in all_folds:
            raise ValueError(f"验证折 {i} 不在数据集 {dataset_name} 的折号中：{sorted(all_folds)}")
        if not {"questions", "concepts"}.issubset(data_config["input_type"]):
            raise ValueError(f"数据集 {dataset_name} 需要同时包含题号和知识点")
        curvalid = KTQueDataset(os.path.join(data_config["dpath"], data_config["train_valid_file_quelevel"]),
                        input_type=data_config["input_type"], folds={i},
                        concept_num=data_config['num_c'], max_concepts=data_config['max_concepts'])
        curtrain = KTQueDataset(os.path.join(data_config["dpath"], data_config["train_valid_file_quelevel"]),
                        input_type=data_config["input_type"], folds=all_folds - {i},
                        concept_num=data_config['num_c'], max_concepts=data_config['max_concepts'])
    else:
        raise ValueError(f"未知模型：{model_name}")
    train_loader = DataLoader(curtrain, batch_size=batch_size)
    valid_loader = DataLoader(curvalid, batch_size=batch_size)

    return train_loader, valid_loader
