import unittest
from copy import deepcopy

import torch
from torch.utils.data import DataLoader

from tinyllm.data.random_data import RandomTrainDataset
from tinyllm.model.demo_model import DemoModel
from tinyllm.utils.logger import LLMLogger
from tinyllm.utils.profiling import profile_step
from tinyllm.utils.seed import set_seed


class TestGradAccumulation(unittest.TestCase):
    def test_grad_accumulation(self):
        seed = 20261209
        set_seed(seed)

        layers = 10
        num_classes = 10

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model_std = DemoModel(layers, num_classes=num_classes).to(device)
        model_acc = deepcopy(model_std)

        batch_size = 32
        num_samples = 100

        micro_batch_size = 16
        num_accumulation_steps = batch_size // micro_batch_size

        dataset = RandomTrainDataset(
            num_samples=num_samples, feature_shape=(7, 10), num_classes=num_classes
        )
        loader_std = DataLoader(
            dataset, batch_size=batch_size, num_workers=1, drop_last=True
        )
        loader_acc = DataLoader(
            dataset, batch_size=micro_batch_size, num_workers=1, drop_last=True
        )

        optim_std = torch.optim.SGD(model_std.parameters(), lr=0.01)
        optim_acc = torch.optim.SGD(model_acc.parameters(), lr=0.01)
        optim_acc.zero_grad()

        logger = LLMLogger("TestDemoModel")

        def train_func_std(epoch):
            for enum, (data, label) in enumerate(loader_std):
                data, label = data.to(device), label.to(device)
                optim_std.zero_grad()
                pred_std = model_std(data)
                loss_std = torch.nn.functional.cross_entropy(pred_std, label)
                loss_std.backward()
                optim_std.step()

        def train_func_acc(epoch):
            optim_acc.zero_grad()
            for enum, (data, label) in enumerate(loader_acc):
                data, label = data.to(device), label.to(device)
                pred_acc = model_acc(data)
                loss_acc = torch.nn.functional.cross_entropy(pred_acc, label)
                loss_acc /= num_accumulation_steps
                loss_acc.backward()
                if (enum + 1) % num_accumulation_steps == 0:
                    optim_acc.step()
                    optim_acc.zero_grad()

        for epoch in range(4):
            train_func = train_func_std
            if epoch == 2:
                with profile_step(device=device):
                    train_func(epoch)
            else:
                train_func(epoch)

        for epoch in range(4):
            train_func = train_func_acc
            if epoch == 2:
                with profile_step(device=device):
                    train_func(epoch)
            else:
                train_func(epoch)

        for name, param in model_std.named_parameters():
            if param.requires_grad:
                std_param = param.detach()
                acc_param = model_acc.state_dict()[name].detach()
                eps = (std_param - acc_param).abs().max()
                self.assertLess(eps, 1e-6)
