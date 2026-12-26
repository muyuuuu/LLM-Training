import unittest

import torch
from torch.utils.data import DataLoader

from tinyllm.data.random_data import RandomTrainDataset
from tinyllm.model.demo_model import DemoModel
from tinyllm.utils.logger import LLMLogger
from tinyllm.utils.profiling import profile_step
from tinyllm.utils.seed import set_seed


class TestDemoModel(unittest.TestCase):
    def test_independent_layers(self):
        model = DemoModel(layer_num=20, num_classes=10)
        layers = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
        self.assertEqual(len(layers), 20)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 2200)

    def test_demo_model(self):
        seed = 20261209
        set_seed(seed)

        layers = 10
        num_classes = 10

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model = DemoModel(layers, num_classes=num_classes).to(device)

        dataset = RandomTrainDataset(
            num_samples=100, feature_shape=(7, 10), num_classes=num_classes
        )
        loader = DataLoader(dataset, batch_size=32, num_workers=1, drop_last=True)

        optim = torch.optim.SGD(model.parameters(), lr=0.01)

        model.train()

        logger = LLMLogger("TestDemoModel")

        def train_func(epoch):
            for enum, (data, label) in enumerate(loader):
                data, label = data.to(device), label.to(device)
                optim.zero_grad()
                pred = model(data)
                loss = torch.nn.functional.cross_entropy(pred, label)
                loss.backward()
                optim.step()
            logger.info(f"Epoch {epoch} finished")

        for epoch in range(4):
            # warm up
            if 2 == epoch:
                with profile_step(device=device):
                    train_func(epoch)
            else:
                train_func(epoch)
