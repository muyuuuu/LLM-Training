import torch.nn as nn


class DataParallel(nn.Module):
    def __init__(self, module):
        super(DataParallel, self).__init__()
        self._module = module

    def forward(self, input, *args, **kwargs):
        return self._module(input, *args, **kwargs)
