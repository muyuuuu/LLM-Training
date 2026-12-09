import torch
from torch.utils.data import IterableDataset


class RandomTrainDataset(IterableDataset):
    def __init__(
        self,
        num_samples: int,
        feature_shape: tuple[int, ...],
        num_classes: int = 10,
        dtype: torch.dtype = torch.float32,
        seed: int = 42,
    ):
        super().__init__()
        self._num_samples = num_samples
        self._feature_shape = feature_shape
        self._num_classes = num_classes
        self._dtype = dtype

        self._gen = torch.Generator()
        self._gen.manual_seed(seed)

    def __iter__(self):
        for _ in range(self._num_samples):
            x = torch.randn(self._feature_shape, dtype=self._dtype, generator=self._gen)
            y = torch.randint(0, self._num_classes, (1,), generator=self._gen).squeeze(0)
            yield x, y
