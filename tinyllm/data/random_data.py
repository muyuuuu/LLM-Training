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
        self._seed = seed

    def __iter__(self):
        gen = torch.Generator()
        gen.manual_seed(self._seed)
        for _ in range(self._num_samples):
            x = torch.randn(self._feature_shape, dtype=self._dtype, generator=gen)
            y = torch.randint(0, self._num_classes, (1,), generator=gen).squeeze(0)
            yield x, y


class RandomMultiRankDataset(IterableDataset):
    def __init__(
        self,
        dp_rank: int,
        dp_world_size: int,
        num_samples,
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
        self._dp_rank = dp_rank
        self._dp_world_size = dp_world_size
        self._seed = seed

    def __len__(self):
        return self._num_samples // self._dp_world_size

    def __iter__(self):
        gen = torch.Generator()
        gen.manual_seed(self._seed)

        for idx in range(self._num_samples):
            x = torch.randn(self._feature_shape, dtype=self._dtype, generator=gen)
            y = torch.randint(0, self._num_classes, (1,), generator=gen).squeeze(0)
            if idx % self._dp_world_size == self._dp_rank:
                yield x, y
