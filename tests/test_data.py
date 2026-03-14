import numpy as np
import pytest

from christorch.data import (
    ConcatDataset,
    DataLoader,
    Dataset,
    RandomSampler,
    SequentialSampler,
    Subset,
    TensorDataset,
    default_collate,
    random_split,
)
from christorch.tensor import Tensor


class DictDataset(Dataset):
    def __init__(self, n: int):
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int):
        return {'x': Tensor([index, index + 1]), 'y': index % 2}


def test_tensordataset_len_and_getitem():
    x = Tensor(np.arange(12).reshape(6, 2))
    y = Tensor(np.arange(6))
    dataset = TensorDataset(x, y)

    assert len(dataset) == 6
    sample_x, sample_y = dataset[3]
    np.testing.assert_array_equal(sample_x.data, np.array([6, 7]))
    np.testing.assert_array_equal(sample_y.data, np.array(3))


def test_tensordataset_requires_same_first_dim():
    x = Tensor(np.arange(8).reshape(4, 2))
    y = Tensor(np.arange(5))

    with pytest.raises(ValueError):
        TensorDataset(x, y)


def test_default_collate_with_tuple_of_tensors():
    batch = [
        (Tensor([1.0, 2.0]), Tensor(0)),
        (Tensor([3.0, 4.0]), Tensor(1)),
    ]
    x, y = default_collate(batch)

    np.testing.assert_allclose(x.data, np.array([[1.0, 2.0], [3.0, 4.0]]))
    np.testing.assert_allclose(y.data, np.array([0, 1]))


def test_default_collate_with_dict():
    batch = [DictDataset(2)[0], DictDataset(2)[1]]
    out = default_collate(batch)

    assert set(out.keys()) == {'x', 'y'}
    np.testing.assert_allclose(out['x'].data, np.array([[0, 1], [1, 2]]))
    np.testing.assert_allclose(out['y'].data, np.array([0, 1]))


def test_dataloader_batching_and_drop_last():
    x = Tensor(np.arange(10).reshape(5, 2))
    y = Tensor(np.arange(5))
    dataset = TensorDataset(x, y)

    loader = DataLoader(dataset, batch_size=2, shuffle=False, drop_last=False)
    batches = list(loader)
    assert len(loader) == 3
    assert len(batches) == 3
    np.testing.assert_allclose(batches[-1][0].data, np.array([[8, 9]]))
    np.testing.assert_allclose(batches[-1][1].data, np.array([4]))

    loader_drop = DataLoader(dataset, batch_size=2, shuffle=False, drop_last=True)
    assert len(loader_drop) == 2
    assert len(list(loader_drop)) == 2


def test_dataloader_with_explicit_sampler():
    x = Tensor(np.arange(12).reshape(6, 2))
    y = Tensor(np.arange(6))
    dataset = TensorDataset(x, y)
    sampler = RandomSampler(dataset, seed=123)
    loader = DataLoader(dataset, batch_size=3, sampler=sampler)

    all_targets = []
    for _, batch_y in loader:
        all_targets.extend(batch_y.data.tolist())
    assert sorted(all_targets) == [0, 1, 2, 3, 4, 5]


def test_dataloader_rejects_shuffle_with_sampler():
    x = Tensor(np.arange(8).reshape(4, 2))
    dataset = TensorDataset(x)
    sampler = SequentialSampler(dataset)

    with pytest.raises(ValueError):
        DataLoader(dataset, batch_size=2, shuffle=True, sampler=sampler)


def test_subset_and_random_split():
    x = Tensor(np.arange(20).reshape(10, 2))
    dataset = TensorDataset(x)

    subset = Subset(dataset, [1, 3, 5])
    assert len(subset) == 3
    np.testing.assert_allclose(subset[2][0].data, np.array([10, 11]))

    train, val = random_split(dataset, [0.8, 0.2], seed=7)
    assert len(train) == 8
    assert len(val) == 2

    train2, val2 = random_split(dataset, [8, 2], seed=7)
    assert train.indices == train2.indices
    assert val.indices == val2.indices


def test_concat_dataset():
    d1 = TensorDataset(Tensor(np.array([[1], [2]])))
    d2 = TensorDataset(Tensor(np.array([[3], [4], [5]])))
    combined = ConcatDataset([d1, d2])

    assert len(combined) == 5
    np.testing.assert_allclose(combined[0][0].data, np.array([1]))
    np.testing.assert_allclose(combined[4][0].data, np.array([5]))
