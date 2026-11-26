"""Data Splitting Module. Provides an option to achieve a Train/Validation/Test split."""

from dataclasses import dataclass

import numpy as np

from core.data_container import Dataset


@dataclass(frozen=True, eq=False)
class DataSplit:
    train: Dataset
    validation: Dataset
    test: Dataset

    def sizes(self) -> dict[str, int]:
        return {
            "train": len(self.train),
            "validation": len(self.validation),
            "test": len(self.test),
        }


class DataSplitter:
    """Splits data into three parts train / validation / test split.
    Randomly, using the seed,
    or, if stratify==True, cut in a way that preserves the original
    class proportion for each of the parts."""

    def __init__(
        self,
        validation_fraction: float = 0.2,
        test_fraction: float = 0.2,
        seed: int = 0,
        stratify: bool = True,
    ) -> None:
        fractions_acceptable = (
            0 < validation_fraction < 1
            and 0 < test_fraction < 1
            and validation_fraction + test_fraction < 1
        )
        if not fractions_acceptable:
            raise ValueError("fractions must be in (0, 1) and sum to less than 1")
        self.validation_fraction = validation_fraction
        self.test_fraction = test_fraction
        self.seed = seed
        self.stratify = stratify

    def split(self, dataset: Dataset) -> DataSplit:
        rng = np.random.default_rng(self.seed)
        if not self.stratify:
            index_array_shuffled = rng.permutation(np.arange(dataset.n_samples))
            train_indices, validation_indices, test_indices = self._cut_shuffled_array(
                index_array_shuffled
            )
        else:
            train_indices, validation_indices, test_indices = [], [], []

            for label in np.unique(dataset.y):
                class_indices = np.flatnonzero(dataset.y == label)
                shuffled_indices = rng.permutation(class_indices)

                train_block, validation_block, test_block = self._cut_shuffled_array(
                    shuffled_indices
                )
                train_indices.append(train_block)
                validation_indices.append(validation_block)
                test_indices.append(test_block)
        return DataSplit(
            dataset.subset(np.concatenate(train_indices).astype(int)),
            dataset.subset(np.concatenate(validation_indices).astype(int)),
            dataset.subset(np.concatenate(test_indices).astype(int)),
        )

    def _cut_shuffled_array(
        self, shuffled: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cut one shuffled index array into (train, validation, test)."""
        n_test = int(round(len(shuffled) * self.test_fraction))
        n_val = int(round(len(shuffled) * self.validation_fraction))
        return shuffled[n_test + n_val :], shuffled[n_test : n_test + n_val], shuffled[:n_test]
