"""data_parser.py module"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np

import config.load_config
from core.data_container import Dataset

config = config.load_config.config


class ParseError(ValueError):
    """File does not follow expected layout"""


class DatasetParser:
    """Parses the CSV-like text format written by synthetic_data.py"""

    COMMENT_PREFIX = "#"
    LABEL_COLUMN = "label"

    def __init__(
        self,
        class_names: Sequence[str] = tuple(config.CLASS_NAMES),
        missing_tokens: Sequence[str] = ("", "nan", "NaN", "NA"),
    ) -> None:
        self.class_names = tuple(class_names)
        self._label_to_index = {name: i for i, name in enumerate(self.class_names)}
        self._missing_tokens = frozenset(missing_tokens)

    def parse(self, path: str | Path) -> Dataset:
        """Read path and return a Dataset object"""
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        metadata, header, data_lines = self._split_lines(lines)
        feature_names = self._feature_names_from_header(header)

        labels, rows = [], []
        for line_no, text in data_lines:
            label, values = self._parse_row(line_no, text, len(feature_names))
            labels.append(label)
            rows.append(values)

        dataset = Dataset(
            X=np.vstack(rows),
            y=np.asarray(labels, dtype=int),
            feature_names=feature_names,
            class_names=self.class_names,
            metadata=metadata,
        )
        return dataset

    def _split_lines(self, lines: Sequence[str]) -> tuple[dict, list[str], list[tuple[int, str]]]:
        """Separate metadata comments, the header and the numbered data lines"""
        metadata: dict[str, str] = {}
        header: Optional[list[str]] = None
        data_lines: list[tuple[int, str]] = []
        for line_no, raw in enumerate(lines, start=1):
            text = raw.strip()
            if not text:
                continue
            if text.startswith(self.COMMENT_PREFIX):
                self._read_metadata(text, metadata)
            elif header is None:
                header = [field_.strip() for field_ in text.split(",")]
            else:
                data_lines.append((line_no, text))
        if header is None:
            raise ParseError("file has no header line")
        return metadata, header, data_lines

    @staticmethod
    def _read_metadata(text: str, metadata: dict[str, str]) -> None:
        key, separator, value = text.lstrip("# ").partition(":")
        if separator:
            metadata[key.strip()] = value.strip()

    def _feature_names_from_header(self, header: Sequence[str]) -> tuple[str, ...]:
        if header[0] != self.LABEL_COLUMN:
            raise ParseError(f"first header field must be {self.LABEL_COLUMN!r}, got {header[0]!r}")
        return tuple(header[1:])

    def _parse_row(self, line_no: int, text: str, n_features: int) -> tuple[int, np.ndarray]:
        fields = [field_.strip() for field_ in text.split(",")]
        if len(fields) != n_features + 1:
            raise ParseError(f"line {line_no}: expected {n_features + 1} fields, got {len(fields)}")
        if fields[0] not in self._label_to_index:
            raise ParseError(f"line {line_no}: unknown label {fields[0]!r}")
        values = np.array([self._parse_value(line_no, token) for token in fields[1:]])
        return self._label_to_index[fields[0]], values

    def _parse_value(self, line_no: int, token: str) -> float:
        if token in self._missing_tokens:
            return np.nan
        try:
            return float(token)
        except ValueError as error:
            raise ParseError(f"line {line_no}: cannot convert {token!r} to float") from error
