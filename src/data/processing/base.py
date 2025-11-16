from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable, Sequence

import polars as pl
from tqdm.auto import tqdm

from ..load_config import ProcessingConfig


class ProcessingStrategy(ABC):
    """Base interface for streaming transformations built on top of Parquet dumps."""

    name: str = "processing_strategy"

    def __init__(self, config: ProcessingConfig):
        self.config = config
        self.dataset_dir = config.dataset_dir
        self._sampling_tables = set(config.sampling.tables)
        self._ensure_dataset_dir()
        self._log(
            f"Initialized (dataset={self.dataset_dir}, streaming_collect={self.config.streaming_collect})"
        )

    def _log(self, message: str) -> None:
        print(f"[{self.name}] {message}")

    def _ensure_dataset_dir(self) -> None:
        if not self.dataset_dir.exists():
            raise FileNotFoundError(
                f"Dataset directory '{self.dataset_dir}' does not exist."
            )

    def _table_path(self, table_name: str) -> Path:
        return self.dataset_dir / f"{table_name}.parquet"

    def _scan_table(
        self,
        table_name: str,
        columns: Iterable[str] | None = None,
    ) -> pl.LazyFrame:
        path = self._table_path(table_name)
        if not path.exists():
            raise FileNotFoundError(f"Required table '{table_name}' not found at {path}")
        lf = pl.scan_parquet(path)
        if columns is not None:
            lf = lf.select(columns)
        return self._apply_sampling(lf, table_name)

    def _scan_tables(
        self, table_specs: Sequence[tuple[str, list[str]]]
    ) -> dict[str, pl.LazyFrame]:
        tables: dict[str, pl.LazyFrame] = {}
        for table_name, columns in tqdm(
            table_specs,
            desc=f"{self.name}: scanning tables",
            leave=False,
        ):
            tables[table_name] = self._scan_table(table_name, columns)
        return tables

    def _apply_sampling(self, lf: pl.LazyFrame, table_name: str) -> pl.LazyFrame:
        options = self.config.sampling
        if not options.enabled:
            return lf
        if self._sampling_tables and table_name not in self._sampling_tables:
            return lf
        if options.row_limit is not None:
            lf = lf.limit(options.row_limit)
        if options.fraction is not None:
            sample_kwargs = dict(
                fraction=options.fraction,
                with_replacement=False,
                shuffle=True,
                seed=options.seed,
            )
            if hasattr(lf, "sample"):
                lf = lf.sample(**sample_kwargs)
            else:
                sampled_df = lf.collect(streaming=True).sample(**sample_kwargs)
                lf = sampled_df.lazy()
        return lf

    def _materialize(self, lf: pl.LazyFrame) -> Path:
        output_path = (
            self.config.output_path
            if self.config.output_path is not None
            else self.dataset_dir / f"{self.name}.parquet"
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if self.config.streaming_collect:
            lf.sink_parquet(str(output_path), compression=self.config.compression)
        else:
            df = lf.collect()
            df.write_parquet(output_path, compression=self.config.compression)
        return output_path

    def _preview(self, path: Path) -> None:
        if self.config.preview_rows <= 0:
            return
        preview = (
            pl.scan_parquet(str(path))
            .head(self.config.preview_rows)
            .collect()
        )
        print(preview)

    def run(self) -> Path:
        self._log("Building lazy computation graph...")
        lf = self.build_lazyframe()
        self._log("Materializing output...")
        output_path = self._materialize(lf)
        print(f"[{self.name}] wrote {output_path}")
        self._preview(output_path)
        return output_path

    @abstractmethod
    def build_lazyframe(self) -> pl.LazyFrame:
        """Return the lazy Polars plan that should be materialized."""


__all__ = ["ProcessingStrategy"]
