from __future__ import annotations

import polars as pl

from .base import ProcessingStrategy
from .database import DatabaseProcessingStrategy


class StopRateStrategy(ProcessingStrategy):
    name = "stop_rate"

    def build_lazyframe(self) -> pl.LazyFrame:
        table_specs = [
            (
                "student_worksheet",
                ["student_id", "open_datetime", "solve_datetime"],
            ),
        ]
        tables = self._scan_tables(table_specs)
        sw = tables["student_worksheet"]

        self._log("Calculating per-student stop/persistence metrics from worksheets...")
        metrics = (
            sw.with_columns(
                [
                    pl.when(pl.col("open_datetime").is_not_null())
                    .then(1)
                    .otherwise(0)
                    .alias("opened_flag"),
                    pl.when(
                        pl.col("open_datetime").is_not_null()
                        & pl.col("solve_datetime").is_null()
                    )
                    .then(1)
                    .otherwise(0)
                    .alias("stopped_flag"),
                ]
            )
            .group_by("student_id")
            .agg(
                [
                    pl.sum("opened_flag").alias("worksheets_opened"),
                    pl.sum("stopped_flag").alias("worksheets_stopped"),
                ]
            )
            .with_columns(
                [
                    (
                        pl.col("worksheets_stopped")
                        / pl.col("worksheets_opened").replace(0, None)
                    )
                    .fill_null(0.0)
                    .alias("stop_rate"),
                ]
            )
            .with_columns((1 - pl.col("stop_rate")).alias("persistence"))
            .select(
                [
                    pl.col("student_id").alias("ID"),
                    "worksheets_opened",
                    "worksheets_stopped",
                    "stop_rate",
                    "persistence",
                ]
            )
            .sort("ID")
        )
        return metrics


class StopRateDbStrategy(DatabaseProcessingStrategy):
    name = "stop_rate"

    def build_frame(self) -> pl.DataFrame:
        def build_query(filter_clause: str) -> str:
            return f"""
        WITH worksheet_stats AS (
            SELECT
                student_id,
                SUM(CASE WHEN open_datetime IS NOT NULL THEN 1 ELSE 0 END) AS worksheets_opened,
                SUM(
                    CASE
                        WHEN open_datetime IS NOT NULL AND solve_datetime IS NULL THEN 1
                        ELSE 0
                    END
                ) AS worksheets_stopped
            FROM student_worksheet
            WHERE student_id IN {filter_clause}
            GROUP BY student_id
        )
        SELECT
            student_id AS ID,
            worksheets_opened,
            worksheets_stopped,
            COALESCE(worksheets_stopped / NULLIF(worksheets_opened, 0), 0) AS stop_rate,
            COALESCE(1 - worksheets_stopped / NULLIF(worksheets_opened, 0), 1) AS persistence
        FROM worksheet_stats
        ORDER BY student_id;
            """

        batches: list[pl.DataFrame] = []
        for batch in self._student_batches():
            filter_clause = self._student_filter(batch)
            self._log(f"Processing stop_rate for {len(batch)} students")
            query = build_query(filter_clause)
            df = self._execute_query(query)
            if not df.is_empty():
                batches.append(df)

        if not batches:
            return pl.DataFrame(
                {
                    "ID": pl.Series([], dtype=pl.Int64),
                    "worksheets_opened": pl.Series([], dtype=pl.Int64),
                    "worksheets_stopped": pl.Series([], dtype=pl.Int64),
                    "stop_rate": pl.Series([], dtype=pl.Float64),
                    "persistence": pl.Series([], dtype=pl.Float64),
                }
            )

        return pl.concat(batches, how="vertical").sort("ID")


__all__ = ["StopRateStrategy", "StopRateDbStrategy"]
