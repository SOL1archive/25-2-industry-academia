from __future__ import annotations

import polars as pl

from .base import ProcessingStrategy


class ProxyFeaturesStrategy(ProcessingStrategy):
    name = "proxy_features"

    def build_lazyframe(self) -> pl.LazyFrame:
        table_specs = [
            ("student_worksheet", ["id", "student_id", "open_datetime", "solve_datetime"]),
            ("student_worksheet_scoring", ["student_worksheet_id", "worksheet_problem_id"]),
            ("worksheet_problem", ["id", "problem_id"]),
        ]
        tables = self._scan_tables(table_specs)
        student_worksheet_lf = tables["student_worksheet"]
        student_ws_scoring_lf = tables["student_worksheet_scoring"]
        worksheet_problem_lf = tables["worksheet_problem"]

        self._log("Computing problem reattempt metrics...")

        reattempt_rate_lf = (
            student_ws_scoring_lf.join(
                student_worksheet_lf.select(["id", "student_id"]),
                left_on="student_worksheet_id",
                right_on="id",
                how="inner",
                suffix="_worksheet",
            )
            .join(
                worksheet_problem_lf.select(["id", "problem_id"]),
                left_on="worksheet_problem_id",
                right_on="id",
                how="inner",
            )
            .group_by(["student_id", "problem_id"])
            .agg(pl.len().alias("attempt_count"))
            .group_by("student_id")
            .agg(
                [
                    pl.len().alias("unique_problems_attempted"),
                    pl.col("attempt_count")
                    .gt(1)
                    .sum()
                    .alias("problems_reattempted"),
                ]
            )
            .with_columns(
                pl.when(pl.col("unique_problems_attempted") > 0)
                .then(pl.col("problems_reattempted") / pl.col("unique_problems_attempted"))
                .otherwise(0.0)
                .alias("problem_reattempt_rate")
            )
            .with_columns(
                [
                    pl.col("unique_problems_attempted").cast(pl.Int64),
                    pl.col("problems_reattempted").cast(pl.Int64),
                    pl.col("problem_reattempt_rate").cast(pl.Float64),
                ]
            )
        )

        self._log("Computing dropout/gave-up metrics...")
        dropout_feature_lf = (
            student_worksheet_lf.filter(pl.col("open_datetime").is_not_null())
            .with_columns(
                pl.when(pl.col("solve_datetime").is_null())
                .then(1)
                .otherwise(0)
                .alias("gave_up_instance")
            )
            .group_by("student_id")
            .agg(
                [
                    pl.len().alias("opened_worksheets"),
                    pl.col("gave_up_instance").sum().alias("gave_up_instances"),
                    pl.col("gave_up_instance").max().alias("gave_up_flag_raw"),
                ]
            )
            .with_columns(
                pl.when(pl.col("opened_worksheets") > 0)
                .then(pl.col("gave_up_instances") / pl.col("opened_worksheets"))
                .otherwise(0.0)
                .alias("gave_up_ratio")
            )
            .with_columns(
                [
                    pl.col("opened_worksheets").cast(pl.Int64),
                    pl.col("gave_up_instances").cast(pl.Int64),
                    pl.col("gave_up_flag_raw").cast(pl.Int8).alias("gave_up_flag"),
                    pl.col("gave_up_ratio").cast(pl.Float64),
                ]
            )
            .drop("gave_up_flag_raw")
        )

        self._log("Merging proxy feature components...")
        proxy_features_lf = (
            reattempt_rate_lf.join(
                dropout_feature_lf, on="student_id", how="outer"
            ).with_columns(
                [
                    pl.col("problem_reattempt_rate").fill_null(0.0),
                    pl.col("unique_problems_attempted").fill_null(0).cast(pl.Int64),
                    pl.col("problems_reattempted").fill_null(0).cast(pl.Int64),
                    pl.col("opened_worksheets").fill_null(0).cast(pl.Int64),
                    pl.col("gave_up_instances").fill_null(0).cast(pl.Int64),
                    pl.col("gave_up_flag").fill_null(0).cast(pl.Int8),
                    pl.col("gave_up_ratio").fill_null(0.0).cast(pl.Float64),
                ]
            )
        )
        return proxy_features_lf


__all__ = ["ProxyFeaturesStrategy"]
