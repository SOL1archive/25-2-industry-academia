from __future__ import annotations

import polars as pl

from .base import ProcessingStrategy


class RetryReviewStrategy(ProcessingStrategy):
    """
    Computes two student-level features in one pass:
    - retry_cnt: total extra attempts beyond the first per problem (sum over problems)
    - reviewing_rate: ratio of problems attempted more than once to all attempted problems
    """

    name = "retry_review"

    def build_lazyframe(self) -> pl.LazyFrame:
        table_specs = [
            ("student_worksheet", ["id", "student_id"]),
            ("student_worksheet_scoring", ["student_worksheet_id", "worksheet_problem_id"]),
            ("worksheet_problem", ["id", "problem_id"]),
        ]
        tables = self._scan_tables(table_specs)
        student_worksheet_lf = tables["student_worksheet"]
        student_ws_scoring_lf = tables["student_worksheet_scoring"]
        worksheet_problem_lf = tables["worksheet_problem"]

        self._log("Computing per-student problem attempt stats for retry/review features...")
        attempt_stats_lf = (
            student_ws_scoring_lf
            .join(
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
        )

        retry_review_lf = (
            attempt_stats_lf
            .group_by("student_id")
            .agg(
                [
                    pl.len().alias("unique_problems_attempted"),
                    pl.col("attempt_count").gt(1).sum().alias("problems_reattempted"),
                    (pl.col("attempt_count") - 1)
                    .clip_min(0)
                    .sum()
                    .alias("retry_cnt"),
                ]
            )
            .with_columns(
                pl.when(pl.col("unique_problems_attempted") > 0)
                .then(pl.col("problems_reattempted") / pl.col("unique_problems_attempted"))
                .otherwise(0.0)
                .alias("reviewing_rate")
            )
            .with_columns(
                [
                    pl.col("unique_problems_attempted").cast(pl.Int64),
                    pl.col("problems_reattempted").cast(pl.Int64),
                    pl.col("retry_cnt").cast(pl.Int64),
                    pl.col("reviewing_rate").cast(pl.Float64),
                ]
            )
        )

        return retry_review_lf


__all__ = ["RetryReviewStrategy"]
