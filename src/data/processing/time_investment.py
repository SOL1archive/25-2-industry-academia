from __future__ import annotations

import polars as pl

from .base import ProcessingStrategy
from .database import DatabaseProcessingStrategy


TIME_SLOPE_QUERY = """
WITH worksheet_times AS (
    SELECT
        sw.id AS student_worksheet_id,
        sw.student_id,
        GREATEST(
            TIMESTAMPDIFF(SECOND, sw.open_datetime, sw.solve_datetime),
            1
        ) AS total_duration_sec,
        COUNT(*) OVER (PARTITION BY sw.id) AS worksheet_problem_count
    FROM student_worksheet sw
    WHERE sw.open_datetime IS NOT NULL
      AND sw.solve_datetime IS NOT NULL
),
problem_times AS (
    SELECT
        sw.student_id,
        p.level AS problem_level,
        LN(
            GREATEST(
                wt.total_duration_sec / NULLIF(wt.worksheet_problem_count, 0),
                1
            )
        ) AS ln_time
    FROM student_worksheet_scoring sws
    JOIN worksheet_times wt
      ON wt.student_worksheet_id = sws.student_worksheet_id
    JOIN student_worksheet sw
      ON sw.id = sws.student_worksheet_id
    JOIN worksheet_problem wp
      ON wp.id = sws.worksheet_problem_id
    JOIN problem p
      ON p.id = wp.problem_id
),
level_shares AS (
    SELECT
        student_id,
        problem_level,
        ln_time,
        problem_level / NULLIF(SUM(problem_level) OVER (PARTITION BY student_id), 0) AS share
    FROM problem_times
),
stats AS (
    SELECT
        student_id,
        COUNT(*) AS n_obs,
        SUM(share) AS sum_share,
        SUM(ln_time) AS sum_ln,
        SUM(share * ln_time) AS sum_share_ln,
        SUM(ln_time * ln_time) AS sum_ln_sq
    FROM level_shares
    GROUP BY student_id
)
SELECT
    student_id,
    (
        sum_share_ln - (sum_share * sum_ln) / NULLIF(n_obs, 0)
    ) / NULLIF(
        sum_ln_sq - (sum_ln * sum_ln) / NULLIF(n_obs, 0),
        0
    ) AS slope_beta
FROM stats;
"""


AVG_WORKSHEET_DURATION_QUERY = """
WITH worksheet_durations AS (
    SELECT
        student_id,
        id AS student_worksheet_id,
        TIMESTAMPDIFF(SECOND, open_datetime, solve_datetime) AS duration_sec
    FROM student_worksheet
    WHERE open_datetime IS NOT NULL
      AND solve_datetime IS NOT NULL
),
aggregated AS (
    SELECT
        student_id,
        COUNT(*) AS worksheet_count,
        SUM(duration_sec) AS total_duration_sec
    FROM worksheet_durations
    GROUP BY student_id
)
SELECT
    student_id,
    total_duration_sec / NULLIF(worksheet_count, 0) AS avg_duration_sec
FROM aggregated;
"""


class TimeSlopeStrategy(ProcessingStrategy):
    name = "time_slope"

    def build_lazyframe(self) -> pl.LazyFrame:
        table_specs = [
            ("student_worksheet", ["id", "student_id", "open_datetime", "solve_datetime"]),
            ("student_worksheet_scoring", ["student_worksheet_id", "worksheet_problem_id"]),
            ("worksheet_problem", ["id", "problem_id"]),
            ("problem", ["id", "level"]),
        ]
        tables = self._scan_tables(table_specs)

        sw = tables["student_worksheet"].filter(
            pl.col("open_datetime").is_not_null() & pl.col("solve_datetime").is_not_null()
        ).with_columns(
            (
                (pl.col("solve_datetime") - pl.col("open_datetime"))
                .dt.total_seconds()
                .clip_min(1)
            ).alias("duration_sec")
        )

        sw_counts = tables["student_worksheet_scoring"].group_by("student_worksheet_id").len().rename(
            {"len": "problem_count"}
        )

        worksheet_durations = sw.join(
            sw_counts, left_on="id", right_on="student_worksheet_id", how="inner"
        ).with_columns(
            (
                pl.col("duration_sec") / pl.col("problem_count").clip_min(1)
            ).alias("time_per_problem")
        )

        worksheet_problem_lf = tables["worksheet_problem"].rename({"id": "worksheet_problem_id"})
        problem_lf = tables["problem"].rename({"id": "problem_id"})

        problems = (
            tables["student_worksheet_scoring"]
            .join(
                worksheet_durations.select(
                    ["id", "student_id", "time_per_problem"]
                ),
                left_on="student_worksheet_id",
                right_on="id",
                how="inner",
            )
            .join(
                worksheet_problem_lf.select(["worksheet_problem_id", "problem_id"]),
                on="worksheet_problem_id",
                how="inner",
            )
            .join(
                problem_lf.select(["problem_id", "level"]),
                on="problem_id",
                how="inner",
            )
            .with_columns(
                [
                    pl.col("time_per_problem").clip_min(1).log().alias("ln_time"),
                ]
            )
            .rename({"level": "problem_level"})
        )

        problems = problems.with_columns(
            pl.col("problem_level")
            .sum()
            .over("student_id")
            .alias("level_sum")
        ).with_columns(
            (pl.col("problem_level") / pl.col("level_sum").clip_min(1)).alias("share")
        )

        stats = problems.group_by("student_id").agg(
            [
                pl.count().alias("n_obs"),
                pl.sum("share").alias("sum_share"),
                pl.sum("ln_time").alias("sum_ln"),
                pl.sum(pl.col("share") * pl.col("ln_time")).alias("sum_share_ln"),
                pl.sum(pl.col("ln_time") ** 2).alias("sum_ln_sq"),
            ]
        )

        return (
            stats.with_columns(
                [
                    (
                        pl.col("sum_share_ln")
                        - (pl.col("sum_share") * pl.col("sum_ln")) / pl.col("n_obs")
                    ).alias("numer"),
                    (
                        pl.col("sum_ln_sq")
                        - (pl.col("sum_ln") * pl.col("sum_ln")) / pl.col("n_obs")
                    ).alias("denom"),
                ]
            )
            .with_columns(
                pl.when(pl.col("denom") == 0)
                .then(None)
                .otherwise(pl.col("numer") / pl.col("denom"))
                .fill_null(0.0)
                .alias("slope_beta")
            )
            .select(["student_id", "slope_beta"])
            .sort("student_id")
        )


class TimeSlopeDbStrategy(DatabaseProcessingStrategy):
    name = "time_slope"

    def build_frame(self) -> pl.DataFrame:
        self._log("Computing time-per-difficulty slope via SQL regression query...")
        df = self._execute_query(TIME_SLOPE_QUERY)
        return df.sort("student_id") if not df.is_empty() else df


class WorksheetAvgDurationStrategy(ProcessingStrategy):
    name = "worksheet_avg_duration"

    def build_lazyframe(self) -> pl.LazyFrame:
        table_specs = [
            ("student_worksheet", ["id", "student_id", "open_datetime", "solve_datetime"]),
        ]
        tables = self._scan_tables(table_specs)

        durations = tables["student_worksheet"].with_columns(
            (
                (pl.col("solve_datetime") - pl.col("open_datetime"))
                .dt.total_seconds()
            ).alias("duration_sec")
        ).filter(pl.col("duration_sec").is_not_null())

        return (
            durations.group_by("student_id")
            .agg(pl.mean("duration_sec").alias("avg_duration_sec"))
            .sort("student_id")
        )


class WorksheetAvgDurationDbStrategy(DatabaseProcessingStrategy):
    name = "worksheet_avg_duration"

    def build_frame(self) -> pl.DataFrame:
        self._log("Computing average worksheet duration per student...")
        df = self._execute_query(AVG_WORKSHEET_DURATION_QUERY)
        return df.sort("student_id") if not df.is_empty() else df


__all__ = [
    "TimeSlopeStrategy",
    "TimeSlopeDbStrategy",
    "WorksheetAvgDurationStrategy",
    "WorksheetAvgDurationDbStrategy",
]
