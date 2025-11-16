from __future__ import annotations

import polars as pl

from .base import ProcessingStrategy


class ChapterScoreStrategy(ProcessingStrategy):
    name = "chapter_scores"

    def build_lazyframe(self) -> pl.LazyFrame:
        table_specs = [
            ("student_worksheet", ["id", "student_id"]),
            ("student", ["ID", "academy_id", "SchoolType", "Grade"]),
            ("student_worksheet_scoring", ["student_worksheet_id", "worksheet_problem_id", "result"]),
            ("worksheet_problem", ["id", "problem_id"]),
            ("problem", ["id", "problem_concept_id", "level"]),
            ("problem_concept", ["id", "problem_curriculum_id"]),
            ("problem_curriculum_concept_cache", ["revision_id", "big_chapter_name"]),
        ]
        tables = self._scan_tables(table_specs)

        student_ws_lf = tables["student_worksheet"].rename({"id": "student_worksheet_key"})
        student_lf = tables["student"].rename({"ID": "student_key"})
        sw_scoring_lf = tables["student_worksheet_scoring"]
        worksheet_problem_lf = tables["worksheet_problem"].rename({"id": "worksheet_problem_key"})
        problem_lf = tables["problem"].rename({"id": "problem_key"})
        problem_concept_lf = tables["problem_concept"].rename({"id": "problem_concept_key"})
        pccc_lf = tables["problem_curriculum_concept_cache"]

        self._log("Joining worksheet/problem/chapter metadata...")
        merged = (
            sw_scoring_lf.join(
                student_ws_lf,
                left_on="student_worksheet_id",
                right_on="student_worksheet_key",
                how="inner",
            )
            .join(
                worksheet_problem_lf,
                left_on="worksheet_problem_id",
                right_on="worksheet_problem_key",
                how="inner",
            )
            .join(
                student_lf,
                left_on="student_id",
                right_on="student_key",
                how="inner",
            )
            .join(
                problem_lf,
                left_on="problem_id",
                right_on="problem_key",
                how="inner",
            )
            .join(
                problem_concept_lf,
                left_on="problem_concept_id",
                right_on="problem_concept_key",
                how="inner",
            )
            .join(
                pccc_lf,
                left_on="problem_curriculum_id",
                right_on="revision_id",
                how="inner",
            )
            .select(
                [
                    pl.col("student_id").alias("ID"),
                    pl.col("academy_id"),
                    pl.col("SchoolType"),
                    pl.col("Grade"),
                    pl.col("big_chapter_name"),
                    pl.col("level"),
                    pl.col("result"),
                ]
            )
            .filter((pl.col("SchoolType") == 2) & (pl.col("Grade") == 2))
            .drop(["academy_id", "SchoolType", "Grade"])
        )

        self._log("Aggregating chapter-level scores...")
        chapter_scores_lf = (
            merged.with_columns(
                [
                    (pl.col("result") == "CORRECT").cast(pl.Int8).alias("is_correct"),
                    (pl.col("result") == "WRONG").cast(pl.Int8).alias("is_wrong"),
                    (pl.col("result") == "UNKNOWN").cast(pl.Int8).alias("is_unknown"),
                ]
            )
            .group_by(["ID", "big_chapter_name", "level"])
            .agg(
                [
                    pl.sum("is_correct").alias("CORRECT"),
                    pl.sum("is_wrong").alias("WRONG"),
                    pl.sum("is_unknown").alias("UNKNOWN"),
                ]
            )
            .with_columns(
                (
                    pl.col("CORRECT")
                    / (
                        pl.col("CORRECT")
                        + pl.col("WRONG")
                        + pl.col("UNKNOWN")
                    )
                )
                .fill_null(0.0)
                .alias("correct_rate")
            )
            .with_columns(
                (pl.col("level") * pl.col("correct_rate")).alias("weighted_score")
            )
            .group_by(["big_chapter_name", "ID"])
            .agg(pl.sum("weighted_score").alias("chapter_score"))
            .sort(["big_chapter_name", "ID"])
        )
        return chapter_scores_lf


__all__ = ["ChapterScoreStrategy"]
