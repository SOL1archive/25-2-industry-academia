from __future__ import annotations

import polars as pl

from .base import ProcessingStrategy
from .database import DatabaseProcessingStrategy


QUERY = """
SELECT
    spv.student_id,
    spv.problem_level,
    spv.result
FROM target_students ts
JOIN student_problem_view spv
  ON ts.student_id = spv.student_id
"""


class StudentProblemViewStrategy(ProcessingStrategy):
    name = "student_problem_view"

    def build_lazyframe(self) -> pl.LazyFrame:
        table_specs = [
            ("target_students", ["student_id"]),
            ("student_problem_view", ["student_id", "problem_level", "result"]),
        ]
        tables = self._scan_tables(table_specs)
        ts = tables["target_students"]
        spv = tables["student_problem_view"]
        return (
            ts.join(spv, on="student_id", how="inner")
            .select(
                [
                    pl.col("student_id").alias("student_id"),
                    pl.col("problem_level"),
                    pl.col("result"),
                ]
            )
            .sort(["student_id", "problem_level"])
        )


class StudentProblemViewDbStrategy(DatabaseProcessingStrategy):
    name = "student_problem_view"

    def build_frame(self) -> pl.DataFrame:
        self._log("Downloading student_problem_view via database query...")
        df = self._execute_query(QUERY)
        if df.is_empty():
            return df
        return df.sort(["student_id", "problem_level"])


__all__ = ["StudentProblemViewStrategy", "StudentProblemViewDbStrategy"]
