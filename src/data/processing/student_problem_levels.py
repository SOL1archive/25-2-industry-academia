from __future__ import annotations

import polars as pl

from .database import DatabaseProcessingStrategy


DETAILED_QUERY = """
WITH filtered_students AS (
    SELECT ID AS student_id
    FROM student
    WHERE SchoolType = 2
      AND Grade = 2
)
SELECT
    spv.student_id,
    spv.SchoolType,
    spv.student_grade,
    p.id AS problem_id,
    spv.problem_level,
    spv.result,
    CASE
        WHEN pw.problem_id IS NOT NULL THEN 'public'
        WHEN cw.problem_id IS NOT NULL THEN 'custom'
        WHEN swp.problem_id IS NOT NULL THEN 'school'
        ELSE 'unknown'
    END AS source
FROM filtered_students fs
JOIN student_problem_view spv
    ON fs.student_id = spv.student_id
JOIN worksheet_problem wp
    ON spv.problem_level = spv.problem_level
JOIN problem p
    ON wp.problem_id = p.id
LEFT JOIN public_workbook_problem pw
    ON pw.problem_id = p.id
LEFT JOIN custom_workbook_problem cw
    ON cw.problem_id = p.id
LEFT JOIN school_workbook_problem swp
    ON swp.problem_id = p.id;
"""

AVG_LEVEL_QUERY = """
WITH filtered_students AS (
    SELECT ID AS student_id
    FROM student
    WHERE SchoolType = 2
      AND Grade = 2
),
student_problem_levels AS (
    SELECT
        spv.student_id,
        spv.SchoolType,
        spv.student_grade,
        p.id AS problem_id,
        spv.problem_level,
        spv.result,
        CASE
            WHEN pw.problem_id IS NOT NULL THEN 'public'
            WHEN cw.problem_id IS NOT NULL THEN 'custom'
            WHEN swp.problem_id IS NOT NULL THEN 'school'
            ELSE 'unknown'
        END AS source
    FROM filtered_students fs
    JOIN student_problem_view spv
        ON fs.student_id = spv.student_id
    JOIN worksheet_problem wp
        ON spv.problem_level = spv.problem_level
    JOIN problem p
        ON wp.problem_id = p.id
    LEFT JOIN public_workbook_problem pw
        ON pw.problem_id = p.id
    LEFT JOIN custom_workbook_problem cw
        ON cw.problem_id = p.id
    LEFT JOIN school_workbook_problem swp
        ON swp.problem_id = p.id
)
SELECT
    student_id,
    AVG(problem_level) AS avg_level
FROM student_problem_levels
GROUP BY student_id;
"""

AVG_BY_SOURCE_QUERY = """
WITH filtered_students AS (
    SELECT ID AS student_id
    FROM student
    WHERE SchoolType = 2
      AND Grade = 2
),
student_problem_levels AS (
    SELECT
        spv.student_id,
        spv.SchoolType,
        spv.student_grade,
        p.id AS problem_id,
        spv.problem_level,
        spv.result,
        CASE
            WHEN pw.problem_id IS NOT NULL THEN 'public'
            WHEN cw.problem_id IS NOT NULL THEN 'custom'
            WHEN swp.problem_id IS NOT NULL THEN 'school'
            ELSE 'unknown'
        END AS source
    FROM filtered_students fs
    JOIN student_problem_view spv
        ON fs.student_id = spv.student_id
    JOIN worksheet_problem wp
        ON spv.problem_level = spv.problem_level
    JOIN problem p
        ON wp.problem_id = p.id
    LEFT JOIN public_workbook_problem pw
        ON pw.problem_id = p.id
    LEFT JOIN custom_workbook_problem cw
        ON cw.problem_id = p.id
    LEFT JOIN school_workbook_problem swp
        ON swp.problem_id = p.id
)
SELECT
    student_id,
    source,
    AVG(problem_level) AS avg_level_by_source
FROM student_problem_levels
GROUP BY student_id, source;
"""


class StudentProblemLevelsDbStrategy(DatabaseProcessingStrategy):
    name = "student_problem_levels"

    def build_frame(self) -> pl.DataFrame:
        self._log("Downloading detailed student_problem_levels data...")
        df = self._execute_query(DETAILED_QUERY)
        return df if df.is_empty() else df.sort(["student_id", "problem_id"])


class StudentLevelAvgDbStrategy(DatabaseProcessingStrategy):
    name = "student_level_avg"

    def build_frame(self) -> pl.DataFrame:
        self._log("Downloading student_level_avg aggregates...")
        df = self._execute_query(AVG_LEVEL_QUERY)
        return df.sort("student_id") if not df.is_empty() else df


class StudentLevelAvgBySourceDbStrategy(DatabaseProcessingStrategy):
    name = "student_level_avg_by_source"

    def build_frame(self) -> pl.DataFrame:
        self._log("Downloading student_level_avg_by_source aggregates...")
        df = self._execute_query(AVG_BY_SOURCE_QUERY)
        return df.sort(["student_id", "source"]) if not df.is_empty() else df


__all__ = [
    "StudentProblemLevelsDbStrategy",
    "StudentLevelAvgDbStrategy",
    "StudentLevelAvgBySourceDbStrategy",
]
