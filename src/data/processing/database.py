from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable, Iterator, List

import polars as pl
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine

from ..load_config import ProcessingConfig


class DatabaseProcessingStrategy(ABC):
    name: str = "database_processing"
    target_school_type: int = 2
    target_grade: int = 2

    def __init__(self, config: ProcessingConfig):
        if not config.database_url:
            raise ValueError(
                f"[{self.name}] database_url is required when using live database processing."
            )
        self.config = config
        self.dataset_dir = config.dataset_dir
        self.engine: Engine = create_engine(
            config.database_url,
            connect_args=config.connect_args,
            pool_pre_ping=True,
        )
        self._student_school_type_column, self._student_grade_column = (
            self._detect_student_columns()
        )
        self.batch_size = max(1, config.batch_size)
        self.in_clause_limit = max(1, config.in_clause_limit)
        self._log(
            f"Initialized (database={config.database_url}, batch_size={self.batch_size}, in_clause_limit={self.in_clause_limit}, output_dir={self.dataset_dir})"
        )

    def _log(self, message: str) -> None:
        print(f"[{self.name}] {message}")

    def _execute_query(
        self,
        query: str,
        params: dict | None = None,
    ) -> pl.DataFrame:
        self._log("Executing SQL...")
        with self.engine.connect() as connection:
            import pandas as pd  # type: ignore

            pdf = pd.read_sql(text(query), connection, params=params)
            return pl.from_pandas(pdf)

    def _fetch_student_batch(self, last_id: int) -> list[int]:
        school_col = self._student_school_type_column
        grade_col = self._student_grade_column
        query = f"""
        SELECT id
        FROM student
        WHERE id > :last_id
          AND `{school_col}` = :school_type
          AND `{grade_col}` = :grade
        ORDER BY id
        LIMIT :batch_size;
        """
        df = self._execute_query(
            query,
            {
                "last_id": last_id,
                "batch_size": self.batch_size,
                "school_type": self.target_school_type,
                "grade": self.target_grade,
            },
        )
        if df.is_empty():
            return []
        return df["id"].cast(pl.Int64).to_list()

    def _student_batches(self) -> Iterator[List[int]]:
        last_id = 0
        while True:
            batch = self._fetch_student_batch(last_id)
            if not batch:
                break
            yield batch
            last_id = batch[-1]

    def _student_filters(self, batch: List[int]) -> Iterator[str]:
        for i in range(0, len(batch), self.in_clause_limit):
            chunk = batch[i : i + self.in_clause_limit]
            ids = ",".join(str(val) for val in chunk)
            yield f"({ids})"

    def _materialize(self, df: pl.DataFrame) -> Path:
        output_path = (
            self.config.output_path
            if self.config.output_path is not None
            else self.dataset_dir / f"{self.name}.parquet"
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self._log(f"Writing parquet to {output_path}...")
        df.write_parquet(output_path, compression=self.config.compression)
        return output_path

    def _preview(self, path: Path) -> None:
        if self.config.preview_rows <= 0:
            return
        preview = (
            pl.read_parquet(str(path))
            .head(self.config.preview_rows)
        )
        print(preview)

    def run(self) -> Path:
        df = self.build_frame()
        path = self._materialize(df)
        self._preview(path)
        return path

    def _detect_student_columns(self) -> tuple[str, str]:
        inspector = inspect(self.engine)
        columns = inspector.get_columns("student")
        name_map = {col["name"].lower(): col["name"] for col in columns}
        school_col = name_map.get("school_type") or name_map.get("schooltype")
        grade_col = name_map.get("grade")
        if school_col is None:
            raise KeyError("student table does not contain a school_type column")
        if grade_col is None:
            raise KeyError("student table does not contain a grade column")
        return school_col, grade_col

    @abstractmethod
    def build_frame(self) -> pl.DataFrame:
        """Return the processed dataset as a Polars DataFrame."""


class ProxyFeaturesDbStrategy(DatabaseProcessingStrategy):
    name = "proxy_features"

    def build_frame(self) -> pl.DataFrame:
        def build_query(filter_clause: str) -> str:
            return f"""
        WITH attempt_counts AS (
            SELECT
                sw.student_id AS student_id,
                wp.problem_id AS problem_id,
                COUNT(*) AS attempt_count
            FROM student_worksheet_scoring sws
            INNER JOIN student_worksheet sw
                ON sws.student_worksheet_id = sw.id
            INNER JOIN worksheet_problem wp
                ON sws.worksheet_problem_id = wp.id
            WHERE sw.student_id IN {filter_clause}
            GROUP BY sw.student_id, wp.problem_id
        ),
        reattempts AS (
            SELECT
                student_id,
                COUNT(*) AS unique_problems_attempted,
                SUM(CASE WHEN attempt_count > 1 THEN 1 ELSE 0 END) AS problems_reattempted
            FROM attempt_counts
            GROUP BY student_id
        ),
        dropout AS (
            SELECT
                student_id,
                COUNT(*) AS opened_worksheets,
                SUM(CASE WHEN solve_datetime IS NULL THEN 1 ELSE 0 END) AS gave_up_instances,
                MAX(CASE WHEN solve_datetime IS NULL THEN 1 ELSE 0 END) AS gave_up_flag
            FROM student_worksheet
            WHERE open_datetime IS NOT NULL
              AND student_id IN {filter_clause}
            GROUP BY student_id
        )
        SELECT
            r.student_id AS student_id,
            r.unique_problems_attempted AS unique_problems_attempted,
            r.problems_reattempted AS problems_reattempted,
            COALESCE(r.problems_reattempted / NULLIF(r.unique_problems_attempted, 0), 0) AS problem_reattempt_rate,
            COALESCE(d.opened_worksheets, 0) AS opened_worksheets,
            COALESCE(d.gave_up_instances, 0) AS gave_up_instances,
            COALESCE(d.gave_up_flag, 0) AS gave_up_flag,
            COALESCE(d.gave_up_instances / NULLIF(d.opened_worksheets, 0), 0) AS gave_up_ratio
        FROM reattempts r
        LEFT JOIN dropout d
            ON r.student_id = d.student_id

        UNION ALL

        SELECT
            d.student_id AS student_id,
            0 AS unique_problems_attempted,
            0 AS problems_reattempted,
            0 AS problem_reattempt_rate,
            d.opened_worksheets AS opened_worksheets,
            d.gave_up_instances AS gave_up_instances,
            d.gave_up_flag AS gave_up_flag,
            COALESCE(d.gave_up_instances / NULLIF(d.opened_worksheets, 0), 0) AS gave_up_ratio
        FROM dropout d
        LEFT JOIN reattempts r
            ON r.student_id = d.student_id
        WHERE r.student_id IS NULL
        ORDER BY student_id;
        """
        batches: list[pl.DataFrame] = []
        for batch in self._student_batches():
            self._log(f"Processing {len(batch)} students (IDs {batch[0]}..{batch[-1]})")
            for filter_clause in self._student_filters(batch):
                query = build_query(filter_clause)
                df = self._execute_query(query)
                if not df.is_empty():
                    batches.append(
                        df.with_columns(
                            [
                                pl.col("problem_reattempt_rate").fill_null(0.0),
                                pl.col("gave_up_ratio").fill_null(0.0),
                            ]
                        )
                    )
        if not batches:
            return pl.DataFrame(
                {
                    "student_id": pl.Series([], dtype=pl.Int64),
                    "unique_problems_attempted": pl.Series([], dtype=pl.Int64),
                    "problems_reattempted": pl.Series([], dtype=pl.Int64),
                    "problem_reattempt_rate": pl.Series([], dtype=pl.Float64),
                    "opened_worksheets": pl.Series([], dtype=pl.Int64),
                    "gave_up_instances": pl.Series([], dtype=pl.Int64),
                    "gave_up_flag": pl.Series([], dtype=pl.Int64),
                    "gave_up_ratio": pl.Series([], dtype=pl.Float64),
                }
            )
        return pl.concat(batches).sort("student_id")


class RetryReviewDbStrategy(DatabaseProcessingStrategy):
    name = "retry_review"

    def build_frame(self) -> pl.DataFrame:
        def build_query(filter_clause: str) -> str:
            return f"""
        WITH attempt_counts AS (
            SELECT
                sw.student_id AS student_id,
                wp.problem_id AS problem_id,
                COUNT(*) AS attempt_count
            FROM student_worksheet_scoring sws
            INNER JOIN student_worksheet sw
                ON sws.student_worksheet_id = sw.id
            INNER JOIN worksheet_problem wp
                ON sws.worksheet_problem_id = wp.id
            WHERE sw.student_id IN {filter_clause}
            GROUP BY sw.student_id, wp.problem_id
        )
        SELECT
            student_id,
            COUNT(*) AS unique_problems_attempted,
            SUM(CASE WHEN attempt_count > 1 THEN 1 ELSE 0 END) AS problems_reattempted,
            SUM(CASE WHEN attempt_count > 1 THEN attempt_count - 1 ELSE 0 END) AS retry_cnt
        FROM attempt_counts
        GROUP BY student_id;
        """

        batches: list[pl.DataFrame] = []
        for batch in self._student_batches():
            self._log(
                f"Processing retry/review for {len(batch)} students (IDs {batch[0]}..{batch[-1]})"
            )
            for filter_clause in self._student_filters(batch):
                query = build_query(filter_clause)
                df = self._execute_query(query)
                if not df.is_empty():
                    batches.append(df)

        if not batches:
            return pl.DataFrame(
                {
                    "student_id": pl.Series([], dtype=pl.Int64),
                    "unique_problems_attempted": pl.Series([], dtype=pl.Int64),
                    "problems_reattempted": pl.Series([], dtype=pl.Int64),
                    "retry_cnt": pl.Series([], dtype=pl.Int64),
                    "reviewing_rate": pl.Series([], dtype=pl.Float64),
                }
            )

        df_all = pl.concat(batches)
        df_all = df_all.with_columns(
            pl.when(pl.col("unique_problems_attempted") > 0)
            .then(pl.col("problems_reattempted") / pl.col("unique_problems_attempted"))
            .otherwise(0.0)
            .alias("reviewing_rate")
        )
        return df_all.sort("student_id")


class ChapterScoreDbStrategy(DatabaseProcessingStrategy):
    name = "chapter_scores"

    def build_frame(self) -> pl.DataFrame:
        def build_query(filter_clause: str) -> str:
            return f"""
        WITH merged AS (
            SELECT
                sw.student_id AS ID,
                pccc.big_chapter_name AS big_chapter_name,
                p.level AS level,
                sws.result AS result
            FROM student_worksheet_scoring sws
            INNER JOIN student_worksheet sw
                ON sws.student_worksheet_id = sw.id
            INNER JOIN worksheet_problem wp
                ON sws.worksheet_problem_id = wp.id
            INNER JOIN problem p
                ON wp.problem_id = p.id
            INNER JOIN problem_concept pc
                ON p.problem_concept_id = pc.id
            INNER JOIN problem_curriculum_concept_cache pccc
                ON pc.problem_curriculum_id = pccc.revision_id
            WHERE sw.student_id IN {filter_clause}
        ),
        per_level AS (
            SELECT
                ID,
                big_chapter_name,
                level,
                SUM(CASE WHEN result = 'CORRECT' THEN 1 ELSE 0 END) AS CORRECT,
                SUM(CASE WHEN result = 'WRONG' THEN 1 ELSE 0 END) AS WRONG,
                SUM(CASE WHEN result = 'UNKNOWN' THEN 1 ELSE 0 END) AS UNKNOWN
            FROM merged
            GROUP BY ID, big_chapter_name, level
        ),
        scored AS (
            SELECT
                ID,
                big_chapter_name,
                level,
                CASE
                    WHEN (CORRECT + WRONG + UNKNOWN) > 0 THEN
                        level * (CORRECT / NULLIF((CORRECT + WRONG + UNKNOWN), 0))
                    ELSE 0
                END AS weighted_score
            FROM per_level
        )
        SELECT
            big_chapter_name,
            ID,
            SUM(weighted_score) AS chapter_score
        FROM scored
        GROUP BY big_chapter_name, ID
        ORDER BY big_chapter_name, ID;
        """
        batches: list[pl.DataFrame] = []
        for batch in self._student_batches():
            self._log(
                f"Processing chapter scores for {len(batch)} students (IDs {batch[0]}..{batch[-1]})"
            )
            for filter_clause in self._student_filters(batch):
                query = build_query(filter_clause)
                df = self._execute_query(query)
                if not df.is_empty():
                    batches.append(df)
        if not batches:
            return pl.DataFrame(
                {
                    "big_chapter_name": pl.Series([], dtype=pl.String),
                    "ID": pl.Series([], dtype=pl.Int64),
                    "chapter_score": pl.Series([], dtype=pl.Float64),
                }
            )
        return pl.concat(batches).sort(["big_chapter_name", "ID"])


__all__ = [
    "DatabaseProcessingStrategy",
    "ProxyFeaturesDbStrategy",
    "ChapterScoreDbStrategy",
]
