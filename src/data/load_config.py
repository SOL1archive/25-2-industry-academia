from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple


@dataclass(frozen=True)
class TableSpec:
    name: str
    columns: Tuple[str, ...]
    description: str = ""


DEFAULT_TABLE_SPECS: Tuple[TableSpec, ...] = (
    TableSpec("academy", ("id", "status", "create_datetime"), "학원"),
    TableSpec("teacher", ("id", "academy_id", "based", "status"), "선생님"),
    TableSpec(
        "student",
        ("id", "academy_id", "school_type", "grade", "status"),
        "학생",
    ),
    TableSpec(
        "problem",
        (
            "id",
            "problem_concept_id",
            "group_code",
            "level",
            "type",
            "correct_rate",
            "create_datetime",
            "update_datetime",
        ),
        "문제",
    ),
    TableSpec(
        "problem_concept",
        (
            "id",
            "problem_curriculum_id",
            "school",
            "grade",
            "semester",
            "correct_rate",
            "create_datetime",
            "update_datetime",
        ),
        "문제 개념",
    ),
    TableSpec(
        "problem_curriculum",
        ("id", "parent_id", "name", "sequence", "create_datetime", "update_datetime"),
        "문제 교육과정",
    ),
    TableSpec(
        "problem_curriculum_concept_cache",
        (
            "trie_key",
            "relation_type",
            "relation_id",
            "relation_name",
            "relation_sequence",
            "revision_id",
            "revision_name",
            "school_id",
            "school_name",
            "grade_id",
            "grade_name",
            "semester_id",
            "semester_name",
            "subject_id",
            "subject_name",
            "big_chapter_id",
            "big_chapter_name",
            "middle_chapter_id",
            "middle_chapter_name",
            "little_chapter_id",
            "little_chapter_name",
            "concept_id",
        ),
        "문제 교육과정 개념 캐시",
    ),
    TableSpec(
        "worksheet_problem",
        ("id", "worksheet_id", "problem_id", "ordering_number", "type"),
        "학습지 문제",
    ),
    TableSpec(
        "worksheet",
        ("id", "type", "school", "grade", "level", "delete_flag", "create_datetime"),
        "학습지",
    ),
    TableSpec(
        "student_worksheet",
        (
            "id",
            "worksheet_id",
            "student_id",
            "create_datetime",
            "open_datetime",
            "solve_datetime",
        ),
        "학생 학습지",
    ),
    TableSpec(
        "student_worksheet_scoring",
        (
            "id",
            "student_worksheet_id",
            "worksheet_problem_id",
            "result",
            "update_datetime",
        ),
        "학생 학습지 문제 채점",
    ),
    TableSpec(
        "workbook_problem",
        ("id", "workbook_page_id", "problem_id", "concept_id", "problem_level"),
        "교재 문제",
    ),
    TableSpec("workbook_page", ("id", "workbook_id"), "교재 페이지"),
    TableSpec(
        "workbook",
        (
            "id",
            "type",
            "level",
            "school",
            "grade",
            "semester",
            "curriculum",
            "create_datetime",
        ),
        "교재",
    ),
    TableSpec(
        "custom_workbook_problem",
        ("id", "workbook_problem_id", "problem_id"),
        "커스텀 교재 문제",
    ),
    TableSpec(
        "public_workbook_problem",
        (
            "id",
            "workbook_problem_id",
            "concept_id",
            "type",
            "problem_level",
            "answer",
            "problem_id",
            "problem_url",
            "problem_answer_url",
            "xistory",
        ),
        "시중교재 문제",
    ),
    TableSpec(
        "school_workbook_problem",
        (
            "id",
            "workbook_problem_id",
            "concept_id",
            "type",
            "problem_level",
            "answer",
            "problem_id",
            "problem_url",
            "problem_answer_url",
            "xistory",
        ),
        "교과서 문제",
    ),
    TableSpec(
        "student_workbook",
        ("id", "student_id", "workbook_id", "create_datetime"),
        "학생 교재",
    ),
    TableSpec(
        "student_workbook_revision",
        ("id", "student_workbook_id", "create_datetime"),
        "학생 교재 차수",
    ),
    TableSpec(
        "student_workbook_progress",
        (
            "id",
            "student_workbook_revision_id",
            "workbook_page_id",
            "status",
            "create_datetime",
            "update_datetime",
        ),
        "학생 교재 진도",
    ),
    TableSpec(
        "student_workbook_scoring",
        (
            "id",
            "student_workbook_progress_id",
            "workbook_problem_id",
            "result",
            "update_datetime",
        ),
        "학생 교재 문제 채점",
    ),
)

TABLE_SPEC_BY_NAME: Dict[str, TableSpec] = {
    spec.name: spec for spec in DEFAULT_TABLE_SPECS
}


def _resolve_tables(tables: Iterable[str] | None) -> Tuple[str, ...]:
    if tables is None:
        return tuple(TABLE_SPEC_BY_NAME)
    missing = sorted(set(tables) - set(TABLE_SPEC_BY_NAME))
    if missing:
        raise ValueError(
            f"Requested tables are not part of the documented spec: {', '.join(missing)}"
        )
    return tuple(dict.fromkeys(tables))


def _resolve_database_url(database_url: str | None) -> str:
    resolved = database_url or os.getenv("DATABASE_URL")
    if not resolved:
        raise ValueError(
            "Database URL was not provided. Pass --database-url or set DATABASE_URL."
        )
    return resolved


def _resolve_output_dir(output_dir: str | Path | None) -> Path:
    if output_dir is None:
        path = Path("data/raw")
    else:
        path = Path(output_dir)
    return path.expanduser().resolve()


@dataclass
class LoadConfig:
    database_url: str = ""
    output_dir: Path = field(default_factory=lambda: Path("data/raw").resolve())
    tables: Tuple[str, ...] = field(
        default_factory=lambda: tuple(TABLE_SPEC_BY_NAME.keys())
    )
    database_user_name: str = ""
    database_password: str = ""
    chunk_size: int = 100_000
    connect_timeout: int = 30
    read_timeout: int = 3600
    write_timeout: int = 3600
    net_read_timeout: int = 3600
    net_write_timeout: int = 3600
    connect_args: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_inputs(
        cls,
        *,
        database_url: str | None = None,
        output_dir: str | Path | None = None,
        tables: Iterable[str] | None = None,
        database_user_name: str = "",
        database_password: str = "",
        chunk_size: int = 100_000,
        connect_timeout: int = 30,
        read_timeout: int = 3600,
        write_timeout: int = 3600,
        net_read_timeout: int = 3600,
        net_write_timeout: int = 3600,
        connect_args: Dict[str, Any] | None = None,
    ) -> "LoadConfig":
        return cls(
            database_url=_resolve_database_url(database_url),
            output_dir=_resolve_output_dir(output_dir),
            tables=_resolve_tables(tables),
            database_user_name=database_user_name,
            database_password=database_password,
            chunk_size=chunk_size,
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
            write_timeout=write_timeout,
            net_read_timeout=net_read_timeout,
            net_write_timeout=net_write_timeout,
            connect_args=dict(connect_args or {}),
        )

    def describe_tables(self) -> Tuple[TableSpec, ...]:
        return tuple(TABLE_SPEC_BY_NAME[name] for name in self.tables)


DEFAULT_SAMPLING_TABLES: Tuple[str, ...] = (
    "student_worksheet",
    "student_worksheet_scoring",
)


@dataclass(frozen=True)
class SamplingOptions:
    enabled: bool = False
    fraction: float | None = None
    row_limit: int | None = None
    seed: int = 7
    tables: Tuple[str, ...] = field(default_factory=lambda: DEFAULT_SAMPLING_TABLES)

    def __post_init__(self) -> None:
        if self.fraction is not None and not 0 < self.fraction <= 1:
            raise ValueError("sampling fraction must be within (0, 1].")

    @classmethod
    def from_inputs(
        cls,
        *,
        enabled: bool = False,
        fraction: float | None = None,
        row_limit: int | None = None,
        seed: int = 7,
        tables: Iterable[str] | None = None,
    ) -> "SamplingOptions":
        table_tuple = (
            tuple(tables) if tables is not None else DEFAULT_SAMPLING_TABLES
        )
        return cls(
            enabled=enabled,
            fraction=fraction,
            row_limit=row_limit,
            seed=seed,
            tables=table_tuple,
        )


@dataclass(frozen=True)
class ProcessingConfig:
    dataset_dir: Path = field(default_factory=lambda: Path("dataset").resolve())
    output_path: Path | None = None
    streaming_collect: bool = True
    compression: str = "zstd"
    preview_rows: int = 5
    sampling: SamplingOptions = field(default_factory=SamplingOptions)
    database_url: str | None = None
    connect_args: Dict[str, Any] = field(default_factory=dict)
    batch_size: int = 10_000
    in_clause_limit: int = 1_000

    @classmethod
    def from_inputs(
        cls,
        *,
        dataset_dir: str | Path | None = None,
        output_path: str | Path | None = None,
        streaming_collect: bool = True,
        compression: str = "zstd",
        preview_rows: int = 5,
        sampling_enabled: bool = False,
        sampling_fraction: float | None = None,
        sampling_row_limit: int | None = None,
        sampling_seed: int = 7,
        sampling_tables: Iterable[str] | None = None,
        database_url: str | None = None,
        connect_args: Dict[str, Any] | None = None,
        batch_size: int = 10_000,
        in_clause_limit: int = 1_000,
    ) -> "ProcessingConfig":
        dataset_dir_path = Path(dataset_dir or "dataset").expanduser().resolve()
        output_path_resolved = (
            Path(output_path).expanduser().resolve() if output_path else None
        )
        sampling = SamplingOptions.from_inputs(
            enabled=sampling_enabled,
            fraction=sampling_fraction,
            row_limit=sampling_row_limit,
            seed=sampling_seed,
            tables=sampling_tables,
        )
        return cls(
            dataset_dir=dataset_dir_path,
            output_path=output_path_resolved,
            streaming_collect=streaming_collect,
            compression=compression,
            preview_rows=preview_rows,
            sampling=sampling,
            database_url=database_url,
            connect_args=dict(connect_args or {}),
            batch_size=batch_size,
            in_clause_limit=in_clause_limit,
        )
