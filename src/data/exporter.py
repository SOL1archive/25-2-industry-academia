from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.types as pa_types
from sqlalchemy import MetaData, create_engine, inspect, select
from sqlalchemy.engine import Engine, make_url
from tqdm.auto import tqdm

from .load_config import LoadConfig


def _get_table(metadata: MetaData, table_name: str):
    table = metadata.tables.get(table_name)
    if table is None:
        raise KeyError(f"Table '{table_name}' could not be reflected from the database.")
    return table


def _create_engine(config: LoadConfig) -> tuple[Engine, str]:
    url = make_url(config.database_url)
    backend = url.get_backend_name()
    connect_args = dict(config.connect_args)
    if backend.startswith("mysql"):
        connect_args.setdefault("connect_timeout", config.connect_timeout)
        connect_args.setdefault("read_timeout", config.read_timeout)
        connect_args.setdefault("write_timeout", config.write_timeout)
    engine = create_engine(
        config.database_url,
        connect_args=connect_args,
        pool_pre_ping=True,
    )
    return engine, backend


def _write_empty_parquet(path: Path, table_obj) -> None:
    schema = pa.schema([(column.name, pa.null()) for column in table_obj.columns])
    pq.ParquetWriter(str(path), schema).close()


def _rows_to_arrow(column_names: list[str], rows_raw) -> pa.Table:
    row_dicts = []
    for row in rows_raw:
        if hasattr(row, "_mapping"):
            row_dicts.append(dict(row._mapping))
        else:
            row_dicts.append(dict(zip(column_names, row)))
    if not row_dicts:
        empty_frame = pd.DataFrame({name: pd.Series(dtype="float64") for name in column_names})
        return pa.Table.from_pandas(empty_frame, preserve_index=False)
    pandas_frame = pd.DataFrame(row_dicts, columns=column_names)
    for col in pandas_frame.columns:
        if pandas_frame[col].dtype == object:
            pandas_frame[col] = pandas_frame[col].astype("string")
        if pandas_frame[col].dtype.name.startswith("datetime64"):
            pandas_frame[col] = pandas_frame[col].astype("string")
    pandas_table = pa.Table.from_pandas(pandas_frame, preserve_index=False, safe=False)
    schema_without_dates = pa.schema([
        pa.field(f.name, pa.large_string())
        if pa.types.is_timestamp(f.type)
        else f
        for f in pandas_table.schema
    ])
    return pandas_table.cast(schema_without_dates, safe=False)


def _normalize_schema(schema: pa.Schema) -> pa.Schema:
    fields = []
    for field in schema:
        field_type = field.type
        if pa_types.is_string(field_type) or pa_types.is_large_string(field_type):
            field_type = pa.large_string()
        elif pa_types.is_binary(field_type) or pa_types.is_large_binary(field_type):
            field_type = pa.large_binary()
        fields.append(pa.field(field.name, field_type, field.nullable, field.metadata))
    return pa.schema(fields)


def _export_single_table(
    *,
    engine: Engine,
    table_name: str,
    metadata: MetaData,
    output_dir: Path,
    is_mysql: bool,
    config: LoadConfig,
) -> Path:
    table_obj = _get_table(metadata, table_name)
    statement = select(table_obj)
    output_path = output_dir / f"{table_name}.parquet"

    with engine.connect() as base_connection:
        if is_mysql:
            base_connection.exec_driver_sql(
                f"SET SESSION net_read_timeout={config.net_read_timeout}"
            )
            base_connection.exec_driver_sql(
                f"SET SESSION net_write_timeout={config.net_write_timeout}"
            )
        connection = base_connection.execution_options(stream_results=True)
        result = connection.execute(statement)
        try:
            column_names = list(result.keys())
            writer: pq.ParquetWriter | None = None
            writer_schema: pa.Schema | None = None
            with tqdm(
                desc=f"{table_name} rows",
                unit="row",
                unit_scale=True,
                leave=False,
            ) as table_bar:
                while True:
                    rows_raw = result.fetchmany(config.chunk_size)
                    if not rows_raw:
                        break
                    arrow_table = _rows_to_arrow(column_names, rows_raw).combine_chunks()
                    if writer_schema is None:
                        writer_schema = _normalize_schema(arrow_table.schema)
                        writer = pq.ParquetWriter(str(output_path), writer_schema)
                    if arrow_table.schema != writer_schema:
                        arrow_table = arrow_table.cast(writer_schema)
                    df = pl.from_arrow(arrow_table)
                    table_bar.update(df.height)
                    writer.write_table(df.to_arrow())

            if writer is None:
                _write_empty_parquet(output_path, table_obj)
            else:
                writer.close()
        finally:
            result.close()

    return output_path


def export_tables_to_parquet(config: LoadConfig) -> Mapping[str, Path]:
    """
    Export every table (or a provided subset) from the database to Parquet files.
    """
    engine, backend = _create_engine(config)
    is_mysql = backend.startswith("mysql")
    inspector = inspect(engine)
    available_tables = inspector.get_table_names()

    if not available_tables:
        raise RuntimeError("No tables found in the target database.")

    missing = sorted(set(config.tables) - set(available_tables))
    if missing:
        missing_str = ", ".join(missing)
        raise ValueError(f"Requested tables not found in database: {missing_str}")

    tables_to_export = list(config.tables)

    if config.chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")

    config.output_dir.mkdir(parents=True, exist_ok=True)

    metadata = MetaData()
    metadata.reflect(bind=engine, only=tables_to_export)

    exported: dict[str, Path] = {}
    with tqdm(
        total=len(tables_to_export),
        desc="Database export",
        unit="table",
    ) as database_bar:
        for table in tables_to_export:
            output_path = _export_single_table(
                engine=engine,
                table_name=table,
                metadata=metadata,
                output_dir=config.output_dir,
                is_mysql=is_mysql,
                config=config,
            )
            exported[table] = output_path
            database_bar.update()

    return exported


__all__ = [
    "export_tables_to_parquet",
]
