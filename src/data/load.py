from __future__ import annotations

import argparse

from .exporter import export_tables_to_parquet
from .load_config import LoadConfig, ProcessingConfig
from .processing import (
    AVAILABLE_PROCESSING_TARGETS,
    AVAILABLE_PROCESS_SOURCES,
    get_processing_strategy,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export DB tables to Parquet or run streaming processing pipelines."
    )
    parser.add_argument(
        "--database-url",
        help="SQLAlchemy database URL. Defaults to the DATABASE_URL env var.",
    )
    parser.add_argument(
        "--output-dir",
        help="Directory for Parquet files (default: data/raw).",
    )
    parser.add_argument(
        "--tables",
        nargs="+",
        help="Specific table names to export. Defaults to every table in the DB.",
    )
    parser.add_argument(
        "--process-target",
        choices=AVAILABLE_PROCESSING_TARGETS,
        help=(
            "Run a streaming processing strategy on existing data "
            "instead of exporting from the database."
        ),
    )
    parser.add_argument(
        "--process-source",
        choices=AVAILABLE_PROCESS_SOURCES,
        default="parquet",
        help="Data source for processing strategies (default: parquet).",
    )
    parser.add_argument(
        "--dataset-dir",
        help="Directory containing source Parquet tables (default: dataset).",
    )
    parser.add_argument(
        "--process-output",
        help="Destination Parquet file for the selected processing target.",
    )
    parser.add_argument(
        "--sampling-enabled",
        action="store_true",
        help="Enable optional sampling controls for processing strategies.",
    )
    parser.add_argument(
        "--sampling-fraction",
        type=float,
        help="Fraction of rows to sample when sampling is enabled (0-1].",
    )
    parser.add_argument(
        "--sampling-row-limit",
        type=int,
        help="Maximum rows to scan per sampled table when sampling is enabled.",
    )
    parser.add_argument(
        "--sampling-seed",
        type=int,
        default=7,
        help="Random seed used for sampling operations.",
    )
    parser.add_argument(
        "--sampling-tables",
        nargs="+",
        help="Explicit list of table names eligible for sampling.",
    )
    parser.add_argument(
        "--no-streaming-collect",
        action="store_true",
        help="Disable streaming collect when materializing processed outputs.",
    )
    parser.add_argument(
        "--parquet-compression",
        default="zstd",
        help="Compression codec for processed outputs (default: zstd).",
    )
    parser.add_argument(
        "--preview-rows",
        type=int,
        default=5,
        help="Number of preview rows to print after processing (default: 5).",
    )
    parser.add_argument(
        "--process-database-url",
        help="Optional override for database URL when --process-source=database.",
    )
    parser.add_argument(
        "--process-batch-size",
        type=int,
        default=10_000,
        help="Batch size for database-backed processing (default: 10,000 students per batch).",
    )
    parser.add_argument(
        "--process-in-clause-limit",
        type=int,
        default=1_000,
        help="Maximum number of IDs per SQL IN clause for database-backed processing (default: 1,000).",
    )
    return parser.parse_args()


def _run_processing(args: argparse.Namespace) -> None:
    process_database_url = args.process_database_url or args.database_url
    if args.process_source == "database" and not process_database_url:
        raise ValueError(
            "Processing requested live database source, but no database URL was provided."
        )
    processing_config = ProcessingConfig.from_inputs(
        dataset_dir=args.dataset_dir,
        output_path=args.process_output,
        streaming_collect=not args.no_streaming_collect,
        compression=args.parquet_compression,
        preview_rows=args.preview_rows,
        sampling_enabled=args.sampling_enabled,
        sampling_fraction=args.sampling_fraction,
        sampling_row_limit=args.sampling_row_limit,
        sampling_seed=args.sampling_seed,
        sampling_tables=args.sampling_tables,
        database_url=process_database_url,
        batch_size=args.process_batch_size,
        in_clause_limit=args.process_in_clause_limit,
    )
    strategy_cls = get_processing_strategy(args.process_target, args.process_source)
    print(
        f"Running processing target '{args.process_target}' "
        f"via {args.process_source} "
        f"(dataset={processing_config.dataset_dir}, output={processing_config.output_path or '<auto>'})"
    )
    strategy = strategy_cls(processing_config)
    strategy.run()


def _run_export(args: argparse.Namespace) -> None:
    config = LoadConfig.from_inputs(
        database_url=args.database_url,
        output_dir=args.output_dir,
        tables=args.tables,
    )
    exported = export_tables_to_parquet(config)
    print(f"Export complete ({len(exported)} tables).")
    for table, path in exported.items():
        print(f"{table}: {path}")


def main() -> None:
    args = _parse_args()
    if args.process_target:
        _run_processing(args)
    else:
        _run_export(args)


if __name__ == "__main__":
    main()
