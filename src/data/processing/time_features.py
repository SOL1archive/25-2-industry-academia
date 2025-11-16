from __future__ import annotations

import polars as pl

from .time_investment import (
    TimeSlopeDbStrategy,
    TimeSlopeStrategy,
    WorksheetAvgDurationDbStrategy,
    WorksheetAvgDurationStrategy,
)


class TimeFeaturesStrategy(TimeSlopeStrategy):
    name = "time_features"

    def build_lazyframe(self) -> pl.LazyFrame:
        slope_lf = super().build_lazyframe()
        duration_strategy = WorksheetAvgDurationStrategy(self.config)
        duration_lf = duration_strategy.build_lazyframe()
        return slope_lf.join(duration_lf, on="student_id", how="outer").sort("student_id")


class TimeFeaturesDbStrategy(TimeSlopeDbStrategy):
    name = "time_features"

    def build_frame(self) -> pl.DataFrame:
        slope_df = super().build_frame()
        duration_strategy = WorksheetAvgDurationDbStrategy(self.config)
        duration_df = duration_strategy.build_frame()
        if slope_df.is_empty():
            return duration_df
        if duration_df.is_empty():
            return slope_df
        return slope_df.join(duration_df, on="student_id", how="outer").sort("student_id")


__all__ = ["TimeFeaturesStrategy", "TimeFeaturesDbStrategy"]
