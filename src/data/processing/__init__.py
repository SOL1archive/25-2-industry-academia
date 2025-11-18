from __future__ import annotations

from .base import ProcessingStrategy
from .chapter import ChapterScoreStrategy
from .database import (
    ChapterScoreDbStrategy,
    DatabaseProcessingStrategy,
    ProxyFeaturesDbStrategy,
    RetryReviewDbStrategy,
)
from .proxy import ProxyFeaturesStrategy
from .stop_rate import StopRateDbStrategy, StopRateStrategy
from .student_problem_levels import (
    StudentLevelAvgBySourceDbStrategy,
    StudentLevelAvgDbStrategy,
    StudentProblemLevelsDbStrategy,
)
from .student_problem_view import (
    StudentProblemViewDbStrategy,
    StudentProblemViewStrategy,
)
from .time_investment import (
    TimeSlopeDbStrategy,
    TimeSlopeStrategy,
    WorksheetAvgDurationDbStrategy,
    WorksheetAvgDurationStrategy,
)
from .time_features import TimeFeaturesDbStrategy, TimeFeaturesStrategy
from .retry_review import RetryReviewStrategy

PROCESSING_TARGETS: dict[str, dict[str, type]] = {
    ProxyFeaturesStrategy.name: {
        "parquet": ProxyFeaturesStrategy,
        "database": ProxyFeaturesDbStrategy,
    },
    ChapterScoreStrategy.name: {
        "parquet": ChapterScoreStrategy,
        "database": ChapterScoreDbStrategy,
    },
    StopRateStrategy.name: {
        "parquet": StopRateStrategy,
        "database": StopRateDbStrategy,
    },
    StudentProblemViewStrategy.name: {
        "parquet": StudentProblemViewStrategy,
        "database": StudentProblemViewDbStrategy,
    },
    StudentProblemLevelsDbStrategy.name: {
        "database": StudentProblemLevelsDbStrategy,
    },
    StudentLevelAvgDbStrategy.name: {
        "database": StudentLevelAvgDbStrategy,
    },
    StudentLevelAvgBySourceDbStrategy.name: {
        "database": StudentLevelAvgBySourceDbStrategy,
    },
    TimeSlopeStrategy.name: {
        "parquet": TimeSlopeStrategy,
        "database": TimeSlopeDbStrategy,
    },
    WorksheetAvgDurationStrategy.name: {
        "parquet": WorksheetAvgDurationStrategy,
        "database": WorksheetAvgDurationDbStrategy,
    },
    TimeFeaturesStrategy.name: {
        "parquet": TimeFeaturesStrategy,
        "database": TimeFeaturesDbStrategy,
    },
    RetryReviewStrategy.name: {
        "parquet": RetryReviewStrategy,
        "database": RetryReviewDbStrategy,
    },
}


def get_processing_strategy(target: str, source: str) -> type:
    try:
        return PROCESSING_TARGETS[target][source]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported processing target/source combination: {target}/{source}"
        ) from exc


AVAILABLE_PROCESSING_TARGETS = tuple(sorted(PROCESSING_TARGETS))
AVAILABLE_PROCESS_SOURCES = ("parquet", "database")

__all__ = [
    "ProcessingStrategy",
    "DatabaseProcessingStrategy",
    "ProxyFeaturesStrategy",
    "ChapterScoreStrategy",
    "ProxyFeaturesDbStrategy",
    "ChapterScoreDbStrategy",
    "RetryReviewDbStrategy",
    "StopRateStrategy",
    "StopRateDbStrategy",
    "StudentProblemViewStrategy",
    "StudentProblemViewDbStrategy",
    "StudentProblemLevelsDbStrategy",
    "StudentLevelAvgDbStrategy",
    "StudentLevelAvgBySourceDbStrategy",
    "TimeSlopeStrategy",
    "TimeSlopeDbStrategy",
    "WorksheetAvgDurationStrategy",
    "WorksheetAvgDurationDbStrategy",
    "TimeFeaturesStrategy",
    "TimeFeaturesDbStrategy",
    "RetryReviewStrategy",
    "PROCESSING_TARGETS",
    "get_processing_strategy",
    "AVAILABLE_PROCESSING_TARGETS",
    "AVAILABLE_PROCESS_SOURCES",
]
