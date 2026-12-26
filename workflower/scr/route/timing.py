"""Monotonic stage timings, including failures; never model-quality evidence."""
from contextlib import contextmanager
from datetime import datetime, timezone
from time import perf_counter


@contextmanager
def timed(records, stage, **context):
    item = dict(stage=stage, started_at=datetime.now(timezone.utc).isoformat(), **context)
    start = perf_counter()
    try:
        yield item
    except BaseException as exc:
        item.update(status='failed', error_type=type(exc).__name__)
        raise
    else:
        item['status'] = 'ok'
    finally:
        item.update(elapsed_seconds=perf_counter()-start, finished_at=datetime.now(timezone.utc).isoformat())
        records.append(item)
