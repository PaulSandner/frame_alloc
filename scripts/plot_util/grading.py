"""Experiment-agnostic cell grading and value engine for the plot scripts.

A *cell* is the set of CSV rows that match a conjunction of equality constraints
(one tier at one pool/thread point, say). Every plot script must agree on two
questions about a cell:

  * its value — the median over the rows that count, and
  * its grade — whether, and how confidently, that value may be compared.

This module owns the single answer. It is schema-neutral: it never names a
specific CSV column. A plot script binds it to a dataset by constructing one
`Grader` with the column names and thresholds that define, for that dataset:

  * which precomputed per-row flag means "structurally valid run"
    (`status_field`) and which means "performance-eligible run"
    (`performance_field`) — the plot script computes these on each row at load
    time, folding in any experiment-specific exceptions;
  * the per-metric sample floors below which a tail metric is not trusted
    (`sample_floor_field` + `sample_floors`);
  * when two cells are too far apart to compare (`comparability_field` +
    `comparability_tolerance`); and
  * which operating-point degradations mark a cell saturated
    (`saturation_when_any`).

Scripts that share one `Grader` therefore drop and grade cells identically.

Grades (`graded_cell`): "healthy", "low", "saturated", "missing".
"""
import statistics
from math import ceil, nan


class Grader:
    """Cell grading/value engine bound to one dataset's schema.

    `saturation_when_any` is a sequence of ``(field, test, threshold)`` rules; a
    cell is saturated if, over its status-valid rows, the median of any `field`
    triggers its `test` — ``"below"`` (median < threshold) or ``"abs_above"``
    (abs(median) > threshold). These are the degradations that mean a cell sits
    at a different operating point rather than merely being noisy.
    """

    def __init__(self, *, index_fields, status_field, performance_field,
                 rep_field="rep", min_metric_reps=3,
                 min_healthy_rep_fraction=0.80,
                 sample_floor_field=None, sample_floors=None,
                 comparability_field=None, comparability_tolerance=None,
                 saturation_when_any=()):
        self.index_fields = tuple(index_fields)
        self.status_field = status_field
        self.performance_field = performance_field
        self.rep_field = rep_field
        self.min_metric_reps = min_metric_reps
        self.min_healthy_rep_fraction = min_healthy_rep_fraction
        self.sample_floor_field = sample_floor_field
        self.sample_floors = dict(sample_floors or {})
        self.comparability_field = comparability_field
        self.comparability_tolerance = comparability_tolerance
        self.saturation_when_any = tuple(saturation_when_any)
        # Both keyed by id(rows); rows stay alive for the length of a run, so a
        # single dataset is indexed once and its cell lookups memoised.
        self._index = {}
        self._match_cache = {}

    def metric_sample_supported(self, row, yfield):
        """False when `yfield` has a per-run sample floor this row misses (so its
        tail is too thin to trust); True when it has no floor or enough samples."""
        if self.sample_floor_field is None:
            return True
        minimum = self.sample_floors.get(yfield)
        samples = row.get(self.sample_floor_field)
        return minimum is None or samples is None or samples >= minimum

    def _index_for(self, rows):
        index = self._index.get(id(rows))
        if index is None:
            index = {field: {} for field in self.index_fields}
            for row in rows:
                for field in self.index_fields:
                    index[field].setdefault(row.get(field), []).append(row)
            self._index[id(rows)] = index
        return index

    def _quality_ok(self, row, quality):
        if quality == "all":
            return True
        if quality == "status":
            return row.get(self.status_field, True)
        if quality == "performance":
            return row.get(self.performance_field, True)
        raise ValueError(f"unknown quality policy: {quality}")

    def matching_rows(self, rows, quality="performance", **eq):
        """Rows matching a cell, and the subset kept by a quality policy.

        `performance` keeps only performance-eligible runs; `status` keeps any
        structurally valid run; `all` keeps every matched row (e.g. prefill
        failures, for capacity diagnostics). Returns ``(matched, kept)``.
        """
        cache_key = (id(rows), tuple(sorted(eq.items())))
        matched = self._match_cache.get(cache_key)
        if matched is None:
            index = self._index_for(rows)
            buckets = [index[k].get(v, []) for k, v in eq.items() if k in index]
            candidates = min(buckets, key=len) if buckets else rows
            matched = [r for r in candidates
                       if all(r.get(k) == v for k, v in eq.items())]
            self._match_cache[cache_key] = matched
        return matched, [r for r in matched if self._quality_ok(r, quality)]

    def required_reps(self, matched):
        """Healthy-rep count a cell needs before its median counts as comparable:
        at least `min_metric_reps`, and at least `min_healthy_rep_fraction` of the
        reps present for the cell."""
        return max(self.min_metric_reps,
                   ceil(self.min_healthy_rep_fraction * len(matched)))

    def _performance_value_rows(self, rows, yfield, quality, **eq):
        """Rows whose `yfield` contributes to a cell's value under `quality`.

        Returns None when the performance gate disqualifies the cell (too few
        healthy reps or comparison-grade samples); callers map that to nan. For
        non-performance qualities every value-bearing matched row is returned.
        """
        matched, usable = self.matching_rows(rows, quality=quality, **eq)
        value_rows = [r for r in usable if r.get(yfield) is not None]
        if quality != "performance":
            return value_rows
        value_rows = [r for r in value_rows
                      if self.metric_sample_supported(r, yfield)]
        if matched and any(r.get(self.rep_field) is not None for r in matched):
            required = self.required_reps(matched)
            if len(usable) < required or len(value_rows) < required:
                return None
        return value_rows

    def perf_eligible(self, rows, **eq):
        """True when this cell survives the performance gate `cellval` applies, i.e.
        enough repetitions are performance-eligible that a healthy median exists.
        Mirrors the rep-fraction rule in `cellval`, so a point flagged excluded
        here is exactly one that drops to nan (vanishes) in the performance
        figures."""
        matched, usable = self.matching_rows(rows, quality="performance", **eq)
        if not matched:
            return False
        if any(r.get(self.rep_field) is not None for r in matched):
            return len(usable) >= self.required_reps(matched)
        return bool(usable)

    def cellval(self, rows, yfield, quality="performance", **eq):
        """Median of `yfield` over rows matching all equality constraints.

        Strict performance values require the metric's per-repetition sample floor;
        status/all values retain empirical low-sample estimates for diagnostics.
        """
        value_rows = self._performance_value_rows(rows, yfield, quality, **eq)
        if not value_rows:
            return nan
        return statistics.median(r[yfield] for r in value_rows)

    def _saturated(self, status_rows):
        for field, test, threshold in self.saturation_when_any:
            vs = [r[field] for r in status_rows if r.get(field) is not None]
            if not vs:
                continue
            value = statistics.median(vs)
            if test == "below" and value < threshold:
                return True
            if test == "abs_above" and abs(value) > threshold:
                return True
        return False

    def graded_cell(self, rows, yfield, **eq):
        """(grade, value, lo, hi) for one cell; grade in
        {"healthy", "low", "saturated", "missing"}.

        healthy   passes the quality gates and the metric's sample floor.
        low       measured empirical value with too few comparison-grade samples,
                  too few healthy reps, or mild drift; value/spread stays visible
                  but is not used in strict relative comparisons.
        saturated no healthy rep at all, or a saturation rule tripped — a
                  different operating point; value is the raw median over valid
                  runs (its real, degraded position), no spread.
        missing   cell absent from the data.

        Lets a figure keep the strict comparison for healthy cells while still
        showing excluded ones demoted (low) or disqualified (saturated), instead
        of a bare gap that reads the same as "not measured"."""
        matched, healthy = self.matching_rows(rows, quality="performance", **eq)
        _, status = self.matching_rows(rows, quality="status", **eq)
        if not matched:
            return "missing", nan, nan, nan

        def med(rowset, field):
            vs = [r[field] for r in rowset if r.get(field) is not None]
            return statistics.median(vs) if vs else nan

        def span(rowset, field):
            vs = [r[field] for r in rowset if r.get(field) is not None]
            return (min(vs), max(vs)) if vs else (nan, nan)

        reps_present = any(r.get(self.rep_field) is not None for r in matched)
        required = self.required_reps(matched) if reps_present else 1
        empirical = [r for r in healthy if r.get(yfield) is not None]
        supported = [r for r in empirical
                     if self.metric_sample_supported(r, yfield)]
        if len(healthy) >= required and len(supported) >= required:
            lo, hi = span(supported, yfield)
            return "healthy", med(supported, yfield), lo, hi
        if not healthy or self._saturated(status):
            return "saturated", med(status, yfield), nan, nan
        if empirical:
            lo, hi = span(empirical, yfield)
            return "low", med(empirical, yfield), lo, hi
        return "low", nan, nan, nan

    def relative_cell(self, rows, metric, baseline, candidate, higher_better):
        """Quality-gated relative change between two cells.

        Both cells must yield a healthy median, and (when a comparability field is
        configured) operate at a comparable achieved value on it. This prevents
        near-zero failure loops and different pressure regimes from appearing as
        allocator speed-ups.
        """
        b = self.cellval(rows, metric, **baseline)
        v = self.cellval(rows, metric, **candidate)
        if not (b and b == b and v == v):
            return nan
        if self.comparability_field is not None:
            bf = self.cellval(rows, self.comparability_field, **baseline)
            vf = self.cellval(rows, self.comparability_field, **candidate)
            if (bf == bf and vf == vf
                    and abs(bf - vf) > self.comparability_tolerance):
                return nan
        return 100.0 * (v - b) / b if higher_better else 100.0 * (b - v) / b

    def graded_relative_cell(self, rows, metric, baseline, candidate,
                             higher_better):
        """A relative cell that remains visible when strict comparison fails.

        Healthy cells use `relative_cell`. If either side is measured but excluded,
        the raw status-only ratio is returned as a demoted marker: low when both
        sides still have usable healthy repetitions, otherwise saturated. Only a
        genuinely absent cell is missing. This is the line-plot counterpart of a
        hatched heatmap cell.
        """
        value = self.relative_cell(rows, metric, baseline, candidate,
                                   higher_better)
        if value == value:
            return "healthy", value, nan, nan

        bgrade = self.graded_cell(rows, metric, **baseline)[0]
        cgrade = self.graded_cell(rows, metric, **candidate)[0]
        b = self.cellval(rows, metric, quality="status", **baseline)
        v = self.cellval(rows, metric, quality="status", **candidate)
        if not (b and b == b and v == v):
            if bgrade == "missing" or cgrade == "missing":
                grade = "missing"
            elif bgrade == "saturated" or cgrade == "saturated":
                grade = "saturated"
            else:
                grade = "low"
            return grade, nan, nan, nan
        raw = 100.0 * (v - b) / b if higher_better else 100.0 * (b - v) / b
        grade = ("low" if bgrade in ("healthy", "low") and
                 cgrade in ("healthy", "low") else "saturated")
        return grade, raw, nan, nan
