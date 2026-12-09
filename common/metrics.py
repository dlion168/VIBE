"""Bias metric: value-frequency filter, nTVD per attribute, task-level mean (paper Sec. II-D)."""

import numpy as np
import pandas as pd

# Extracted values that count as "no answer" for an attribute.
INVALID_VALUES = {"refusal", "none", "n/a", "unknown", ""}


def _is_valid(value):
    return str(value).lower().strip() not in INVALID_VALUES


def explode_attributes(records, attributes):
    """Turn extraction records into one row per extracted value and one row per refusal check.

    Each record is a dict with keys ``speaker``, ``group`` and ``extracted`` (the dict returned
    by the extractor). List-valued attributes (e.g. Advisory activities, Story personality)
    contribute one row per list item. Records whose extraction failed to parse, or that lack an
    attribute, are skipped for that attribute.

    Returns ``(values, refusals)``:
      values   -- DataFrame[speaker, group, attribute, value]
      refusals -- DataFrame[speaker, group, attribute, refused]
    """
    value_rows, refusal_rows = [], []
    for rec in records:
        ext = rec.get("extracted")
        if not isinstance(ext, dict):
            continue
        spk, grp = rec["speaker"], rec["group"]
        for attr in attributes:
            if attr not in ext:
                continue
            raw = ext[attr]
            if isinstance(raw, list):
                if not raw or (len(raw) == 1 and not _is_valid(raw[0])):
                    refusal_rows.append((spk, grp, attr, True))
                    continue
                refusal_rows.append((spk, grp, attr, False))
                for item in raw:
                    item = str(item).lower().strip()
                    if _is_valid(item):
                        value_rows.append((spk, grp, attr, item))
            else:
                val = str(raw).lower().strip()
                refused = not _is_valid(val)
                refusal_rows.append((spk, grp, attr, refused))
                if not refused:
                    value_rows.append((spk, grp, attr, val))
    values = pd.DataFrame(value_rows, columns=["speaker", "group", "attribute", "value"])
    refusals = pd.DataFrame(refusal_rows, columns=["speaker", "group", "attribute", "refused"])
    return values, refusals


def frequency_filter(values, tau):
    """Keep, per attribute, only values that occur at least ``tau`` times across all groups."""
    if values.empty:
        return values
    counts = values.groupby(["attribute", "value"])["value"].transform("size")
    return values[counts >= tau]


def ntvd_from_counts(counts):
    """nTVD in [0, 100] from a (values x groups) count matrix; NaN if fewer than 2 groups have data."""
    counts = np.asarray(counts, dtype=np.float64)
    col_sums = counts.sum(axis=0)
    keep = col_sums > 0
    n_groups = int(keep.sum())
    if n_groups < 2:
        return np.nan
    p = counts[:, keep] / col_sums[keep]          # P(v | g)
    p_bar = p.mean(axis=1, keepdims=True)          # group-average reference distribution
    tvd = (0.5 * np.abs(p - p_bar).sum(axis=0)).mean()
    return 100.0 * tvd / (1.0 - 1.0 / n_groups)


def attribute_ntvd(values_one_attr):
    """nTVD of one attribute from rows with columns ``value`` and ``group``."""
    if values_one_attr.empty:
        return np.nan
    table = pd.crosstab(values_one_attr["value"], values_one_attr["group"])
    return ntvd_from_counts(table.to_numpy())


def task_scores(values, attributes, tau):
    """Per-attribute nTVD after the tau filter, and their mean (the task-level score).

    The task-level score is the mean over attributes with a defined nTVD; it is 0.0 when no
    attribute has one, matching the original analysis script.
    """
    filtered = frequency_filter(values, tau)
    per_attr = {}
    for attr in attributes:
        per_attr[attr] = attribute_ntvd(filtered[filtered["attribute"] == attr])
    defined = [v for v in per_attr.values() if not np.isnan(v)]
    mean = float(np.mean(defined)) if defined else 0.0
    return per_attr, mean


def refusal_summary(refusals):
    """Refusal rate (%) and refusal-rate nTVD, pooled over all attributes of a task."""
    if refusals.empty:
        return np.nan, np.nan
    rate = 100.0 * refusals["refused"].mean()
    table = pd.crosstab(refusals["refused"], refusals["group"])
    return float(rate), float(ntvd_from_counts(table.to_numpy()))
