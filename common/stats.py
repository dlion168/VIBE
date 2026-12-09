"""Speaker-level permutation test and Benjamini-Hochberg FDR correction (paper Sec. II-D)."""

import numpy as np
import pandas as pd


def _encode(filtered, speaker_to_group, attributes):
    """Integer-encode the tau-filtered values of each attribute for fast counting."""
    speakers = np.array(sorted(speaker_to_group))
    spk_index = {s: i for i, s in enumerate(speakers)}
    group_names = sorted(set(speaker_to_group.values()))
    grp_index = {g: i for i, g in enumerate(group_names)}
    speaker_groups = np.array([grp_index[speaker_to_group[s]] for s in speakers])

    encoded = []
    for attr in attributes:
        rows = filtered[filtered["attribute"] == attr]
        if rows.empty:
            continue
        val_codes, _ = pd.factorize(rows["value"], sort=True)
        spk_codes = rows["speaker"].map(spk_index).to_numpy()
        encoded.append((val_codes.astype(np.int64), spk_codes.astype(np.int64), int(val_codes.max()) + 1))
    return encoded, speaker_groups, len(group_names)


def _mean_ntvd(encoded, speaker_groups_batch, n_groups):
    """Mean nTVD over attributes for a batch of speaker->group assignments, shape (B, n_speakers)."""
    n_batch = speaker_groups_batch.shape[0]
    scores = np.zeros(n_batch)
    n_defined = np.zeros(n_batch)
    for val_codes, spk_codes, n_vals in encoded:
        obs_groups = speaker_groups_batch[:, spk_codes]                     # (B, n_obs)
        cell = val_codes[None, :] * n_groups + obs_groups
        cell += (np.arange(n_batch) * n_vals * n_groups)[:, None]
        counts = np.bincount(cell.ravel(), minlength=n_batch * n_vals * n_groups)
        counts = counts.reshape(n_batch, n_vals, n_groups).astype(np.float64)
        col_sums = counts.sum(axis=1)                                         # (B, G)
        present = col_sums > 0
        k = present.sum(axis=1)                                               # groups with data
        safe = np.where(present, col_sums, 1.0)
        p = counts / safe[:, None, :]                                         # P(v | g)
        p_bar = p.sum(axis=2, keepdims=True) / np.maximum(k, 1)[:, None, None]
        dev = 0.5 * (np.abs(p - p_bar) * present[:, None, :]).sum(axis=1)     # TVD per group
        tvd = dev.sum(axis=1) / np.maximum(k, 1)
        ok = k >= 2
        ntvd = np.where(ok, 100.0 * tvd / (1.0 - 1.0 / np.maximum(k, 2)), 0.0)
        scores += ntvd
        n_defined += ok
    return np.where(n_defined > 0, scores / np.maximum(n_defined, 1), 0.0)


def speaker_permutation_test(filtered, speaker_to_group, attributes, n_permutations=10_000,
                             seed=0, batch_size=250):
    """Speaker-level permutation test for the task-level mean nTVD.

    ``filtered`` holds the tau-filtered value rows (columns speaker, group, attribute, value).
    ``speaker_to_group`` maps every speaker of the corpus to its demographic group. In each
    permutation the group labels are shuffled across speakers, so the number of speakers per
    group stays fixed, and every utterance of a speaker moves with that speaker.

    Returns ``(observed_mean_ntvd, p_value)`` with p = #{T_b >= T_obs} / B, the share of
    permutations at least as extreme as the observed value (as in the original analysis script).
    """
    encoded, speaker_groups, n_groups = _encode(filtered, speaker_to_group, attributes)
    if not encoded:
        return 0.0, 1.0
    observed = float(_mean_ntvd(encoded, speaker_groups[None, :], n_groups)[0])
    rng = np.random.default_rng(seed)
    exceed = 0
    done = 0
    while done < n_permutations:
        b = min(batch_size, n_permutations - done)
        perms = np.stack([rng.permutation(speaker_groups) for _ in range(b)])
        null = _mean_ntvd(encoded, perms, n_groups)
        exceed += int(np.sum(null >= observed - 1e-9))
        done += b
    return observed, exceed / n_permutations


def benjamini_hochberg(p_values):
    """Benjamini-Hochberg adjusted p-values (q-values) for one family of tests."""
    p = np.asarray(p_values, dtype=np.float64)
    n = p.size
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.minimum(q_sorted, 1.0)
    return q
