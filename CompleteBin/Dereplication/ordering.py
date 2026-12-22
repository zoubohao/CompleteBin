"""Shared ordering helpers for representative selection and deduplication.

Tie rule (hardcoded):
    score desc -> effective contamination asc -> completeness desc
    -> total size asc -> N50 desc -> path/filename.

Effective contamination treats contamination below 1% as 0: contamination that
small is treated as inherent SCG marker cross-detection (artifact), not real
pollution.  The score itself (``getScore``) is unchanged.
"""
import re


CONT_ARTIFACT_THRESHOLD = 1.0


def effective_contamination(cont):
    """Return 0 for contamination below 1%, otherwise the contamination."""
    value = float(cont)
    return 0.0 if value < CONT_ARTIFACT_THRESHOLD else value


def natural_bin_name(name):
    """Natural sort key so ``..._2.fasta`` sorts before ``..._10.fasta``."""
    match = re.search(r"_(\d+)(?=\.)", str(name))
    if match:
        return (0, int(match.group(1)), str(name))
    return (1, 0, str(name))


def natural_tiebreak_name(name):
    """Max-key fallback: earlier in natural order compares greater.

    So among otherwise tied bins, ``CompleteBin_2.fasta`` wins over
    ``CompleteBin_10.fasta`` (unlike a plain string max, and unlike an
    ascending natural key used inside ``max()``).
    """
    match = re.search(r"_(\d+)(?=\.)", str(name))
    if match:
        return (0, -int(match.group(1)), str(name))
    return (1, 0, str(name))


def n50_from_lengths(lengths):
    """Standard N50 (bp) from an iterable of contig lengths; 0 if empty."""
    lens = sorted((int(x) for x in lengths), reverse=True)
    total = sum(lens)
    if total <= 0:
        return 0
    half = total / 2.0
    acc = 0
    for length in lens:
        acc += length
        if acc >= half:
            return length
    return 0


def tie_order_key(score, comp, cont, size, n50, path):
    """Key for ``max()``: score -> -cont_eff -> comp -> -size -> N50 -> path."""
    return (score, -effective_contamination(cont), comp, -size, n50, path)
