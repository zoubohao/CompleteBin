"""
Post-Galah de-duplication for CompleteBin output MAGs.

Removes redundant bins that are > 97.8% contained within another bin,
keeping the best bin per containment cluster.  By default every bin is
eligible (completeness <= 100%, length >= 0 bp); callers may lower the
``completeness`` or raise ``mag_length_threshold`` to restrict the scope.

Uses the same ``getScore`` with piecewise contamination penalty as galah_utils.

Usage (after ``collect_galah_result_with_SCGs``)::

    from CompleteBin.Dereplication.post_galah_dedup import post_galah_dedup
    post_galah_dedup(output_folder=outputBinFolder)
"""


import os
import subprocess
from collections import defaultdict

import numpy as np

from CompleteBin.IO import readFasta, readMetaInfo
from CompleteBin.logger import get_logger
from CompleteBin.Dereplication.galah_utils import getScore
from CompleteBin.Dereplication.ordering import (
    natural_bin_name,
    natural_tiebreak_name,
    n50_from_lengths,
    tie_order_key,
)

logger = get_logger()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _summed_length(name2seq):
    return sum(len(seq) for seq in name2seq.values())


def _run_skani_dist(bin_paths, tmp_dir):
    """Run ``skani dist`` on a set of bin FASTA files.

    Returns a square matrix of aligned fractions (float, 0-1) where
    M[i][j] = aligned fraction of query j vs reference i.
    """
    n = len(bin_paths)
    if n <= 1:
        return np.eye(n)

    out_file = os.path.join(tmp_dir, "skani_output.tsv")
    # skani dist expects FASTA files, not a list file.  Pass each path
    # as a separate -q/-r argument for all-vs-all comparison.
    cmd = ["skani", "dist", "-t", "8", "-o", out_file]
    for p in bin_paths:
        cmd.extend(["-q", p])
    for p in bin_paths:
        cmd.extend(["-r", p])
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        logger.error("skani dist failed: %s", e.stderr)
        raise RuntimeError(f"skani dist failed: {e.stderr}") from e
    if not os.path.exists(out_file):
        raise RuntimeError(
            f"skani dist finished but output {out_file!r} was not created")

    # Parse skani output: columns: Ref, Query, ANI, AlignedRef, AlignedQuery, ...
    matrix = np.eye(n)
    path_to_idx = {p: i for i, p in enumerate(bin_paths)}
    with open(out_file, "r") as fh:
        for line in fh:
            if line.startswith("Ref") or not line.strip():
                continue
            parts = line.strip().split("\t")
            if len(parts) < 5:
                continue
            ref_idx = path_to_idx.get(parts[0])
            query_idx = path_to_idx.get(parts[1])
            if ref_idx is None or query_idx is None:
                continue
            # AlignedRef = fraction of reference covered (col 3)
            # AlignedQuery = fraction of query covered (col 4)
            try:
                aligned_ref = float(parts[3])
                aligned_query = float(parts[4])
                matrix[ref_idx][query_idx] = aligned_query / 100.0  # query in ref
                matrix[query_idx][ref_idx] = aligned_ref / 100.0   # ref in query
            except (ValueError, IndexError):
                pass

    return matrix


def _connected_components(n, edges):
    """Union-Find connected components."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    for a, b in edges:
        union(a, b)
    comps = defaultdict(list)
    for i in range(n):
        comps[find(i)].append(i)
    return list(comps.values())


# ---------------------------------------------------------------------------
# Bin dedup by containment
# ---------------------------------------------------------------------------

def dedup_lowcomp_bins(bin_paths, quality_map, tmp_dir, details_map=None):
    """De-duplicate bins by skani containment (historically low-comp bins).

    Clusters bins that are >= 97.8% mutually contained and keeps the best
    bin per cluster using the shared tie rule: score -> effective
    contamination (cont < 1% treated as 0) -> completeness -> total size
    (shorter first) -> N50 (larger first) -> natural filename (earlier
    natural name wins: CompleteBin_2 before CompleteBin_10).

    Parameters
    ----------
    bin_paths : list of str
        Paths to bin FASTA files.
    quality_map : dict
        {bin_path: (comp, contam, quality_label)}
    tmp_dir : str
        Temporary directory for skani output.
    details_map : dict, optional
        {bin_path: (size, n50)}.  Computed by reading each FASTA when omitted.

    Returns
    -------
    list of str
        De-duplicated bin paths (one per containment super-cluster).
    """
    n = len(bin_paths)
    if n <= 1:
        return list(bin_paths)

    logger.info("--> Post-Galah dedup: %d bins, computing containment ...", n)

    aligned = _run_skani_dist(bin_paths, tmp_dir)
    if details_map is None:
        details_map = {}
        for path in bin_paths:
            name2seq = readFasta(path)
            details_map[path] = (
                _summed_length(name2seq),
                n50_from_lengths(len(seq) for seq in name2seq.values()),
            )

    # containment[i][j] = max(aligned_i_j, aligned_j_i)
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            cont = max(aligned[i][j], aligned[j][i])
            if cont >= 0.978:
                edges.append((i, j))
                logger.debug(
                    "  low-comp containment: %s <-> %s = %.3f",
                    os.path.basename(bin_paths[i])[:30],
                    os.path.basename(bin_paths[j])[:30],
                    cont,
                )

    components = _connected_components(n, edges)

    kept = []
    n_removed = 0
    for component in components:
        if len(component) == 1:
            kept.append(bin_paths[component[0]])
        else:
            # SELECT best by the shared score/tie rule (quality, size, N50).
            best_idx = None
            best_key = None
            for idx in component:
                path = bin_paths[idx]
                qv = quality_map[path]
                size, n50 = details_map[path]
                key = tie_order_key(
                    getScore(qv), qv[0], qv[1], size, n50,
                    natural_tiebreak_name(os.path.basename(path)))
                if best_key is None or key > best_key:
                    best_key = key
                    best_idx = idx
            kept.append(bin_paths[best_idx])
            n_removed += len(component) - 1

    logger.info(
        "  bin dedup: %d -> %d bins (%d redundant removed)",
        n, len(kept), n_removed,
    )
    return kept


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def _rewrite_metainfo(output_folder):
    """Keep only MetaInfo.tsv rows whose bin FASTA still exists."""
    meta_path = os.path.join(output_folder, "MetaInfo.tsv")
    fasta_names = {f for f in os.listdir(output_folder)
                   if f.endswith(".fasta") or f.endswith(".fa")}
    rows = []
    row_names = set()
    with open(meta_path, "r") as fh:
        for line in fh:
            if not line.strip():
                continue
            name = line.split("\t", 1)[0]
            if name in fasta_names:
                rows.append(line if line.endswith("\n") else line + "\n")
                row_names.add(name)
    missing = sorted(fasta_names - row_names)
    if missing:
        raise RuntimeError(
            f"MetaInfo.tsv is missing rows for FASTA files: {missing[:5]}")
    tmp_path = meta_path + ".tmp"
    with open(tmp_path, "w") as wh:
        wh.writelines(rows)
    os.replace(tmp_path, meta_path)
    return len(rows)


def post_galah_dedup(
    output_folder,
    tmp_dir=None,
    mag_length_threshold=0,
    completeness=100.
):
    """Run post-Galah dedup on output MAGs.

    Removes redundant bins that are >= 97.8% contained within another bin
    (measured by skani aligned fraction), keeping the best bin per
    containment cluster by the shared score/tie rule.  By default every bin
    is eligible (completeness <= 100%, length >= 0 bp).

    Parameters
    ----------
    output_folder : str
        Folder containing the output bin FASTA files and MetaInfo.tsv.
    tmp_dir : str, optional
        Temporary directory for skani.  Defaults to ``output_folder/post_galah_tmp``.
    mag_length_threshold : int
        Minimum total bp for a bin to be considered (default 0: no length gate).
    completeness : float
        Maximum completeness (inclusive) for a bin to be considered
        (default 100: every bin qualifies).

    Returns
    -------
    None (modifies output_folder in-place).
    """
    if tmp_dir is None:
        tmp_dir = os.path.join(output_folder, "post_galah_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    # --- Read SCG quality ---
    scg_meta, _, _, _ = readMetaInfo(os.path.join(output_folder, "MetaInfo.tsv"), 2, 3)

    # --- Scan output folder for bin FASTA files ---
    bin_paths = []
    for fname in sorted(os.listdir(output_folder), key=natural_bin_name):
        if fname.endswith(".fasta") or fname.endswith(".fa"):
            bin_paths.append(os.path.join(output_folder, fname))

    if not bin_paths:
        logger.warning("No bin FASTA files found in %s", output_folder)
        return

    logger.info("--> Post-Galah dedup: %d bins in output folder", len(bin_paths))

    # --- Select candidate bins (default: all bins) ---
    candidate_paths = []
    quality_map = {}  # {path: (comp, contam, quality_label)}
    details_map = {}  # {path: (size, n50)}
    missing_meta = []

    for bp in bin_paths:
        fname = os.path.basename(bp)
        if fname not in scg_meta:
            missing_meta.append(fname)
            continue
        qv = scg_meta[fname]
        quality_map[bp] = qv
        comp = qv[0]
        name2seq = readFasta(bp)
        size = _summed_length(name2seq) if name2seq else 0
        n50 = n50_from_lengths(len(seq) for seq in name2seq.values())
        details_map[bp] = (size, n50)
        if size < mag_length_threshold:
            continue
        if comp <= completeness:
            candidate_paths.append(bp)
    if missing_meta:
        raise RuntimeError(
            f"MetaInfo.tsv is missing {len(missing_meta)} bin(s): "
            f"{missing_meta[:5]}")

    logger.info(
        "  Selected: %d bins for containment dedup (comp <= %.0f%%, >= %d bp)",
        len(candidate_paths), completeness, mag_length_threshold,
    )

    # --- Containment dedup ---
    kept = candidate_paths
    if len(candidate_paths) > 1:
        kept = dedup_lowcomp_bins(candidate_paths, quality_map, tmp_dir,
                                  details_map=details_map)
        # Remove discarded bins
        keep_set = set(kept)
        removed = [bp for bp in candidate_paths if bp not in keep_set]
        for bp in removed:
            try:
                os.remove(bp)
            except OSError:
                pass
        if removed:
            def _tier(comp, cont):
                if comp >= 90 and cont <= 5:
                    return "HQ"
                if comp >= 50 and cont <= 10:
                    return "MQ"
                return "LQ"
            removed_details = [
                (os.path.basename(bp), quality_map[bp][0], quality_map[bp][1],
                 _tier(quality_map[bp][0], quality_map[bp][1]))
                for bp in removed
            ]
            counts = {t: sum(1 for d in removed_details if d[3] == t)
                      for t in ("HQ", "MQ", "LQ")}
            logger.info(
                "  removed bins (%d): HQ=%d MQ=%d LQ=%d; details=%s",
                len(removed), counts["HQ"], counts["MQ"], counts["LQ"],
                removed_details)

    # --- Keep MetaInfo.tsv consistent with the remaining FASTA files ---
    n_meta_rows = _rewrite_metainfo(output_folder)

    # --- Cleanup ---
    try:
        import shutil
        shutil.rmtree(tmp_dir)
    except OSError:
        pass

    final_count = len([f for f in os.listdir(output_folder)
                       if f.endswith(".fasta") or f.endswith(".fa")])
    if final_count != n_meta_rows:
        raise RuntimeError(
            f"post-Galah dedup consistency error: {final_count} FASTA files "
            f"but {n_meta_rows} MetaInfo rows")
    logger.info("--> Post-Galah dedup complete: %d final bins, %d MetaInfo rows",
                final_count, n_meta_rows)
