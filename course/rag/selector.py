from __future__ import annotations


def _entry_score(entry):
    # fused entries carry vector_score; keep backward-compatible score key.
    return entry.get("vector_score", entry.get("score", 0.0))


def compute_gap_delta(top1, top4):
    """Top1 相对 Top4 的分数差（Top1 score - Top4 score）。"""
    if top1 is None or top4 is None:
        raise ValueError("top1 and top4 must be provided for gap computation")
    return float(_entry_score(top1)) - float(_entry_score(top4))


def top_n_candidates(candidates, n):
    """按 score 降序取前 n 个候选。"""
    ordered = sorted(
        candidates,
        key=lambda item: item.get("score", -float("inf")),
        reverse=True,
    )
    return ordered[:n]


def select_adaptive_candidates(candidates, vector_scores, top_k, gap_delta):
    """按锁定 gap_delta 自适应选择 Top1/Top4 候选。

    判定规则：
      - gap_delta <= 0：关闭自适应，始终按 top_k 选择；
      - Top1 与末位候选的分数差 >= gap_delta：Top1 置信足够，选 Top1；
      - 否则：在候选池内按 top_k 选择（候选不足时取全部）。
    """
    if gap_delta <= 0 or not candidates:
        ordered = top_n_candidates(candidates, top_k)
        return ordered, list(vector_scores[: len(ordered)]), False, False, 0.0, gap_delta, "gap_delta_disabled_or_empty"

    # Keep the fused ranking: vector similarity is a decision signal only.
    ordered = candidates[:top_k]
    if len(ordered) == 1:
        return ordered, list(vector_scores[:1]), True, False, compute_gap_delta(ordered[0], ordered[0]), gap_delta, "only_one_candidate"

    gap = compute_gap_delta(ordered[0], ordered[-1])
    if gap >= gap_delta:
        return [ordered[0]], list(vector_scores[:1]), True, False, gap, gap_delta, "top1_confident_gap_greater_or_equal"

    if top_k > 1:
        return ordered, list(vector_scores[:top_k]), False, True, gap, gap_delta, "top4_used_gap_below_threshold"
    return [ordered[0]], list(vector_scores[:1]), True, False, gap, gap_delta, "fallback_top1"
