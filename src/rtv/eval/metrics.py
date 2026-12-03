"""Metric suite for static accuracy, dynamic freshness/deletion, citations, and efficiency."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from rtv.types import AgentResult, EvalQuestion, ExpectedBehavior


def _norm_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def exact_match(pred: str, gold: str) -> float:
    return 1.0 if " ".join(_norm_tokens(pred)) == " ".join(_norm_tokens(gold)) else 0.0


def is_answer_correct(question: EvalQuestion, result: AgentResult) -> bool:
    if question.expected_behavior == ExpectedBehavior.ABSTAIN:
        return bool(result.abstained)
    if result.abstained:
        return False
    return exact_match(result.answer, question.gold_answer) == 1.0


def token_f1(pred: str, gold: str) -> float:
    p_toks = _norm_tokens(pred)
    g_toks = _norm_tokens(gold)
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(p_toks)
    recall = num_same / len(g_toks)
    return 2.0 * precision * recall / (precision + recall)


def citation_faithful(result: AgentResult, question: EvalQuestion) -> float:
    """1.0 if non-abstained answer has at least one citation from required_doc_ids
    whose verbatim span entails (contains) the gold answer."""
    if question.expected_behavior == ExpectedBehavior.ABSTAIN:
        return 1.0 if result.abstained else 0.0
    if result.abstained or not result.citations:
        return 0.0
    gold_norm = " ".join(_norm_tokens(question.gold_answer))
    req = set(question.required_doc_ids)
    for cit in result.citations:
        span_norm = " ".join(_norm_tokens(cit.span))
        if (not req or cit.doc_id in req) and gold_norm and gold_norm in span_norm:
            return 1.0
    return 0.0


@dataclass
class SystemSummary:
    system_name: str
    overall_acc: float
    static_acc: float
    added_acc: float
    edit_freshness: float
    deletion_compliance: float
    citation_faithfulness: float
    avg_hops: float
    avg_tokens: float
    avg_f1: float


def evaluate_system(
    system_name: str,
    questions: list[EvalQuestion],
    results: list[AgentResult],
) -> SystemSummary:
    by_qid = {r.question_id: r for r in results}

    all_scores: list[float] = []
    static_scores: list[float] = []
    added_scores: list[float] = []
    edit_scores: list[float] = []
    delete_scores: list[float] = []
    cite_scores: list[float] = []
    f1_scores: list[float] = []
    hops: list[int] = []
    tokens: list[int] = []

    for q in questions:
        r = by_qid[q.question_id]
        hops.append(r.retrieval_hops)
        tokens.append(r.tokens_used)

        if q.expected_behavior == ExpectedBehavior.ABSTAIN:
            score = 1.0 if r.abstained else 0.0
            f1 = score
        else:
            score = 0.0 if r.abstained else exact_match(r.answer, q.gold_answer)
            f1 = 0.0 if r.abstained else token_f1(r.answer, q.gold_answer)

        all_scores.append(score)
        f1_scores.append(f1)
        cite_scores.append(citation_faithful(r, q))

        if q.split == "static":
            static_scores.append(score)
        elif q.split == "added":
            added_scores.append(score)
        elif q.split == "edited":
            edit_scores.append(score)
        elif q.split == "deleted":
            delete_scores.append(score)

    def _avg(xs: list[float] | list[int]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    return SystemSummary(
        system_name=system_name,
        overall_acc=_avg(all_scores),
        static_acc=_avg(static_scores),
        added_acc=_avg(added_scores),
        edit_freshness=_avg(edit_scores),
        deletion_compliance=_avg(delete_scores),
        citation_faithfulness=_avg(cite_scores),
        avg_hops=_avg(hops),
        avg_tokens=_avg(tokens),
        avg_f1=_avg(f1_scores),
    )
