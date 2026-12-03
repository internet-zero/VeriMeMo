"""Core domain types for Remember, Then Verify."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class MutationType(str, Enum):
    ADD = "add"
    EDIT = "edit"
    DELETE = "delete"


class ExpectedBehavior(str, Enum):
    ANSWER = "answer"
    UPDATED_ANSWER = "updated_answer"
    ABSTAIN = "abstain"


class ConflictCase(str, Enum):
    AGREEMENT = "agreement"
    STALE_MEMORY = "stale_memory"
    DELETED_FACT = "deleted_fact"
    HALLUCINATED_MEMORY = "hallucinated_memory"
    RETRIEVAL_NOISE_MISS = "retrieval_noise_miss"
    UNVERIFIABLE_CLAIM = "unverifiable_claim"


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    timestamp: int = 0
    version: int = 1
    entities: list[str] = field(default_factory=list)
    topic: str = "general"
    superseded: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Tombstone:
    doc_id: str
    deleted_at: int
    entity_keys: list[str] = field(default_factory=list)
    reason: str = "deleted"


@dataclass
class Mutation:
    mutation_type: MutationType
    timestamp: int
    doc_id: str
    document: Document | None = None
    entity_keys: list[str] = field(default_factory=list)
    old_value: str | None = None
    new_value: str | None = None


@dataclass
class ReflectionQA:
    qa_id: str
    question: str
    answer: str
    step: str  # direct | indirect | consolidated | entity_surface | cross_doc
    source_doc_ids: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    timestamp: int = 0


@dataclass
class MemoryResponse:
    query: str
    answer: str
    entities: list[str] = field(default_factory=list)
    confidence: float = 0.0
    source_hints: list[str] = field(default_factory=list)
    shard_ids: list[str] = field(default_factory=list)
    tokens_used: int = 0


@dataclass
class RetrievedChunk:
    doc_id: str
    title: str
    text: str
    score: float
    timestamp: int
    from_hot_delta: bool = False
    superseded: bool = False
    entities: list[str] = field(default_factory=list)


@dataclass
class Citation:
    doc_id: str
    title: str
    timestamp: int
    span: str


@dataclass
class ConflictResolution:
    case: ConflictCase
    final_claim: str | None
    abstain: bool
    citations: list[Citation] = field(default_factory=list)
    rationale: str = ""
    trigger_requery: bool = False


@dataclass
class EvalQuestion:
    question_id: str
    question: str
    gold_answer: str
    expected_behavior: ExpectedBehavior
    required_doc_ids: list[str] = field(default_factory=list)
    split: str = "static"  # static | added | edited | deleted
    hops: int = 2
    entities: list[str] = field(default_factory=list)
    stale_answer: str | None = None


@dataclass
class AgentResult:
    system_name: str
    question_id: str
    answer: str
    abstained: bool
    citations: list[Citation] = field(default_factory=list)
    retrieval_hops: int = 0
    memory_queries: int = 0
    tokens_used: int = 0
    latency_ms: float = 0.0
    conflict_case: str | None = None
    trace: list[dict[str, Any]] = field(default_factory=list)
