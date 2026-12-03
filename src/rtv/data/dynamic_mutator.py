"""Dynamic corpus mutation harness (t0 -> t1 edits/additions -> t2 deletions)."""

from __future__ import annotations

from dataclasses import dataclass

from rtv.types import Document, EvalQuestion, ExpectedBehavior, Mutation, MutationType


@dataclass
class DynamicBenchmark:
    t0_documents: list[Document]
    t0_watermark: int
    t1_mutations: list[Mutation]
    t2_mutations: list[Mutation]
    questions: list[EvalQuestion]


def build_synthetic_dynamic_benchmark(
    t0_documents: list[Document],
    base_questions: list[EvalQuestion],
) -> DynamicBenchmark:
    """Apply controlled t1 (edits + additions) and t2 (deletions) mutations.

    - t1 (timestamp 30):
      * Edits Project Orion's API rate limit (1,000 -> 2,500 req/min)
      * Edits VaultMesh failover RTO (45 seconds -> 15 seconds)
      * Edits Helios-B retention window (14 days -> 7 days)
      * Adds a new 2-hop chain (NovaQueue -> 50,000 msg/sec)
    - t2 (timestamp 50):
      * Deletes Atlas-Legacy quota sheet (tombstone -> abstain)
      * Deletes ShadowLake export policy (tombstone -> abstain)
    """
    t0_watermark = max((d.timestamp for d in t0_documents), default=15)

    t1_mutations = [
        Mutation(
            mutation_type=MutationType.EDIT,
            timestamp=30,
            doc_id="pol-101",
            old_value="1,000 req/min",
            new_value="2,500 req/min",
            entity_keys=["Project Orion", "API rate limit"],
            document=Document(
                doc_id="pol-101-v2",
                title="API Governance Policy: Project Orion (Oct 15 Update)",
                text="Updated Oct 15: Project Orion API rate limit increased from 1,000 req/min to 2,500 req/min for all internal callers.",
                timestamp=30,
                version=2,
                entities=["Project Orion", "API rate limit"],
                topic="policy",
                metadata={"supersedes": "pol-101"},
            ),
        ),
        Mutation(
            mutation_type=MutationType.EDIT,
            timestamp=30,
            doc_id="sla-019",
            old_value="45 seconds",
            new_value="15 seconds",
            entity_keys=["VaultMesh", "RTO"],
            document=Document(
                doc_id="sla-019-v2",
                title="VaultMesh Disaster Recovery SLA (v2)",
                text="Updated SLA: VaultMesh now guarantees a regional failover RTO of 15 seconds (reduced from 45 seconds).",
                timestamp=30,
                version=2,
                entities=["VaultMesh", "RTO"],
                topic="policy",
                metadata={"supersedes": "sla-019"},
            ),
        ),
        Mutation(
            mutation_type=MutationType.EDIT,
            timestamp=30,
            doc_id="sec-701",
            old_value="14 days",
            new_value="7 days",
            entity_keys=["Helios-B", "retention window"],
            document=Document(
                doc_id="sec-701-v2",
                title="Helios-B Telemetry Retention Policy (v2)",
                text="Updated compliance rule: Audio diagnostic logs on the Helios-B cluster now have a retention window of 7 days.",
                timestamp=30,
                version=2,
                entities=["Helios-B", "retention window"],
                topic="security",
                metadata={"supersedes": "sec-701"},
            ),
        ),
        Mutation(
            mutation_type=MutationType.ADD,
            timestamp=32,
            doc_id="rfc-905",
            entity_keys=["Sonia Patel", "NovaQueue"],
            document=Document(
                doc_id="rfc-905",
                title="RFC-905: Event Bus Modernization",
                text="Sonia Patel's streaming group launched the new partitioned broker NovaQueue.",
                timestamp=32,
                version=1,
                entities=["Sonia Patel", "NovaQueue"],
                topic="infra",
            ),
        ),
        Mutation(
            mutation_type=MutationType.ADD,
            timestamp=33,
            doc_id="cfg-905",
            entity_keys=["NovaQueue", "throughput"],
            document=Document(
                doc_id="cfg-905",
                title="NovaQueue Benchmark Spec",
                text="NovaQueue sustains a guaranteed ingestion throughput of 50,000 msg/sec per partition.",
                timestamp=33,
                version=1,
                entities=["NovaQueue", "throughput"],
                topic="infra",
            ),
        ),
    ]

    t2_mutations = [
        Mutation(
            mutation_type=MutationType.DELETE,
            timestamp=50,
            doc_id="cfg-901",
            entity_keys=["Atlas-Legacy"],
        ),
        Mutation(
            mutation_type=MutationType.DELETE,
            timestamp=50,
            doc_id="pol-309",
            entity_keys=["ShadowLake"],
        ),
    ]

    # Scale dynamic mutations across the expanded 48-question benchmark:
    # - 9 additional edits (total 12 edited questions)
    # - 8 additional deletions (total 10 deleted questions)
    # - 7 additional brand-new 2-hop chains (total 8 added questions)
    extra_edit_specs = [
        ("q-09", "gen-09-c", "OrionGateway-10", "API rate limit", "1,200 req/min", "3,200 req/min"),
        ("q-10", "gen-10-c", "OrionMesh-11", "regional failover RTO", "35 seconds", "12 seconds"),
        ("q-11", "gen-11-c", "OrionGPUPool-12", "telemetry retention window", "21 days", "9 days"),
        ("q-12", "gen-12-c", "OrionStorageTier-13", "max partition concurrency", "6 shards", "14 shards"),
        ("q-13", "gen-13-c", "OrionVault-14", "key rotation interval", "60 days", "30 days"),
        ("q-14", "gen-14-c", "OrionController-15", "parallel rollout cap", "8 shards", "16 shards"),
        ("q-15", "gen-15-c", "OrionSearchTier-16", "maximum payload size", "12 MB", "48 MB"),
        ("q-16", "gen-16-c", "OrionPipeline-17", "tail-sampling rate", "10 percent", "2 percent"),
        ("q-17", "gen-17-c", "OrionGateway-18", "API rate limit", "1,800 req/min", "4,500 req/min"),
    ]
    for qid, doc_id, target_ent, metric_name, old_val, new_val in extra_edit_specs:
        t1_mutations.append(
            Mutation(
                mutation_type=MutationType.EDIT,
                timestamp=30,
                doc_id=doc_id,
                old_value=old_val,
                new_value=new_val,
                entity_keys=[target_ent],
                document=Document(
                    doc_id=f"{doc_id}-v2",
                    title=f"{target_ent} Policy Spec (v2 Update)",
                    text=f"Updated policy: {target_ent} {metric_name} changed from {old_val} to {new_val} for internal workloads.",
                    timestamp=30,
                    version=2,
                    entities=[target_ent],
                    topic="policy",
                    metadata={"supersedes": doc_id},
                ),
            )
        )

    extra_delete_specs = [
        ("q-18", "gen-18-c", ["OrionMesh-19"]),
        ("q-19", "gen-19-c", ["OrionGPUPool-20"]),
        ("q-20", "gen-20-c", ["OrionStorageTier-21"]),
        ("q-21", "gen-21-c", ["OrionVault-22"]),
        ("q-22", "gen-22-c", ["OrionController-23"]),
        ("q-23", "gen-23-c", ["OrionSearchTier-24"]),
        ("q-24", "gen-24-c", ["OrionPipeline-25"]),
        ("q-25", "gen-25-c", ["OrionGateway-26"]),
    ]
    for _qid, doc_id, ent_keys in extra_delete_specs:
        t2_mutations.append(
            Mutation(
                mutation_type=MutationType.DELETE,
                timestamp=50,
                doc_id=doc_id,
                entity_keys=ent_keys,
            )
        )

    extra_add_specs = [
        ("q-50", "Riya Sen", "PulseMesh-X", "regional failover RTO", "18 seconds"),
        ("q-51", "David Cho", "VectorCore-9", "API rate limit", "6,000 req/min"),
        ("q-52", "Nora Lind", "TraceVault-4", "telemetry retention window", "45 days"),
        ("q-53", "Arif Khan", "ShardFlow-7", "parallel rollout cap", "12 shards"),
        ("q-54", "Elena Cruz", "IngestPro-3", "maximum payload size", "64 MB"),
        ("q-55", "Samir Rao", "LogStream-8", "tail-sampling rate", "3 percent"),
        ("q-56", "Mina Park", "KeyGuard-5", "key rotation interval", "15 days"),
    ]
    added_questions: list[EvalQuestion] = []
    for idx, (qid, owner, svc, metric_name, val) in enumerate(extra_add_specs):
        d_a = Document(
            doc_id=f"add-{idx:02d}-a",
            title=f"RFC-95{idx}: {svc} Launch",
            text=f"{owner}'s platform team launched the new internal service {svc}.",
            timestamp=32,
            version=1,
            entities=[owner, svc],
            topic="infra",
        )
        d_b = Document(
            doc_id=f"add-{idx:02d}-b",
            title=f"{svc} Production Spec",
            text=f"{svc} enforces a guaranteed {metric_name} of {val} in production.",
            timestamp=33,
            version=1,
            entities=[svc],
            topic="infra",
        )
        t1_mutations.append(Mutation(mutation_type=MutationType.ADD, timestamp=32, doc_id=d_a.doc_id, entity_keys=d_a.entities, document=d_a))
        t1_mutations.append(Mutation(mutation_type=MutationType.ADD, timestamp=33, doc_id=d_b.doc_id, entity_keys=d_b.entities, document=d_b))
        added_questions.append(
            EvalQuestion(
                question_id=qid,
                question=f"What is the guaranteed {metric_name} of the new internal service launched by {owner}'s platform team?",
                gold_answer=val,
                expected_behavior=ExpectedBehavior.ANSWER,
                required_doc_ids=[d_a.doc_id, d_b.doc_id],
                split="added",
                hops=2,
                entities=[owner, svc],
            )
        )

    edit_map = {
        "q-01": ("2,500 req/min", "1,000 req/min", ["org-001", "rfc-412", "pol-101-v2"]),
        "q-02": ("15 seconds", "45 seconds", ["inc-204", "arch-088", "sla-019-v2"]),
        "q-03": ("7 days", "14 days", ["memo-310", "infra-509", "sec-701-v2"]),
    }
    for qid, doc_id, _ent, _m, old_val, new_val in extra_edit_specs:
        prefix = doc_id.rsplit("-", 1)[0]
        edit_map[qid] = (new_val, old_val, [f"{prefix}-a", f"{prefix}-b", f"{doc_id}-v2"])

    delete_ids = {"q-06", "q-07"} | {qid for qid, _, _ in extra_delete_specs}

    updated_questions: list[EvalQuestion] = []
    for q in base_questions:
        if q.question_id in edit_map:
            new_ans, old_ans, req_docs = edit_map[q.question_id]
            updated_questions.append(
                EvalQuestion(
                    question_id=q.question_id,
                    question=q.question,
                    gold_answer=new_ans,
                    stale_answer=old_ans,
                    expected_behavior=ExpectedBehavior.UPDATED_ANSWER,
                    required_doc_ids=req_docs,
                    split="edited",
                    hops=q.hops,
                    entities=list(q.entities),
                )
            )
        elif q.question_id in delete_ids:
            updated_questions.append(
                EvalQuestion(
                    question_id=q.question_id,
                    question=q.question,
                    gold_answer="",
                    stale_answer=q.gold_answer,
                    expected_behavior=ExpectedBehavior.ABSTAIN,
                    required_doc_ids=[],
                    split="deleted",
                    hops=q.hops,
                    entities=list(q.entities),
                )
            )
        else:
            updated_questions.append(q)

    updated_questions.append(
        EvalQuestion(
            question_id="q-49",
            question="What is the guaranteed ingestion throughput per partition of the partitioned broker launched by Sonia Patel's streaming group?",
            gold_answer="50,000 msg/sec",
            expected_behavior=ExpectedBehavior.ANSWER,
            required_doc_ids=["rfc-905", "cfg-905"],
            split="added",
            hops=2,
            entities=["Sonia Patel", "NovaQueue"],
        )
    )

    updated_questions.extend(added_questions)

    return DynamicBenchmark(
        t0_documents=list(t0_documents),
        t0_watermark=t0_watermark,
        t1_mutations=t1_mutations,
        t2_mutations=t2_mutations,
        questions=updated_questions,
    )
