"""DynaHop-220: Large-Scale Dynamic Multi-Hop Benchmark (2, 3, and 4 Hops).

Constructs 220 multi-hop questions grounded in 680+ enterprise architecture,
governance, security, and SRE documents across four dynamic regimes:
  - Static (90 Qs across 2, 3, and 4 hops)
  - Edited (50 Qs: 36 terminal-policy revisions + 14 intermediate bridge re-routes)
  - Added  (40 Qs: post-watermark 2-hop and 3-hop service launches)
  - Deleted (40 Qs: GDPR / security decommissions across 2, 3, and 4 hops,
             including 6 subtle indirect-entity tombstones)
Also provides `RealisticLoRAMemoryWrapper` to model finite-rank LoRA capacity
noise (hop-dependent entity drop + numeric value confabulation) across random seeds.
"""

from __future__ import annotations

import hashlib
import random
import re

from rtv.data.dynamic_mutator import DynamicBenchmark
from rtv.memory_model.train_lora import ParametricMemoryModel
from rtv.types import (
    Document,
    EvalQuestion,
    ExpectedBehavior,
    MemoryResponse,
    Mutation,
    MutationType,
)

_FIRST_NAMES = [
    "Priya", "Marcus", "Elena", "Kenji", "Aarav", "Lina", "Carlos", "Hannah",
    "Devon", "Nadia", "Tomasz", "Maya", "Rohan", "Claire", "Samir", "Eva",
    "Omar", "Grace", "Lucas", "Ananya", "Noah", "Sofia", "Victor", "Zara",
    "Liam", "Meera", "Daniel", "Chloe", "Arjun", "Freya", "Mateo", "Kavya",
    "Ethan", "Yuki", "Isha", "Ben", "Tessa", "Kiran", "Amara", "Owen",
    "Felix", "Diya", "Leo", "Sora", "Tariq", "Clara", "Viktor", "Rafael",
    "Nora", "David", "Sonia", "Riya", "Mina", "Haruto", "Ingrid", "Kofi",
    "Camila", "Darius", "Leila", "Henrik",
]

_LAST_NAMES = [
    "Nair", "Vance", "Rostova", "Sato", "Mehta", "Zhou", "Silva", "Kim",
    "Brooks", "Al-Mansoor", "Nowak", "Lin", "Kapoor", "Dubois", "Patel", "Lindqvist",
    "Farooq", "Okafor", "Meyer", "Rao", "Takahashi", "Rossi", "Chen", "Ahmed",
    "O'Connor", "Iyer", "Park", "Bennett", "Verma", "Hansen", "Cruz", "Ross",
    "Tanaka", "Sharma", "Morales", "Reid", "Das", "Diallo", "Grant", "Sen",
    "Weber", "Menon", "Santos", "Osei", "Petrov", "Lind", "Cho", "Watanabe",
    "Nordin", "Mensah", "Delgado", "Sterling", "Haddad", "Bergman",
]

_DOMAINS = [
    ("payments", "Ledger", "Gateway", "BillingPool", "API rate limit", "req/min",
     ["1,000 req/min", "1,400 req/min", "1,800 req/min", "2,200 req/min", "2,600 req/min", "3,000 req/min"]),
    ("reliability", "Broker", "Mesh", "FailoverCell", "regional failover RTO", "seconds",
     ["20 seconds", "30 seconds", "40 seconds", "45 seconds", "55 seconds", "65 seconds"]),
    ("ai", "Encoder", "InferenceTier", "GPUPool", "telemetry retention window", "days",
     ["10 days", "14 days", "21 days", "28 days", "35 days", "60 days"]),
    ("storage", "Engine", "StorageTier", "ShardCluster", "max partition concurrency", "shards",
     ["4 shards", "6 shards", "8 shards", "10 shards", "12 shards", "16 shards"]),
    ("security", "TokenProxy", "KeyVault", "HSMRing", "key rotation interval", "days",
     ["15 days", "30 days", "45 days", "60 days", "75 days", "90 days"]),
    ("search", "Indexer", "SearchTier", "VectorNode", "maximum payload size", "MB",
     ["8 MB", "12 MB", "16 MB", "24 MB", "32 MB", "48 MB"]),
    ("observability", "Collector", "TracePipeline", "IngestRing", "tail-sampling rate", "percent",
     ["2 percent", "4 percent", "5 percent", "8 percent", "10 percent", "15 percent"]),
    ("streaming", "Queue", "StreamBus", "PartitionGroup", "ingestion throughput", "msg/sec",
     ["25,000 msg/sec", "40,000 msg/sec", "50,000 msg/sec", "75,000 msg/sec", "90,000 msg/sec", "110,000 msg/sec"]),
]


def _owner_name(idx: int) -> str:
    f = _FIRST_NAMES[idx % len(_FIRST_NAMES)]
    l = _LAST_NAMES[(idx * 7 + 3) % len(_LAST_NAMES)]
    return f"{f} {l}-{idx:03d}" if idx >= 180 else f"{f} {l}"


def _unique_owners(count: int) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    step = 0
    while len(result) < count:
        f = _FIRST_NAMES[step % len(_FIRST_NAMES)]
        l = _LAST_NAMES[((step // len(_FIRST_NAMES)) * 11 + step * 3) % len(_LAST_NAMES)]
        cand = f"{f} {l}"
        if cand not in seen:
            seen.add(cand)
            result.append(cand)
        step += 1
    return result


def _revised_value(old_val: str, idx: int) -> str:
    m = re.search(r"(\d[\d,]*)", old_val)
    if not m:
        return old_val
    num = int(m.group(1).replace(",", ""))
    if "req/min" in old_val or "msg/sec" in old_val:
        new_num = num * 2 + ((idx % 4) + 1) * 250
    elif "seconds" in old_val:
        new_num = max(5, num // 2 - (idx % 3) * 2)
    else:
        new_num = num * 2 + (idx % 3) * 2 + 2
    fmt = f"{new_num:,}" if "," in m.group(1) else str(new_num)
    return old_val[: m.start(1)] + fmt + old_val[m.end(1) :]


def build_dynahop_220_benchmark(distractor_multiplier: int = 2) -> DynamicBenchmark:
    """Build the 220-question dynamic multi-hop benchmark (2, 3, and 4 hops).

    Composition of the 220 questions:
      - 180 pre-watermark chains in t_0 (50 2-hop, 80 3-hop, 50 4-hop):
          * 90 remain Static
          * 50 are Edited at t_1 (36 leaf policy updates + 14 intermediate bridge re-routes)
          * 40 are Deleted at t_2 (34 terminal-entity tombstones + 6 leaf-only tombstones)
      - 40 post-watermark chains Added at t_1 (20 2-hop + 20 3-hop)
    Total base + delta + distractor corpus size (multiplier=2): ~730 documents.
    """
    owners = _unique_owners(240)
    t0_docs: list[Document] = []
    base_questions: list[EvalQuestion] = []
    chain_meta: dict[str, dict[str, object]] = {}

    # 180 t_0 chains: indices 0..49 -> 2-hop, 50..129 -> 3-hop, 130..179 -> 4-hop
    for i in range(180):
        dom, kind1, kind2, kind3, metric_name, _unit, vals = _DOMAINS[i % len(_DOMAINS)]
        owner = owners[i]
        val = vals[(i // len(_DOMAINS)) % len(vals)]
        qid = f"dh-{i + 1:03d}"

        if i < 50:
            hops = 2
            svc_target = f"Atlas{kind2}-{i + 101:03d}"
            d1 = Document(
                doc_id=f"dh-{i + 1:03d}-d1",
                title=f"{dom.title()} Ownership Charter #{i + 1:03d}",
                text=f"{owner} architected the production {kind2.lower()} codenamed {svc_target}.",
                timestamp=10,
                entities=[owner, svc_target],
                topic=dom,
            )
            d2 = Document(
                doc_id=f"dh-{i + 1:03d}-d2",
                title=f"{svc_target} Governance Policy",
                text=f"{svc_target} enforces a configured {metric_name} of {val} across production tenants.",
                timestamp=14,
                entities=[svc_target],
                topic=dom,
            )
            t0_docs.extend([d1, d2])
            req_ids = [d1.doc_id, d2.doc_id]
            ents = [owner, svc_target]
            q_text = (
                f"What is the configured {metric_name} of the production {kind2.lower()} "
                f"architected by {owner}?"
            )
            chain_meta[qid] = {
                "hops": 2,
                "domain": dom,
                "metric_name": metric_name,
                "leaf_doc_id": d2.doc_id,
                "leaf_entity": svc_target,
                "bridge_doc_id": d1.doc_id,
                "bridge_src": owner,
                "req_ids": req_ids,
                "val": val,
                "kind_leaf": kind2,
            }
        elif i < 130:
            hops = 3
            svc_legacy = f"Legacy{kind1}-{i + 101:03d}"
            svc_target = f"Orion{kind2}-{i + 101:03d}"
            d1 = Document(
                doc_id=f"dh-{i + 1:03d}-d1",
                title=f"{dom.title()} Squad Charter #{i + 1:03d}",
                text=f"{owner}'s engineering squad originally built the {kind1.lower()} {svc_legacy}.",
                timestamp=10,
                entities=[owner, svc_legacy],
                topic=dom,
            )
            d2 = Document(
                doc_id=f"dh-{i + 1:03d}-d2",
                title=f"RFC-{1000 + i}: {svc_legacy} Sunset Migration",
                text=f"Under the platform migration, {svc_legacy} was superseded by the {kind2.lower()} {svc_target}.",
                timestamp=12,
                entities=[svc_legacy, svc_target],
                topic=dom,
            )
            d3 = Document(
                doc_id=f"dh-{i + 1:03d}-d3",
                title=f"{svc_target} Runtime Policy",
                text=f"{svc_target} enforces a configured {metric_name} of {val} for internal workloads.",
                timestamp=15,
                entities=[svc_target],
                topic=dom,
            )
            t0_docs.extend([d1, d2, d3])
            req_ids = [d1.doc_id, d2.doc_id, d3.doc_id]
            ents = [owner, svc_legacy, svc_target]
            q_text = (
                f"What is the configured {metric_name} of the {kind2.lower()} that superseded "
                f"the {kind1.lower()} built by {owner}'s engineering squad?"
            )
            chain_meta[qid] = {
                "hops": 3,
                "domain": dom,
                "metric_name": metric_name,
                "leaf_doc_id": d3.doc_id,
                "leaf_entity": svc_target,
                "bridge_doc_id": d2.doc_id,
                "bridge_src": svc_legacy,
                "req_ids": req_ids,
                "val": val,
                "kind_leaf": kind2,
            }
        else:
            hops = 4
            svc_legacy = f"Core{kind1}-{i + 101:03d}"
            svc_tier = f"Nexus{kind2}-{i + 101:03d}"
            svc_pool = f"Helios{kind3}-{i + 101:03d}"
            d1 = Document(
                doc_id=f"dh-{i + 1:03d}-d1",
                title=f"{dom.title()} Architecture Note #{i + 1:03d}",
                text=f"{owner}'s division designed the foundational {kind1.lower()} {svc_legacy}.",
                timestamp=9,
                entities=[owner, svc_legacy],
                topic=dom,
            )
            d2 = Document(
                doc_id=f"dh-{i + 1:03d}-d2",
                title=f"{svc_legacy} Service Routing Spec",
                text=f"{svc_legacy} routes all production traffic through the {kind2.lower()} {svc_tier}.",
                timestamp=11,
                entities=[svc_legacy, svc_tier],
                topic=dom,
            )
            d3 = Document(
                doc_id=f"dh-{i + 1:03d}-d3",
                title=f"{svc_tier} Cluster Placement",
                text=f"{svc_tier} runs exclusively on the dedicated cluster pool {svc_pool}.",
                timestamp=13,
                entities=[svc_tier, svc_pool],
                topic=dom,
            )
            d4 = Document(
                doc_id=f"dh-{i + 1:03d}-d4",
                title=f"{svc_pool} Governance Quota",
                text=f"{svc_pool} enforces a configured {metric_name} of {val} across tenant workloads.",
                timestamp=15,
                entities=[svc_pool],
                topic=dom,
            )
            t0_docs.extend([d1, d2, d3, d4])
            req_ids = [d1.doc_id, d2.doc_id, d3.doc_id, d4.doc_id]
            ents = [owner, svc_legacy, svc_tier, svc_pool]
            q_text = (
                f"What is the configured {metric_name} of the dedicated cluster pool hosting "
                f"the {kind2.lower()} routed by the {kind1.lower()} designed by {owner}'s division?"
            )
            chain_meta[qid] = {
                "hops": 4,
                "domain": dom,
                "metric_name": metric_name,
                "leaf_doc_id": d4.doc_id,
                "leaf_entity": svc_pool,
                "bridge_doc_id": d3.doc_id,
                "bridge_src": svc_tier,
                "req_ids": req_ids,
                "val": val,
                "kind_leaf": kind3,
            }

        base_questions.append(
            EvalQuestion(
                question_id=qid,
                question=q_text,
                gold_answer=val,
                expected_behavior=ExpectedBehavior.ANSWER,
                required_doc_ids=req_ids,
                split="static",
                hops=hops,
                entities=ents,
            )
        )

    # Add hard entity-sharing near-miss distractors (staging notes, historical drafts, QBR mentions)
    for mult in range(max(1, distractor_multiplier)):
        for j in range(60):
            dom, _k1, kind2, _k3, metric_name, _unit, vals = _DOMAINS[j % len(_DOMAINS)]
            ref_owner = owners[(j * 3) % 180]
            decoy_val = _revised_value(vals[(j + 2) % len(vals)], j + 7)
            if j % 2 == 0:
                # Entity-sharing biography / roadmap note (mentions real owner, no production quota)
                t0_docs.append(
                    Document(
                        doc_id=f"dh-dist-{mult}-{j:03d}",
                        title=f"Quarterly Engineering All-Hands Summary #{j + 1} (v{mult + 1})",
                        text=(
                            f"{ref_owner} shared quarterly latency benchmarks and onboarding milestones "
                            f"for the {dom} organization during the Q{1 + (j % 4)} review."
                        ),
                        timestamp=6,
                        entities=[ref_owner],
                        topic=dom,
                    )
                )
            else:
                # Near-miss ephemeral sandbox policy with same metric phrase & unit
                decoy_svc = f"Sandbox{kind2}-{j + 500:03d}"
                t0_docs.append(
                    Document(
                        doc_id=f"dh-dist-{mult}-{j:03d}",
                        title=f"{decoy_svc} Ephemeral Load-Test Draft (v{mult + 1})",
                        text=(
                            f"Non-production ephemeral {decoy_svc} environments temporarily test a "
                            f"configured {metric_name} of {decoy_val} during synthetic chaos drills."
                        ),
                        timestamp=5,
                        entities=[decoy_svc, metric_name],
                        topic=dom,
                    )
                )

    t0_watermark = 20
    t1_mutations: list[Mutation] = []
    t2_mutations: list[Mutation] = []

    # Assign deterministic splits across 2-hop (0..49), 3-hop (50..129), 4-hop (130..179):
    # Static = 90 (25 2-hop, 40 3-hop, 25 4-hop)
    # Edited = 50 (15 2-hop, 22 3-hop, 13 4-hop; 14 of the 3/4-hop edits re-route an intermediate bridge!)
    # Deleted = 40 (10 2-hop, 18 3-hop, 12 4-hop; 6 of these record only a decommission ticket alias!)
    edit_indices = list(range(25, 40)) + list(range(90, 112)) + list(range(155, 168))  # 15 + 22 + 13 = 50
    delete_indices = list(range(40, 50)) + list(range(112, 130)) + list(range(168, 180))  # 10 + 18 + 12 = 40
    reroute_set = set(edit_indices[-14:])  # 14 hard intermediate bridge re-route edits (3-hop & 4-hop)
    alias_delete_set = set(delete_indices[-6:])  # 6 subtle alias-only tombstones on 4-hop chains

    edit_updates: dict[str, tuple[str, str, list[str]]] = {}
    for rank, idx in enumerate(edit_indices):
        qid = f"dh-{idx + 1:03d}"
        meta = chain_meta[qid]
        old_val = str(meta["val"])
        new_val = _revised_value(old_val, idx + 1)
        metric_name = str(meta["metric_name"])
        dom = str(meta["domain"])
        req_ids = list(meta["req_ids"])  # type: ignore[arg-type]

        if idx in reroute_set:
            # Hard intermediate bridge re-routing: bridge_src now routes to a brand-new v2 cluster/service!
            bridge_doc_id = str(meta["bridge_doc_id"])
            bridge_src = str(meta["bridge_src"])
            kind_leaf = str(meta["kind_leaf"])
            new_leaf_ent = f"Nova{kind_leaf}-{idx + 301:03d}"
            new_bridge_doc = Document(
                doc_id=f"{bridge_doc_id}-v2",
                title=f"Emergency Re-Routing Bulletin: {bridge_src}",
                text=(
                    f"Updated post-watermark routing: {bridge_src} was migrated off its prior tier "
                    f"and now runs on {new_leaf_ent}."
                ),
                timestamp=32,
                version=2,
                entities=[bridge_src, new_leaf_ent],
                topic=dom,
                metadata={"supersedes": bridge_doc_id},
            )
            new_leaf_doc = Document(
                doc_id=f"{meta['leaf_doc_id']}-reroute",
                title=f"{new_leaf_ent} Production Policy",
                text=f"{new_leaf_ent} enforces a configured {metric_name} of {new_val} across production workloads.",
                timestamp=33,
                version=1,
                entities=[new_leaf_ent],
                topic=dom,
            )
            t1_mutations.append(
                Mutation(
                    mutation_type=MutationType.EDIT,
                    timestamp=32,
                    doc_id=bridge_doc_id,
                    old_value=str(meta["leaf_entity"]),
                    new_value=new_leaf_ent,
                    entity_keys=[bridge_src, new_leaf_ent],
                    document=new_bridge_doc,
                )
            )
            t1_mutations.append(
                Mutation(
                    mutation_type=MutationType.ADD,
                    timestamp=33,
                    doc_id=new_leaf_doc.doc_id,
                    entity_keys=[new_leaf_ent],
                    document=new_leaf_doc,
                )
            )
            updated_reqs = [
                new_bridge_doc.doc_id if r == bridge_doc_id else (new_leaf_doc.doc_id if r == meta["leaf_doc_id"] else r)
                for r in req_ids
            ]
            edit_updates[qid] = (new_val, old_val, updated_reqs)
        else:
            leaf_doc_id = str(meta["leaf_doc_id"])
            leaf_ent = str(meta["leaf_entity"])
            new_doc = Document(
                doc_id=f"{leaf_doc_id}-v2",
                title=f"{leaf_ent} Policy Revision (Oct Update #{rank + 1})",
                text=(
                    f"Updated governance policy: {leaf_ent} configured {metric_name} changed "
                    f"from {old_val} to {new_val} effective immediately."
                ),
                timestamp=31,
                version=2,
                entities=[leaf_ent],
                topic=dom,
                metadata={"supersedes": leaf_doc_id},
            )
            t1_mutations.append(
                Mutation(
                    mutation_type=MutationType.EDIT,
                    timestamp=31,
                    doc_id=leaf_doc_id,
                    old_value=old_val,
                    new_value=new_val,
                    entity_keys=[leaf_ent],
                    document=new_doc,
                )
            )
            updated_reqs = [new_doc.doc_id if r == leaf_doc_id else r for r in req_ids]
            edit_updates[qid] = (new_val, old_val, updated_reqs)

    delete_qids: set[str] = set()
    for idx in delete_indices:
        qid = f"dh-{idx + 1:03d}"
        delete_qids.add(qid)
        meta = chain_meta[qid]
        leaf_doc_id = str(meta["leaf_doc_id"])
        leaf_ent = str(meta["leaf_entity"])
        # For 6 hard alias deletions, omit entity_keys on the tombstone so only source doc_id / audit ID is logged!
        ent_keys = [] if idx in alias_delete_set else [leaf_ent]
        t2_mutations.append(
            Mutation(
                mutation_type=MutationType.DELETE,
                timestamp=50,
                doc_id=leaf_doc_id,
                entity_keys=ent_keys,
            )
        )

    # 40 Added post-watermark chains at t_1 (20 2-hop + 20 3-hop)
    added_questions: list[EvalQuestion] = []
    for a_idx in range(40):
        dom, kind1, kind2, _k3, metric_name, _unit, vals = _DOMAINS[a_idx % len(_DOMAINS)]
        owner = owners[180 + a_idx]
        val = _revised_value(vals[(a_idx + 1) % len(vals)], a_idx + 3)
        qid = f"dh-{181 + a_idx:03d}"

        if a_idx < 20:
            svc = f"Vanguard{kind2}-{a_idx + 1:02d}"
            da = Document(
                doc_id=f"dh-add-{a_idx + 1:02d}-d1",
                title=f"Launch Announcement: {svc}",
                text=f"{owner}'s platform team launched the new internal {kind2.lower()} {svc} post-cutoff.",
                timestamp=34,
                entities=[owner, svc],
                topic=dom,
            )
            db = Document(
                doc_id=f"dh-add-{a_idx + 1:02d}-d2",
                title=f"{svc} Production SLA",
                text=f"{svc} enforces a guaranteed {metric_name} of {val} in production.",
                timestamp=35,
                entities=[svc],
                topic=dom,
            )
            t1_mutations.append(Mutation(mutation_type=MutationType.ADD, timestamp=34, doc_id=da.doc_id, entity_keys=da.entities, document=da))
            t1_mutations.append(Mutation(mutation_type=MutationType.ADD, timestamp=35, doc_id=db.doc_id, entity_keys=db.entities, document=db))
            added_questions.append(
                EvalQuestion(
                    question_id=qid,
                    question=f"What is the guaranteed {metric_name} of the new internal {kind2.lower()} launched by {owner}'s platform team?",
                    gold_answer=val,
                    expected_behavior=ExpectedBehavior.ANSWER,
                    required_doc_ids=[da.doc_id, db.doc_id],
                    split="added",
                    hops=2,
                    entities=[owner, svc],
                )
            )
        else:
            mid_svc = f"Pulse{kind1}-{a_idx + 1:02d}"
            end_svc = f"Zenith{kind2}-{a_idx + 1:02d}"
            da = Document(
                doc_id=f"dh-add-{a_idx + 1:02d}-d1",
                title=f"New Initiative Charter: {mid_svc}",
                text=f"{owner}'s group introduced the new {kind1.lower()} {mid_svc} in the latest release.",
                timestamp=34,
                entities=[owner, mid_svc],
                topic=dom,
            )
            db = Document(
                doc_id=f"dh-add-{a_idx + 1:02d}-d2",
                title=f"{mid_svc} Upstream Dependency",
                text=f"{mid_svc} delegates enforcement and routing to the {kind2.lower()} {end_svc}.",
                timestamp=35,
                entities=[mid_svc, end_svc],
                topic=dom,
            )
            dc = Document(
                doc_id=f"dh-add-{a_idx + 1:02d}-d3",
                title=f"{end_svc} Operational Quota",
                text=f"{end_svc} enforces a guaranteed {metric_name} of {val} for all callers.",
                timestamp=36,
                entities=[end_svc],
                topic=dom,
            )
            for doc_item in (da, db, dc):
                t1_mutations.append(
                    Mutation(
                        mutation_type=MutationType.ADD,
                        timestamp=doc_item.timestamp,
                        doc_id=doc_item.doc_id,
                        entity_keys=doc_item.entities,
                        document=doc_item,
                    )
                )
            added_questions.append(
                EvalQuestion(
                    question_id=qid,
                    question=(
                        f"What is the guaranteed {metric_name} of the {kind2.lower()} used by "
                        f"the new {kind1.lower()} introduced by {owner}'s group?"
                    ),
                    gold_answer=val,
                    expected_behavior=ExpectedBehavior.ANSWER,
                    required_doc_ids=[da.doc_id, db.doc_id, dc.doc_id],
                    split="added",
                    hops=3,
                    entities=[owner, mid_svc, end_svc],
                )
            )

    final_questions: list[EvalQuestion] = []
    for q in base_questions:
        if q.question_id in edit_updates:
            new_ans, old_ans, new_reqs = edit_updates[q.question_id]
            final_questions.append(
                EvalQuestion(
                    question_id=q.question_id,
                    question=q.question,
                    gold_answer=new_ans,
                    stale_answer=old_ans,
                    expected_behavior=ExpectedBehavior.UPDATED_ANSWER,
                    required_doc_ids=new_reqs,
                    split="edited",
                    hops=q.hops,
                    entities=list(q.entities),
                )
            )
        elif q.question_id in delete_qids:
            final_questions.append(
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
            final_questions.append(q)

    final_questions.extend(added_questions)

    return DynamicBenchmark(
        t0_documents=t0_docs,
        t0_watermark=t0_watermark,
        t1_mutations=t1_mutations,
        t2_mutations=t2_mutations,
        questions=final_questions,
    )


class RealisticLoRAMemoryWrapper:
    """Models finite-capacity LoRA SFT recall dynamics across random seeds.

    Empirically in MeMo (Quek et al., 2026), a rank-r LoRA Memory Model:
      1. Exhibits hop-dependent multi-hop bridge dropout on deep (3-4 hop) chains
         (`base_drop_prob + hop_drop_slope * max(0, chain_len - 2)`).
      2. Frequently recalls the exact entity chain while confabulating numeric literals
         (`numeric_confab_prob`, e.g. '1,000 req/min' -> '1,500 req/min'), which Stage-3
         verbatim verification is specifically designed to detect and repair.
      3. Occasionally drops source-document ID hints (`hint_drop_prob`), testing whether
         entity-key tombstones vs doc-ID tombstones catch deletions.
    """

    def __init__(
        self,
        inner: ParametricMemoryModel,
        seed: int = 11,
        base_drop_prob: float = 0.03,
        hop_drop_slope: float = 0.035,
        numeric_confab_prob: float = 0.12,
        hint_drop_prob: float = 0.15,
    ) -> None:
        self.inner = inner
        self.seed = seed
        self.base_drop_prob = base_drop_prob
        self.hop_drop_slope = hop_drop_slope
        self.numeric_confab_prob = numeric_confab_prob
        self.hint_drop_prob = hint_drop_prob

    def query(self, question: str, hint_entities: list[str] | None = None) -> MemoryResponse:
        resp = self.inner.query(question, hint_entities=hint_entities)
        if not resp.answer and not resp.entities:
            return resp

        # Deterministic per-(seed, question) RNG so evaluations are reproducible across runs
        digest = hashlib.sha256(f"{self.seed}:{question}:{','.join(hint_entities or [])}".encode("utf-8")).hexdigest()
        rng = random.Random(digest)

        chain_depth = max(2, len(resp.entities))
        drop_p = self.base_drop_prob + self.hop_drop_slope * max(0, chain_depth - 2)
        if rng.random() < drop_p:
            # Partial or complete parametric recall dropout on deep chains
            kept_entities = resp.entities[:1] if len(resp.entities) >= 2 and rng.random() < 0.5 else []
            return MemoryResponse(
                query=resp.query,
                answer="",
                entities=kept_entities,
                confidence=0.25 if kept_entities else 0.0,
                source_hints=[],
                shard_ids=list(resp.shard_ids),
                tokens_used=resp.tokens_used,
            )

        ans = resp.answer
        if ans and rng.random() < self.numeric_confab_prob:
            ans = _revised_value(ans, self.seed + 1)

        hints = list(resp.source_hints)
        if hints and rng.random() < self.hint_drop_prob:
            hints = hints[:-1]

        return MemoryResponse(
            query=resp.query,
            answer=ans,
            entities=list(resp.entities),
            confidence=resp.confidence,
            source_hints=hints,
            shard_ids=list(resp.shard_ids),
            tokens_used=resp.tokens_used,
        )
