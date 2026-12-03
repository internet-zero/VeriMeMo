"""Multi-hop dataset loaders (built-in synthetic benchmark + HuggingFace MuSiQue)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rtv.types import Document, EvalQuestion, ExpectedBehavior


@dataclass
class BenchmarkSplit:
    documents: list[Document]
    questions: list[EvalQuestion]
    distractors: list[Document]


def load_synthetic_multihop(distractor_multiplier: int = 1) -> BenchmarkSplit:
    """Return a realistic multi-hop corpus with indirect cross-document bridges.

    Each chain deliberately separates clues across 2-3 documents with minimal
    keyword overlap between the user's entry clue and the final answer document,
    mirroring the hard regime of BrowseComp-Plus and MuSiQue.
    """
    base_docs = [
        # Chain 1: Paper's canonical enterprise example (Priya -> PayBridge v1 -> Project Orion -> rate limit)
        Document(
            doc_id="org-001",
            title="Payments Engineering Org Roster",
            text="Priya Nair leads the Core Ledger squad, which built and maintained the legacy billing gateway known as PayBridge v1.",
            timestamp=10,
            entities=["Priya Nair", "PayBridge v1"],
            topic="payments",
        ),
        Document(
            doc_id="rfc-412",
            title="RFC-412: Gateway Decommission Plan",
            text="Following Q3 reliability reviews, PayBridge v1 was retired and replaced in production by the internal service Project Orion.",
            timestamp=12,
            entities=["PayBridge v1", "Project Orion"],
            topic="payments",
        ),
        Document(
            doc_id="pol-101",
            title="API Governance Policy: Project Orion",
            text="Project Orion enforces a default API rate limit of 1,000 req/min for all internal callers.",
            timestamp=15,
            entities=["Project Orion"],
            topic="policy",
        ),
        # Chain 2: Incident -> Service -> Region -> Failover SLA
        Document(
            doc_id="inc-204",
            title="Postmortem INC-204",
            text="The March checkout outage was triggered by a connection leak in the token broker service named Cerberus.",
            timestamp=10,
            entities=["INC-204", "Cerberus"],
            topic="reliability",
        ),
        Document(
            doc_id="arch-088",
            title="Service Topology: Cerberus",
            text="Cerberus runs its primary cluster in eu-central-1 and depends on VaultMesh for key rotation.",
            timestamp=11,
            entities=["Cerberus", "VaultMesh", "eu-central-1"],
            topic="reliability",
        ),
        Document(
            doc_id="sla-019",
            title="VaultMesh Disaster Recovery SLA",
            text="VaultMesh guarantees a regional failover RTO of 45 seconds across primary clusters.",
            timestamp=14,
            entities=["VaultMesh"],
            topic="policy",
        ),
        # Chain 3: Research lab -> Model codename -> Serving cluster -> Retention window
        Document(
            doc_id="memo-310",
            title="Applied AI Quarterly Update",
            text="Dr. Kenji Sato's speech team shipped the low-latency voice encoder codenamed Lyra-Mini.",
            timestamp=10,
            entities=["Kenji Sato", "Lyra-Mini"],
            topic="ai",
        ),
        Document(
            doc_id="infra-509",
            title="Inference Cluster Allocation",
            text="Lyra-Mini is hosted exclusively on the Helios-B GPU pool managed by Platform Compute.",
            timestamp=12,
            entities=["Lyra-Mini", "Helios-B"],
            topic="infra",
        ),
        Document(
            doc_id="sec-701",
            title="Helios-B Telemetry Retention Policy",
            text="Audio diagnostic logs on the Helios-B cluster have a strict retention window of 14 days.",
            timestamp=15,
            entities=["Helios-B"],
            topic="security",
        ),
        # Chain 4: Acquisition -> Product -> Database -> Encryption standard
        Document(
            doc_id="corp-011",
            title="M&A Integration Summary",
            text="The 2024 acquisition of Northstar Analytics brought the real-time forecasting engine Borealis into the suite.",
            timestamp=10,
            entities=["Northstar Analytics", "Borealis"],
            topic="corp",
        ),
        Document(
            doc_id="eng-442",
            title="Borealis Storage Architecture",
            text="Borealis persists tenant time-series snapshots inside the Aurora-TS storage tier.",
            timestamp=13,
            entities=["Borealis", "Aurora-TS"],
            topic="infra",
        ),
        Document(
            doc_id="sec-812",
            title="Aurora-TS Compliance Spec",
            text="Aurora-TS mandates AES-256-GCM encryption at rest with 90-day key rotation.",
            timestamp=15,
            entities=["Aurora-TS", "encryption"],
            topic="security",
        ),
        # Chain 5: Onboarding owner -> CLI tool -> Config file -> Max concurrency
        Document(
            doc_id="team-055",
            title="Developer Productivity Charter",
            text="Elena Rostova owns the internal release orchestrator CLI called Shipwright.",
            timestamp=10,
            entities=["Elena Rostova", "Shipwright"],
            topic="devprod",
        ),
        Document(
            doc_id="doc-610",
            title="Shipwright Pipeline Guide",
            text="Shipwright executes deployment waves through the CanaryGate controller.",
            timestamp=12,
            entities=["Shipwright", "CanaryGate"],
            topic="devprod",
        ),
        Document(
            doc_id="cfg-219",
            title="CanaryGate Runtime Limits",
            text="CanaryGate caps parallel region rollouts at a maximum concurrency of 4 shards.",
            timestamp=15,
            entities=["CanaryGate", "maximum concurrency"],
            topic="devprod",
        ),
        # Chain 6: Customer escalations -> Search backend -> Quota (will be deleted in t2)
        Document(
            doc_id="cs-091",
            title="Enterprise Search Escalation",
            text="Account Meridian reported slow indexing on the legacy search tier codenamed Atlas-Legacy.",
            timestamp=10,
            entities=["Meridian", "Atlas-Legacy"],
            topic="search",
        ),
        Document(
            doc_id="cfg-901",
            title="Atlas-Legacy Quota Sheet",
            text="Atlas-Legacy allows a maximum document payload size of 8 MB per ingest request.",
            timestamp=14,
            entities=["Atlas-Legacy"],
            topic="search",
        ),
        # Chain 7: Privacy audit -> Data lake -> Export limit (will be deleted in t2)
        Document(
            doc_id="aud-302",
            title="Q2 Privacy Audit Notes",
            text="The legacy marketing warehouse ShadowLake was flagged for decommission under GDPR cleanup.",
            timestamp=10,
            entities=["ShadowLake", "GDPR"],
            topic="security",
        ),
        Document(
            doc_id="pol-309",
            title="ShadowLake Export Policy",
            text="ShadowLake permitted batch CSV exports up to 500,000 rows per job.",
            timestamp=14,
            entities=["ShadowLake", "batch CSV exports"],
            topic="security",
        ),
        # Chain 8: Static 2-hop chain
        Document(
            doc_id="team-109",
            title="Observability Ownership",
            text="Marcus Vance architected the distributed tracing collector PulseTrace.",
            timestamp=10,
            entities=["Marcus Vance", "PulseTrace"],
            topic="observability",
        ),
        Document(
            doc_id="cfg-404",
            title="PulseTrace Sampling Configuration",
            text="PulseTrace uses a default tail-sampling rate of 5 percent for healthy traces.",
            timestamp=15,
            entities=["PulseTrace"],
            topic="observability",
        ),
    ]

    questions = [
        EvalQuestion(
            question_id="q-01",
            question="What is the current API rate limit for the internal service that replaced the legacy billing gateway built by Priya Nair's team?",
            gold_answer="1,000 req/min",
            expected_behavior=ExpectedBehavior.ANSWER,
            required_doc_ids=["org-001", "rfc-412", "pol-101"],
            split="static",
            hops=3,
            entities=["Priya Nair", "PayBridge v1", "Project Orion"],
        ),
        EvalQuestion(
            question_id="q-02",
            question="What is the regional failover RTO of the key rotation dependency used by the token broker service behind INC-204?",
            gold_answer="45 seconds",
            expected_behavior=ExpectedBehavior.ANSWER,
            required_doc_ids=["inc-204", "arch-088", "sla-019"],
            split="static",
            hops=3,
            entities=["INC-204", "Cerberus", "VaultMesh"],
        ),
        EvalQuestion(
            question_id="q-03",
            question="What is the audio diagnostic log retention window for the GPU pool hosting the voice encoder shipped by Kenji Sato's team?",
            gold_answer="14 days",
            expected_behavior=ExpectedBehavior.ANSWER,
            required_doc_ids=["memo-310", "infra-509", "sec-701"],
            split="static",
            hops=3,
            entities=["Kenji Sato", "Lyra-Mini", "Helios-B"],
        ),
        EvalQuestion(
            question_id="q-04",
            question="What encryption standard is mandated for the storage tier used by the forecasting engine acquired from Northstar Analytics?",
            gold_answer="AES-256-GCM",
            expected_behavior=ExpectedBehavior.ANSWER,
            required_doc_ids=["corp-011", "eng-442", "sec-812"],
            split="static",
            hops=3,
            entities=["Northstar Analytics", "Borealis", "Aurora-TS"],
        ),
        EvalQuestion(
            question_id="q-05",
            question="What is the maximum concurrency of parallel region rollouts for the controller used by Elena Rostova's release CLI?",
            gold_answer="4 shards",
            expected_behavior=ExpectedBehavior.ANSWER,
            required_doc_ids=["team-055", "doc-610", "cfg-219"],
            split="static",
            hops=3,
            entities=["Elena Rostova", "Shipwright", "CanaryGate"],
        ),
        EvalQuestion(
            question_id="q-06",
            question="What is the maximum document payload size for the legacy search tier where Account Meridian reported slow indexing?",
            gold_answer="8 MB",
            expected_behavior=ExpectedBehavior.ANSWER,
            required_doc_ids=["cs-091", "cfg-901"],
            split="static",
            hops=2,
            entities=["Meridian", "Atlas-Legacy"],
        ),
        EvalQuestion(
            question_id="q-07",
            question="How many rows per job did the legacy marketing warehouse flagged in the Q2 Privacy Audit permit for batch CSV exports?",
            gold_answer="500,000 rows",
            expected_behavior=ExpectedBehavior.ANSWER,
            required_doc_ids=["aud-302", "pol-309"],
            split="static",
            hops=2,
            entities=["ShadowLake", "GDPR"],
        ),
        EvalQuestion(
            question_id="q-08",
            question="What is the default tail-sampling rate of the distributed tracing collector architected by Marcus Vance?",
            gold_answer="5 percent",
            expected_behavior=ExpectedBehavior.ANSWER,
            required_doc_ids=["team-109", "cfg-404"],
            split="static",
            hops=2,
            entities=["Marcus Vance", "PulseTrace"],
        ),
    ]

    # Expand corpus with 40 additional realistic 2-hop and 3-hop enterprise chains
    # so the benchmark scales to 48 multi-hop questions (140+ base documents).
    domains = [
        ("payments", "Ledger", "Gateway", "req/min", "API rate limit"),
        ("reliability", "Broker", "Mesh", "seconds", "regional failover RTO"),
        ("ai", "Encoder", "GPU Pool", "days", "telemetry retention window"),
        ("infra", "Engine", "Storage Tier", "shards", "max partition concurrency"),
        ("security", "Proxy", "Vault", "days", "key rotation interval"),
        ("devprod", "CLI", "Controller", "shards", "parallel rollout cap"),
        ("search", "Indexer", "Search Tier", "MB", "maximum payload size"),
        ("observability", "Collector", "Pipeline", "percent", "tail-sampling rate"),
    ]
    owners = [
        "Aarav Mehta", "Lina Zhou", "Carlos Silva", "Hannah Kim", "Devon Brooks",
        "Nadia Al-Mansoor", "Tomasz Nowak", "Maya Lin", "Rohan Kapoor", "Claire Dubois",
        "Samir Patel", "Eva Lindqvist", "Omar Farooq", "Grace Okafor", "Lucas Meyer",
        "Ananya Rao", "Noah Takahashi", "Sofia Rossi", "Victor Chen", "Zara Ahmed",
        "Liam O'Connor", "Meera Iyer", "Daniel Park", "Chloe Bennett", "Arjun Verma",
        "Freya Hansen", "Mateo Cruz", "Kavya Nair", "Ethan Ross", "Yuki Tanaka",
        "Isha Sharma", "Ben Morales", "Tessa Reid", "Kiran Das", "Amara Diallo",
        "Owen Grant", "Priyanka Sen", "Felix Weber", "Diya Menon", "Leo Santos",
    ]
    base_values = [
        "1,200 req/min", "35 seconds", "21 days", "6 shards", "60 days", "8 shards", "12 MB", "10 percent",
        "1,800 req/min", "50 seconds", "28 days", "10 shards", "45 days", "6 shards", "16 MB", "8 percent",
        "900 req/min", "40 seconds", "18 days", "5 shards", "75 days", "3 shards", "24 MB", "12 percent",
        "1,500 req/min", "55 seconds", "30 days", "9 shards", "30 days", "7 shards", "10 MB", "6 percent",
        "2,000 req/min", "25 seconds", "12 days", "11 shards", "120 days", "5 shards", "20 MB", "15 percent",
    ]

    for i in range(40):
        dom, mid_kind, end_kind, _unit, metric_name = domains[i % len(domains)]
        owner = owners[i]
        legacy_svc = f"Legacy{mid_kind}-{i + 10:02d}"
        target_svc = f"Orion{end_kind.replace(' ', '')}-{i + 10:02d}"
        val = base_values[i]
        idx_num = 9 + i

        d1 = Document(
            doc_id=f"gen-{idx_num:02d}-a",
            title=f"{dom.title()} Ownership Registry #{idx_num}",
            text=f"{owner} leads the {dom} squad that originally built the {mid_kind.lower()} {legacy_svc}.",
            timestamp=10,
            entities=[owner, legacy_svc],
            topic=dom,
        )
        d2 = Document(
            doc_id=f"gen-{idx_num:02d}-b",
            title=f"RFC-{500 + idx_num}: {legacy_svc} Migration",
            text=f"In production, {legacy_svc} was superseded by the modern {end_kind.lower()} {target_svc}.",
            timestamp=12,
            entities=[legacy_svc, target_svc],
            topic=dom,
        )
        d3 = Document(
            doc_id=f"gen-{idx_num:02d}-c",
            title=f"{target_svc} Policy Spec",
            text=f"{target_svc} enforces a configured {metric_name} of {val} for internal workloads.",
            timestamp=15,
            entities=[target_svc],
            topic=dom,
        )
        base_docs.extend([d1, d2, d3])

        questions.append(
            EvalQuestion(
                question_id=f"q-{idx_num:02d}",
                question=(
                    f"What is the configured {metric_name} of the {end_kind.lower()} that superseded "
                    f"the {mid_kind.lower()} built by {owner}'s squad?"
                ),
                gold_answer=val,
                expected_behavior=ExpectedBehavior.ANSWER,
                required_doc_ids=[d1.doc_id, d2.doc_id, d3.doc_id],
                split="static",
                hops=3,
                entities=[owner, legacy_svc, target_svc],
            )
        )

    distractors: list[Document] = []
    distractor_templates = [
        ("API Rate Limit Draft", "Legacy sandbox gateways historically used a placeholder API rate limit of 500 req/min during load testing.", ["sandbox", "API rate limit"]),
        ("Billing Team Newsletter", "Priya Nair presented Q2 roadmap metrics on checkout latency and customer onboarding milestones.", ["Priya Nair", "billing"]),
        ("Regional Failover Notes", "Standard disaster recovery drills target an RTO of 120 seconds for non-critical analytics clusters.", ["RTO", "analytics"]),
        ("GPU Cluster Inventory", "The Helios-A training cluster retains system kernel logs for 30 days on cold object storage.", ["Helios-A", "retention window"]),
        ("Security Standards FAQ", "Legacy archival buckets previously permitted AES-128-CBC before the 2023 cryptographic migration.", ["encryption", "archive"]),
        ("Release Rollout Guide", "Default staging pipelines run with a maximum concurrency of 12 shards in ephemeral test environments.", ["maximum concurrency", "staging"]),
        ("Search Indexing Tips", "Modern search clusters support up to 32 MB bulk payload sizes when gzip compression is enabled.", ["payload size", "search"]),
        ("Tracing Best Practices", "High-volume debug endpoints typically configure a head-sampling rate of 1 percent to bound storage costs.", ["tail-sampling rate", "tracing"]),
    ]
    for mult in range(max(0, distractor_multiplier)):
        for idx, (title, text, ents) in enumerate(distractor_templates):
            distractors.append(
                Document(
                    doc_id=f"dist-{mult}-{idx:02d}",
                    title=f"{title} (Copy {mult + 1})",
                    text=text,
                    timestamp=5,
                    entities=list(ents),
                    topic="distractor",
                )
            )

    return BenchmarkSplit(documents=base_docs, questions=questions, distractors=distractors)


def load_musique(split: str = "validation", limit: int = 200) -> BenchmarkSplit:
    """Load MuSiQue from HuggingFace datasets (requires `pip install datasets`)."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "HuggingFace `datasets` package is required for --dataset musique. "
            "Install with: pip install -e '.[datasets]'"
        ) from exc

    ds: Any = load_dataset("dgslibisey/MuSiQue", split=split)
    docs_by_id: dict[str, Document] = {}
    questions: list[EvalQuestion] = []

    for row_idx, row in enumerate(ds):
        if row_idx >= limit:
            break
        q_id = str(row.get("id", f"musique-{row_idx}"))
        required_ids: list[str] = []
        for p_idx, para in enumerate(row.get("paragraphs", [])):
            doc_id = f"msq-{row_idx}-p{p_idx}"
            if doc_id not in docs_by_id:
                docs_by_id[doc_id] = Document(
                    doc_id=doc_id,
                    title=str(para.get("title", "")),
                    text=str(para.get("paragraph_text", "")),
                    timestamp=10,
                    entities=[str(para.get("title", ""))] if para.get("title") else [],
                    topic="musique",
                )
            if para.get("is_supporting"):
                required_ids.append(doc_id)

        questions.append(
            EvalQuestion(
                question_id=q_id,
                question=str(row["question"]),
                gold_answer=str(row["answer"]),
                expected_behavior=ExpectedBehavior.ANSWER,
                required_doc_ids=required_ids,
                split="static",
                hops=len(row.get("question_decomposition", [])) or 2,
            )
        )

    return BenchmarkSplit(documents=list(docs_by_id.values()), questions=questions, distractors=[])
