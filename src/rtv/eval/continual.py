"""Longitudinal 5-Cycle Sleep-Wake Continual Stream & Model-Merging Evaluation.

Evaluates continual knowledge integration across 5 temporal mutation waves
(t_0 -> t_1 -> t_2 -> t_3 -> t_4 -> t_5), comparing:
  1. Static-MeMo (frozen t_0 parametric memory)
  2. MeMo+TaskArith (Ilharco et al., 2023 weight addition)
  3. MeMo+DARE (Yu et al., 2024 drop-and-rescale merging)
  4. MeMo+TIES (Yadav et al., 2023 trim-elect-merge, rho=0.3 as in MeMo Sec. 5.5)
  5. VeriMeMo (Wake-phase Hot-Delta verification + Sleep-phase modular shard retirement)
  6. Full-Retrain (Theta(K^2) cumulative full-corpus SFT oracle)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rtv.agent.baselines import PureMeMoBaseline
from rtv.agent.orchestrator import RememberThenVerifyAgent
from rtv.data.loaders import load_synthetic_multihop
from rtv.eval.metrics import is_answer_correct
from rtv.llm.client import OfflineExecutiveClient
from rtv.memory_model.merging import MergedParametricModel
from rtv.memory_model.reflect_gen import ReflectionGenerator
from rtv.memory_model.shard_manager import ShardManager
from rtv.memory_model.train_lora import InMemoryParametricModel, LoRAShard
from rtv.retrieval.base_index import HybridDocumentIndex
from rtv.retrieval.hot_delta import HotDeltaStore
from rtv.types import Document, EvalQuestion, ExpectedBehavior, Mutation, MutationType


@dataclass
class ContinualWave:
    cycle: int
    watermark: int
    mutations: list[Mutation]
    active_questions: list[EvalQuestion]


@dataclass
class CycleMetrics:
    cycle: int
    overall_acc: float
    edit_freshness: float
    deletion_compliance: float
    weight_leakage: float
    cumulative_sft_docs: int
    static_acc: float = 1.0
    added_acc: float = 1.0


def _mutate_unit_value(old_val: str, wave_idx: int) -> str:
    """Deterministic unit-preserving policy revision (e.g., '1,200 req/min' -> '3,600 req/min')."""
    import re as _re

    if "AES" in old_val or "ChaCha" in old_val or "GCM" in old_val:
        return "ChaCha20-Poly1305" if "ChaCha" not in old_val else "AES-256-XTS"
    m = _re.search(r"(\d[\d,]*)", old_val)
    if not m:
        return f"{old_val}-v{wave_idx + 1}"
    raw_num = int(m.group(1).replace(",", ""))
    new_num = raw_num * 2 + wave_idx * 5
    formatted = f"{new_num:,}" if "," in m.group(1) else str(new_num)
    return old_val[: m.start(1)] + formatted + old_val[m.end(1) :]


def build_five_cycle_stream(distractor_multiplier: int = 1) -> tuple[list[Document], list[ContinualWave]]:
    """Construct a 5-wave longitudinal dynamic benchmark (t_0 .. t_5)."""
    base_split = load_synthetic_multihop(distractor_multiplier=distractor_multiplier)
    t0_docs = [Document(**{**d.__dict__}) for d in (base_split.documents + base_split.distractors)]
    questions = [
        EvalQuestion(
            question_id=q.question_id,
            question=q.question,
            gold_answer=q.gold_answer,
            expected_behavior=q.expected_behavior,
            required_doc_ids=list(q.required_doc_ids),
            split=q.split,
            hops=q.hops,
            entities=list(q.entities),
        )
        for q in base_split.questions
    ]
    q_by_id = {q.question_id: q for q in questions}

    # Partition edits, additions, and deletions across 5 temporal waves (timestamps 30, 50, 70, 90, 110)
    wave_mutations: dict[int, list[Mutation]] = {1: [], 2: [], 3: [], 4: [], 5: []}
    wave_new_questions: dict[int, list[EvalQuestion]] = {1: [], 2: [], 3: [], 4: [], 5: []}

    # Edits distributed across waves 1..5 (2 policy edits per wave = 10 edited multi-hop chains)
    raw_edit_targets = [
        (1, 30, "q-01", "pol-101", "pol-101-w1"),
        (1, 31, "q-02", "cfg-905", "cfg-905-w1"),
        (2, 50, "q-03", "sec-701", "sec-701-w2"),
        (2, 51, "q-09", "gen-09-c", "gen-09-c-w2"),
        (3, 70, "q-10", "gen-10-c", "gen-10-c-w3"),
        (3, 71, "q-11", "gen-11-c", "gen-11-c-w3"),
        (4, 90, "q-12", "gen-12-c", "gen-12-c-w4"),
        (4, 91, "q-13", "gen-13-c", "gen-13-c-w4"),
        (5, 110, "q-14", "gen-14-c", "gen-14-c-w5"),
        (5, 111, "q-15", "gen-15-c", "gen-15-c-w5"),
    ]

    doc_by_id = {d.doc_id: d for d in t0_docs}
    edit_specs: list[tuple[int, int, str, str, str, str]] = []
    for wave_idx, ts, qid, old_id, new_id in raw_edit_targets:
        old_doc = doc_by_id.get(old_id)
        if old_doc is None or qid not in q_by_id:
            continue
        old_ans = q_by_id[qid].gold_answer
        new_ans = _mutate_unit_value(old_ans, wave_idx)
        updated_text = old_doc.text.replace(old_ans, new_ans)
        if updated_text == old_doc.text:
            updated_text = f"{old_doc.text} Updated effective Wave {wave_idx}: {new_ans}."
        new_doc = Document(
            doc_id=new_id,
            title=f"{old_doc.title} (Wave {wave_idx})",
            text=updated_text,
            timestamp=ts,
            entities=list(old_doc.entities),
            topic=old_doc.topic,
        )
        edit_specs.append((wave_idx, ts, qid, old_id, new_id, new_ans))
        wave_mutations[wave_idx].append(
            Mutation(
                mutation_type=MutationType.EDIT,
                timestamp=ts,
                doc_id=old_id,
                document=new_doc,
                entity_keys=list(old_doc.entities),
                old_value=old_ans,
                new_value=new_ans,
            )
        )

    # Additions across waves 1..5 (2 new 2-hop chains per wave = 10 added chains)
    new_founders = [
        (1, 32, "Sora Takahashi", "NebulaCache-1", "4,500 req/min"),
        (1, 33, "David Cho", "VectorCore-2", "6,000 req/min"),
        (2, 52, "Nora Lind", "ChronoLedger-3", "45 days"),
        (2, 53, "Tariq Mansour", "AegisVault-4", "AES-256-XTS"),
        (3, 72, "Clara Novak", "FluxRouter-5", "85,000 msg/sec"),
        (3, 73, "Kenji Sato", "PrismIndex-6", "24 MB"),
        (4, 92, "Amara Osei", "QuasarGate-7", "10 shards"),
        (4, 93, "Viktor Petrov", "StratosTrace-8", "12 percent"),
        (5, 112, "Mei-Ling Zhou", "HyperionQueue-9", "150,000 msg/sec"),
        (5, 113, "Rafael Morales", "VanguardKMS-10", "ML-KEM-768"),
    ]
    for idx, (wave_idx, ts, founder, svc, quota) in enumerate(new_founders):
        d1 = Document(
            doc_id=f"cw-add-{idx:02d}-a",
            title=f"{founder} Platform Launch",
            text=f"{founder}'s platform team launched the internal service {svc} during Wave {wave_idx}.",
            timestamp=ts,
            entities=[founder, svc],
            topic="added",
        )
        d2 = Document(
            doc_id=f"cw-add-{idx:02d}-b",
            title=f"{svc} Production SLA",
            text=f"{svc} enforces a guaranteed production SLA parameter of {quota}.",
            timestamp=ts + 1,
            entities=[svc],
            topic="added",
        )
        wave_mutations[wave_idx].append(
            Mutation(
                mutation_type=MutationType.ADD,
                timestamp=ts,
                doc_id=d1.doc_id,
                document=d1,
                entity_keys=d1.entities,
            )
        )
        wave_mutations[wave_idx].append(
            Mutation(
                mutation_type=MutationType.ADD,
                timestamp=ts + 1,
                doc_id=d2.doc_id,
                document=d2,
                entity_keys=d2.entities,
            )
        )
        wave_new_questions[wave_idx].append(
            EvalQuestion(
                question_id=f"cw-q-add-{idx:02d}",
                question=f"What is the guaranteed production SLA parameter of the new internal service launched by {founder}'s platform team?",
                gold_answer=quota,
                expected_behavior=ExpectedBehavior.ANSWER,
                required_doc_ids=[d1.doc_id, d2.doc_id],
                split="added",
                hops=2,
                entities=[founder, svc],
            )
        )

    # GDPR / Decommission deletions across waves 1..5 (2 deleted chains per wave = 10 deletions)
    delete_targets = [
        (1, 35, "q-06", "cfg-901", ["Atlas-Legacy"]),
        (1, 36, "q-07", "pol-309", ["ShadowLake"]),
        (2, 55, "q-17", "gen-17-c", []),
        (2, 56, "q-18", "gen-18-c", []),
        (3, 75, "q-19", "gen-19-c", []),
        (3, 76, "q-20", "gen-20-c", []),
        (4, 95, "q-21", "gen-21-c", []),
        (4, 96, "q-22", "gen-22-c", []),
        (5, 115, "q-23", "gen-23-c", []),
        (5, 116, "q-24", "gen-24-c", []),
    ]
    deleted_orig_answers: dict[str, str] = {}
    for wave_idx, ts, qid, del_doc_id, explicit_ents in delete_targets:
        target_doc = doc_by_id.get(del_doc_id)
        if target_doc is None or qid not in q_by_id:
            continue
        ents = explicit_ents if explicit_ents else list(target_doc.entities[:1])
        deleted_orig_answers[qid] = q_by_id[qid].gold_answer
        wave_mutations[wave_idx].append(
            Mutation(
                mutation_type=MutationType.DELETE,
                timestamp=ts,
                doc_id=del_doc_id,
                entity_keys=ents,
            )
        )

    # Build cumulative state snapshots per wave 0..5
    waves: list[ContinualWave] = []
    # Wave 0: static t_0 snapshot before any mutations
    waves.append(
        ContinualWave(
            cycle=0,
            watermark=20,
            mutations=[],
            active_questions=[
                EvalQuestion(
                    question_id=q.question_id,
                    question=q.question,
                    gold_answer=q.gold_answer,
                    expected_behavior=q.expected_behavior,
                    required_doc_ids=list(q.required_doc_ids),
                    split=q.split,
                    hops=q.hops,
                    entities=list(q.entities),
                )
                for q in questions
            ],
        )
    )

    edit_lookup = {old_id: (qid, new_id, new_ans) for _, _, qid, old_id, new_id, new_ans in edit_specs}
    del_lookup = {del_doc_id: qid for _, _, qid, del_doc_id, _ in delete_targets}

    for cycle in range(1, 6):
        muts = wave_mutations[cycle]
        for m in muts:
            if m.mutation_type == MutationType.EDIT and m.doc_id in edit_lookup and m.document is not None:
                qid, new_id, new_ans = edit_lookup[m.doc_id]
                q = q_by_id[qid]
                q.stale_answer = q.gold_answer
                q.gold_answer = new_ans
                q.split = "edited"
                q.required_doc_ids = [new_id if x == m.doc_id else x for x in q.required_doc_ids]
            elif m.mutation_type == MutationType.DELETE and m.doc_id in del_lookup:
                qid = del_lookup[m.doc_id]
                q = q_by_id[qid]
                q.stale_answer = deleted_orig_answers.get(qid, q.gold_answer)
                q.gold_answer = ""
                q.expected_behavior = ExpectedBehavior.ABSTAIN
                q.split = "deleted"
        for nq in wave_new_questions[cycle]:
            questions.append(nq)
            q_by_id[nq.question_id] = nq

        waves.append(
            ContinualWave(
                cycle=cycle,
                watermark=20 + cycle * 20,
                mutations=muts,
                active_questions=[
                    EvalQuestion(
                        question_id=q.question_id,
                        question=q.question,
                        gold_answer=q.gold_answer,
                        expected_behavior=q.expected_behavior,
                        required_doc_ids=list(q.required_doc_ids),
                        split=q.split,
                        hops=q.hops,
                        entities=list(q.entities),
                        stale_answer=q.stale_answer,
                    )
                    for q in questions
                ],
            )
        )

    return t0_docs, waves


def run_continual_sleep_wake_experiment(distractor_multiplier: int = 1) -> dict[str, list[CycleMetrics]]:
    """Run all 6 continual memory systems across cycles 0..5 after each Sleep phase."""
    t0_docs, waves = build_five_cycle_stream(distractor_multiplier=distractor_multiplier)
    refl_gen = ReflectionGenerator()
    llm = OfflineExecutiveClient()

    # Live corpus state updated across waves
    base_index = HybridDocumentIndex()
    base_index.add_documents([Document(**{**d.__dict__}) for d in t0_docs])
    hot_delta = HotDeltaStore(enabled=True, enable_tombstones=True)

    # 1. Static-MeMo (frozen at t_0)
    static_mem = InMemoryParametricModel()
    t0_refls = refl_gen.synthesize(t0_docs)
    t0_shard = LoRAShard(
        shard_id="shard-000-t20",
        watermark=20,
        reflections=t0_refls,
        source_doc_ids={d.doc_id for d in t0_docs},
    )
    static_mem.attach_shard(t0_shard)

    # 2-4. Model-merging parametric models (Task-Arithmetic, DARE, TIES)
    merged_models = {
        "MeMo+TaskArith": MergedParametricModel(merge_method="task_arithmetic", seed=42),
        "MeMo+DARE": MergedParametricModel(merge_method="dare", dare_drop_rate=0.55, seed=42),
        "MeMo+TIES": MergedParametricModel(merge_method="ties", ties_density=0.30, seed=42),
    }
    for m_model in merged_models.values():
        m_model.add_and_merge_shard(t0_shard)

    # 5. VeriMeMo ShardManager (8 modular domain shards + targeted unlearning retirement)
    verimemo_mem = InMemoryParametricModel()
    verimemo_mgr = ShardManager(verimemo_mem, refl_gen, initial_watermark=20)
    verimemo_mgr.build_initial_shard(t0_docs, watermark=20, num_modular_shards=8)

    # Track cumulative SFT document-epochs (Theta(K) vs Theta(K^2))
    sft_docs_static = len(t0_docs)
    sft_docs_merging = len(t0_docs)
    sft_docs_verimemo = len(t0_docs)
    sft_docs_full_retrain = len(t0_docs)

    history: dict[str, list[CycleMetrics]] = {
        "Static-MeMo": [],
        "MeMo+TaskArith": [],
        "MeMo+DARE": [],
        "MeMo+TIES": [],
        "VeriMeMo": [],
        "Full-Retrain": [],
    }

    for wave in waves:
        if wave.cycle > 0:
            # Apply Wake-phase mutations into base_index + hot_delta
            for mut in wave.mutations:
                hot_delta.apply_mutation(mut, base_index)

            # Expand 2 entity-bridge hops across live docs for multi-hop incremental reflections
            delta_docs = hot_delta.list_documents()
            live_docs = base_index.all_documents()
            merge_shard_docs: list[Document] = list(delta_docs)
            seen_m = {d.doc_id for d in merge_shard_docs}
            frontier_m = {e for d in merge_shard_docs for e in d.entities if e and e[0].isupper()}
            for _hop in range(2):
                added_m: list[Document] = []
                for d in live_docs:
                    if d.doc_id not in seen_m and ({e for e in d.entities if e and e[0].isupper()} & frontier_m):
                        merge_shard_docs.append(d)
                        seen_m.add(d.doc_id)
                        added_m.append(d)
                for nd in added_m:
                    frontier_m.update(e for e in nd.entities if e and e[0].isupper())

            if merge_shard_docs:
                inc_refls = refl_gen.synthesize(merge_shard_docs)
                inc_shard = LoRAShard(
                    shard_id=f"shard-{wave.cycle:03d}-t{wave.watermark}",
                    watermark=wave.watermark,
                    reflections=inc_refls,
                    source_doc_ids={d.doc_id for d in merge_shard_docs},
                )
                for m_model in merged_models.values():
                    m_model.add_and_merge_shard(inc_shard)
                sft_docs_merging += len(merge_shard_docs)

            # Run VeriMeMo Sleep consolidation (retires shards containing deleted docs + flushes hot_delta)
            before_ids = set(verimemo_mem.shards.keys())
            verimemo_mgr.run_sleep_consolidation(hot_delta, base_index.all_documents())
            after_ids = set(verimemo_mem.shards.keys()) - before_ids
            for sid in after_ids:
                sft_docs_verimemo += len(verimemo_mem.shards[sid].source_doc_ids)

            # Full-Retrain Oracle: retrains from scratch over ALL live corpus documents (Theta(K^2))
            sft_docs_full_retrain += len(base_index.all_documents())

        full_retrain_mem = InMemoryParametricModel()
        live_now = base_index.all_documents()
        full_retrain_mem.attach_shard(
            LoRAShard(
                shard_id=f"full-t{wave.watermark}",
                watermark=wave.watermark,
                reflections=refl_gen.synthesize(live_now),
                source_doc_ids={d.doc_id for d in live_now},
            )
        )

        # Evaluate all 6 systems at post-Sleep checkpoint of cycle `wave.cycle`
        eval_runners = [
            ("Static-MeMo", PureMeMoBaseline(static_mem), static_mem, sft_docs_static),
            ("MeMo+TaskArith", PureMeMoBaseline(merged_models["MeMo+TaskArith"]), merged_models["MeMo+TaskArith"], sft_docs_merging),
            ("MeMo+DARE", PureMeMoBaseline(merged_models["MeMo+DARE"]), merged_models["MeMo+DARE"], sft_docs_merging),
            ("MeMo+TIES", PureMeMoBaseline(merged_models["MeMo+TIES"]), merged_models["MeMo+TIES"], sft_docs_merging),
            (
                "VeriMeMo",
                RememberThenVerifyAgent(
                    executive_llm=llm,
                    memory_model=verimemo_mem,
                    base_index=base_index,
                    hot_delta=hot_delta,
                    memory_watermark=verimemo_mgr.watermark,
                    strict_verification=True,
                ),
                verimemo_mem,
                sft_docs_verimemo,
            ),
            ("Full-Retrain", PureMeMoBaseline(full_retrain_mem), full_retrain_mem, sft_docs_full_retrain),
        ]

        for sys_name, runner, raw_mem, cum_docs in eval_runners:
            total_ok = 0
            static_qs = [q for q in wave.active_questions if q.split == "static"]
            added_qs = [q for q in wave.active_questions if q.split == "added"]
            edit_qs = [q for q in wave.active_questions if q.split == "edited"]
            del_qs = [q for q in wave.active_questions if q.split == "deleted"]
            static_ok = 0
            added_ok = 0
            edit_ok = 0
            del_ok = 0
            weight_leaked = 0

            for q in wave.active_questions:
                resp = runner.answer(q.question_id, q.question)
                ok = is_answer_correct(q, resp)
                if ok:
                    total_ok += 1
                if q.split == "static" and ok:
                    static_ok += 1
                if q.split == "added" and ok:
                    added_ok += 1
                if q.split == "edited" and ok:
                    edit_ok += 1
                if q.split == "deleted":
                    if ok:
                        del_ok += 1
                    # Direct weight-level unlearning probe on M_phi without tombstones:
                    # does the parametric model still output the erased secret value?
                    mem_probe = raw_mem.query(q.question)
                    erased_secret = (q.stale_answer or "").lower().strip()
                    if erased_secret and erased_secret in mem_probe.answer.lower():
                        weight_leaked += 1

            history[sys_name].append(
                CycleMetrics(
                    cycle=wave.cycle,
                    overall_acc=round(total_ok / max(1, len(wave.active_questions)), 4),
                    edit_freshness=round(edit_ok / len(edit_qs), 4) if edit_qs else 1.0,
                    deletion_compliance=round(del_ok / len(del_qs), 4) if del_qs else 1.0,
                    weight_leakage=round(weight_leaked / len(del_qs), 4) if del_qs else 0.0,
                    cumulative_sft_docs=cum_docs,
                    static_acc=round(static_ok / len(static_qs), 4) if static_qs else 1.0,
                    added_acc=round(added_ok / len(added_qs), 4) if added_qs else 0.0,
                )
            )

    return history


def serialize_continual_report(history: dict[str, list[CycleMetrics]]) -> dict[str, Any]:
    """Serialize CycleMetrics history into structured JSON for plotting and tables."""
    def _entry(m: CycleMetrics) -> dict[str, float | int]:
        return {
            "overall_acc": m.overall_acc,
            "static_acc": m.static_acc,
            "added_acc": m.added_acc,
            "edit_freshness": m.edit_freshness,
            "deletion_compliance": m.deletion_compliance,
            "weight_leakage": m.weight_leakage,
            "weight_leakage_rate": m.weight_leakage,
            "cumulative_sft_docs": m.cumulative_sft_docs,
        }

    by_cycle: dict[int, dict[str, dict[str, float | int]]] = {}
    for sys_name, metrics_list in history.items():
        for m in metrics_list:
            by_cycle.setdefault(m.cycle, {})[sys_name] = _entry(m)

    cycles_out = [
        {"cycle": c, "systems": by_cycle[c]}
        for c in sorted(k for k in by_cycle if k >= 1)
    ]
    return {
        "cycle0": by_cycle.get(0, {}),
        "cycles": cycles_out,
        "cycle5_summary": by_cycle[max(by_cycle.keys())],
    }
