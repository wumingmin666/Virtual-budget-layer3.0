"""Offline task services. The scorer alone consumes the reference answer."""

from contextlib import ExitStack, contextmanager

from vbl_evaluation import NumericScorer
from vbl_tasks import AnswerResolution, TaskInput
from vbl_workflows.model_io import ModelIO, OutputProtocol

from ..dataset import batches_for
from ..execution import make_task


class OfflineAnswers:
    def __init__(self, cfg, adapter, meta, replay):
        self.cfg = cfg
        self.meta = meta
        self.task = make_task(cfg)
        self.io = ModelIO(adapter, (), OutputProtocol())
        self.scorer = NumericScorer(**cfg["evaluation"])
        self.inputs: dict[str, TaskInput] = {}
        self._gold = {}
        held = set(meta["partition"]["replay"])
        for split in ("train", "validation"):
            if replay and split == "train":
                continue
            for batch in batches_for(
                cfg["splits"][split], cfg["batch_size"], meta[split + "_count"]
            ):
                for item, ref in zip(batch.inputs, batch.references, strict=True):
                    sid = item.sample_id
                    if (sid in held) == replay:
                        if ref.key != item.key or sid in self.inputs:
                            raise ValueError("misaligned private reference")
                        self.inputs[sid] = item
                        self._gold[sid] = ref.answer

    def natural(self, sid, tokens):
        _, opened = self.io.render(self.task.build_prompt(self.inputs[sid]))
        text = self.io.adapter.decode(tuple(tokens))
        visible = self.io.visible(text, opened)
        if visible is None:
            return AnswerResolution(False, "thinking")
        return self.task.contract.resolve_reasoning(visible)

    def correct(self, sid, answer):
        result = self.scorer.score(answer, self._gold[sid]).correct
        if result is None:
            raise ValueError(f"unscorable reference: {sid}")
        return result

    @contextmanager
    def finalizer(self):
        """Acquire a generation backend only on the first uncached endpoint batch."""
        from vbl import VBLRuntime
        from vbl_workflows import AnswerBudget, ReasoningWorkflow, Sampling
        from vbl_workflows.probe import restore_prefixes

        from ..runner import engine

        with ExitStack() as stack:
            flow = None
            runtime = None

            def run(prefixes):
                nonlocal flow, runtime
                if flow is None:
                    backend, adapter = engine(self.cfg, [])
                    runtime = stack.enter_context(VBLRuntime(backend))
                    spec = self.cfg["workflow"]
                    flow = ReasoningWorkflow(
                        runtime,
                        adapter,
                        self.task,
                        answer_budget=AnswerBudget(**spec["answer_budget"]),
                        finalization_mode=spec["finalization_mode"],
                        answer_sampling=Sampling(**spec["answer_sampling"]),
                        finalize_on_policy_finish=spec.get("finalize_on_policy_finish", False),
                    )
                    flow.finalizer.preflight()
                first = restore_prefixes(
                    flow, [self.inputs[sid] for sid in prefixes], prefixes, self.meta["hard_cap"]
                )
                stage = flow.run_finalization(flow.select_candidates(first), first.plan)
                result = flow.combine(first, stage)
                runtime.assert_invariants()
                if not result.complete:
                    raise RuntimeError("incomplete answer probe")
                self.meta["answer_requests"] += len(stage.stage.rows)
                self.meta["answer_tokens"] += stage.stage.consumed
                return {
                    p.sample_id: (
                        p.final_answer.canonical,
                        p.answer_source,
                        p.finalization.output_tokens if p.finalization else 0,
                        p.forced,
                    )
                    for p in result.predictions
                }

            yield run
