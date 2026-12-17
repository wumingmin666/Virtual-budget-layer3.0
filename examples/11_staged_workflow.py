"""Explicit two-pool control on Fake with one naturally completed sample."""

from numeric_data import CONFIGS, dataset, load

from vbl import VBLRuntime
from vbl.backends import FakeBackend
from vbl_evaluation import Evaluator
from vbl_policies import FixedPolicy
from vbl_tasks import NumericTask
from vbl_workflows import AnswerBudget, ReasoningWorkflow, ScriptedModelAdapter


def main():
    batch = next(dataset(load(CONFIGS / "datasets/custom.json")).iter_batches(2))
    adapter = ScriptedModelAdapter(
        {"demo-1": r"\boxed{56}", "demo-2": "still working"}, {"demo-2": "120"}
    )
    with VBLRuntime(FakeBackend()) as runtime:
        workflow = ReasoningWorkflow(
            runtime,
            adapter,
            NumericTask.boxed(),
            reasoning_policy=FixedPolicy({"demo-1": 12, "demo-2": 4}),
            answer_budget=AnswerBudget.best_effort(pool_budget=5, max_tokens=4),
        )
        plan = workflow.plan_budget(batch.inputs, total_budget=21, reasoning_hard_cap=16)
        first = workflow.run_reasoning(batch.inputs, plan)
        candidates = workflow.select_candidates(first)
        print("candidates", candidates.ids, "allocations", plan.allocations(candidates.ids))
        answers = workflow.run_finalization(candidates, plan)
        result = workflow.combine(first, answers)
    print(
        "consumed",
        result.total_output_tokens,
        "unused",
        plan.total_budget - result.total_output_tokens,
    )
    print("accuracy", Evaluator().evaluate(result.predictions, batch.references).accuracy)


if __name__ == "__main__":
    main()
