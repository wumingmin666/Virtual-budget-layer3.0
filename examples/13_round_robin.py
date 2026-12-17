"""Switch from fixed allocation to recycling credit in a workflow."""

from vbl import VBLRuntime
from vbl.backends import FakeBackend
from vbl_policies import RoundRobinPolicy
from vbl_tasks import NumericTask, TaskInput
from vbl_workflows import AnswerBudget, ReasoningWorkflow, ScriptedModelAdapter


def main():
    inputs = [TaskInput(i, {"question": i}) for i in ("A", "B")]
    model = ScriptedModelAdapter({"A": "?" * 50, "B": "?" * 300}, {"A": "1", "B": "2"})
    with VBLRuntime(FakeBackend()) as rt:
        for factory in (None, RoundRobinPolicy(quantum=16, capacity=2)):
            wf = ReasoningWorkflow(
                rt,
                model,
                NumericTask(),
                reasoning_policy_factory=factory,
                answer_budget=AnswerBudget.guaranteed(16),
            )
            r = wf.run(inputs, reasoning_budget=256, reasoning_hard_cap=256)
            print(
                r.reasoning.method_id,
                [
                    (
                        p.sample_id,
                        p.reasoning.output_tokens,
                        p.reasoning.grant_count,
                        p.reasoning.recycled,
                    )
                    for p in r.predictions
                ],
                r.answering.consumed,
            )


if __name__ == "__main__":
    main()
