"""Phase-specific context checks before allocating accelerator resources."""

from vbl_workflows.model_io import ModelIO, OutputProtocol

from .execution import make_task


def check_context(cfg, adapter, longest_prompt, cap):
    flow = cfg["workflow"]
    reserve = 0
    if flow["answer_budget"]["mode"] == "guaranteed":
        io = ModelIO(adapter, (), OutputProtocol.from_config(cfg["model"]))
        instruction = make_task(cfg).finalization.instruction
        reserve = flow["answer_budget"]["max_tokens"] + max(
            len(io.suffix(instruction, t)) for t in (False, True)
        )
    adapter.context_window.require_capacity(
        longest_prompt, cap + reserve, label=f"reasoning {cap}, answer reserve {reserve}"
    )


def check_run_context(cfg, batches):
    from vbl.models import ModelAdapter

    model = cfg["model"]
    adapter = ModelAdapter(
        model["path"],
        model["max_model_len"],
        chat_template_kwargs=model.get("chat_template_kwargs"),
    )
    io = ModelIO(adapter, (), OutputProtocol.from_config(model))
    task = make_task(cfg)
    longest = max(len(io.render(task.build_prompt(item))[0]) for b in batches for item in b.inputs)
    check_context(cfg, adapter, longest, cfg["workflow"]["reasoning_hard_cap"])
    model["max_model_len"] = io.limit
