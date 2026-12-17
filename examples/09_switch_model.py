"""Show the model-specific rendering and EOS before reusing the same generation loop."""

from generation import generate, load_samples, make_engine, parse_args

from vbl import VBLRuntime

if __name__ == "__main__":
    args = parse_args()
    samples = load_samples(args.format, args.data)
    backend = make_engine(args.backend, args.model)
    with VBLRuntime(backend) as runtime:
        adapter = backend.model_adapter
        print("model", adapter.model)
        print("EOS", sorted(adapter.eos_ids), "context", adapter.context_window.effective_limit)
        print("rendered first prompt", repr(adapter.render(samples[0].question)))
        generate(runtime, adapter, samples, args)
