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
        meta = adapter.metadata
        print(
            "architecture",
            meta.architectures,
            "width",
            meta.hidden_size,
            "vocabulary",
            meta.vocab_size,
        )
        print("EOS", sorted(adapter.eos_ids), "context", adapter.context_window.effective_limit)
        print("rendered first prompt", repr(adapter.render(samples[0].question)))
        generate(runtime, adapter, samples, args)
        caps = runtime.backend_capabilities()
        print("features", caps.model_features, "sample recovery", caps.sample_recovery)
        if caps.observation_unavailable:
            print("observation unavailable", caps.observation_unavailable)
