"""Run the same policy on two input schemas while keeping one model resident."""

from generation import FIELDS, generate, load_samples, make_engine, parse_args

from vbl import VBLRuntime

if __name__ == "__main__":
    args = parse_args(compare_formats=True)
    formats = [args.format] if args.format else list(FIELDS)
    batches = {fmt: load_samples(fmt, args.data) for fmt in formats}
    backend = make_engine(args.backend, args.model)
    with VBLRuntime(backend) as runtime:
        for fmt, samples in batches.items():
            print("input format", fmt)
            generate(runtime, backend.model_adapter, samples, args)
