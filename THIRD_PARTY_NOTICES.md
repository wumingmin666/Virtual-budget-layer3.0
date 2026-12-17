# Third-party notices

The [MIT license](LICENSE) covers original VBL Runtime code. Third-party materials retain their own terms.

| Material | Source and terms |
|---|---|
| vLLM patch context and adapted upstream code | [vLLM v0.31.0](https://github.com/vllm-project/vllm/tree/v0.31.0), copyright vLLM contributors, [Apache License 2.0](adapters/vllm/LICENSE-APACHE-2.0). VBL changes request scheduling, token authorization, observation of hidden states and resumption. The patch identifies the modified files. Upstream source and binary wheels are obtained separately. |
| Inter in the offline guide | [Inter project](https://github.com/rsms/inter), [SIL Open Font License 1.1 and copyright](docs/developer-site/dist/Inter-LICENSE.txt) |
| Noto Sans SC in the offline guide | [Noto CJK](https://github.com/notofonts/noto-cjk), [SIL Open Font License 1.1 and copyright](docs/developer-site/dist/NotoSansSC-LICENSE.txt) |

The full GSM8K dataset, foundation model weights and optional Python dependencies are not bundled. Consult the [dataset card](https://huggingface.co/datasets/openai/gsm8k) and the respective model and package distributions before use or redistribution.
