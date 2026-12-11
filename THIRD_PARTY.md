# Third-party components and data

The original QuantBySkill source and documentation are licensed under GPL-3.0-only. The checkout builds dependencies from their respective upstream sources.

| Component | Pin or requirement | Upstream license and source |
| --- | --- | --- |
| GGML built into QuantBySkill | llama.cpp commit `25eec6f32713886390debe9b03785aa82f015ce3` | [MIT](https://github.com/ggml-org/llama.cpp/blob/25eec6f32713886390debe9b03785aa82f015ce3/LICENSE) |
| llama.cpp command-line tools | commit `4066b9d406ec1dd4f82809cd735f515adca607ce` | [MIT](https://github.com/ggml-org/llama.cpp/blob/4066b9d406ec1dd4f82809cd735f515adca607ce/LICENSE) |
| OpenSSL Crypto | system version 3.0 or later | [Apache-2.0 for OpenSSL 3](https://openssl-library.org/source/license/) |
| GGUF Python | 0.19.0 | [MIT](https://github.com/ggml-org/llama.cpp/blob/4066b9d406ec1dd4f82809cd735f515adca607ce/LICENSE) |
| NumPy | 2.2.6 | [BSD-3-Clause and bundled notices](https://github.com/numpy/numpy/blob/v2.2.6/LICENSE.txt) |
| SciPy and its HiGHS solver | SciPy 1.17.1 | [SciPy BSD-3-Clause and bundled notices](https://github.com/scipy/scipy/blob/v1.17.1/LICENSE.txt) · [HiGHS MIT](https://github.com/ERGO-Code/HiGHS/blob/v1.12.0/LICENSE.txt) |
| PyArrow for the reproduction example | 26.0.1 | [Apache-2.0 and upstream notices](https://github.com/apache/arrow/blob/apache-arrow-26.0.1/LICENSE.txt) |

The example downloads model and dataset files directly from their publishers. Each retains its original terms. Consult the license and attribution at the pinned revisions. The corpus preparation script records partition names and SHA-256 values for the generated text. [SmolLM2-135M model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) · [WikiText dataset card](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3)
