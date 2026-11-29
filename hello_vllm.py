import modal

image = modal.Image.debian_slim(python_version="3.12").pip_install("vllm")
app = modal.App("kv-offload-bench-hello", image=image)

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"  # tiny, cheap first test

@app.function(gpu="L4", timeout=900)
def generate(prompt: str) -> str:
    from vllm import LLM, SamplingParams
    llm = LLM(model=MODEL, max_model_len=4096)
    out = llm.generate([prompt], SamplingParams(max_tokens=64, temperature=0))
    return out[0].outputs[0].text

@app.local_entrypoint()
def main():
    print(generate.remote("Explain the KV cache in one sentence."))