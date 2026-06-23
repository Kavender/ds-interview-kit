"""LLM inference boilerplate — Anthropic and HuggingFace. Adapt as needed."""
import os
from dotenv import load_dotenv

load_dotenv()


# --- Anthropic ---
def call_claude(prompt: str, system: str = "", model: str = "claude-sonnet-4-6") -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    messages = [{"role": "user", "content": prompt}]
    response = client.messages.create(
        model=model,
        max_tokens=2048,
        system=system or "You are a helpful data science assistant.",
        messages=messages,
    )
    return response.content[0].text


def call_claude_batch(prompts: list[str], system: str = "") -> list[str]:
    return [call_claude(p, system=system) for p in prompts]


# --- HuggingFace pipeline ---
def load_hf_pipeline(task: str, model_name: str, device: int = -1):
    from transformers import pipeline
    return pipeline(task, model=model_name, device=device)


def hf_inference(pipe, inputs: list[str]) -> list:
    return pipe(inputs, batch_size=8, truncation=True)


# --- HuggingFace embeddings ---
def get_embeddings(texts: list[str], model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> list:
    from transformers import AutoModel, AutoTokenizer
    import torch
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    encoded = tokenizer(texts, padding=True, truncation=True, return_tensors="pt", max_length=512)
    with torch.no_grad():
        output = model(**encoded)
    embeddings = output.last_hidden_state[:, 0, :].numpy()
    return embeddings.tolist()


# --- Quick test ---
if __name__ == "__main__":
    result = call_claude("Summarize what Clarasight does in one sentence.")
    print(result)
