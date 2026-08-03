"""
Standalone offline script for ROME-style rank-one model editing on Llama 3.1.

Applies a targeted weight edit to a single transformer MLP layer to suppress
or overwrite a specific factual association. Not called from the live FastAPI
app — run this manually when you want to hard-forget something.

Requires HuggingFace-format Llama 3.1 weights (not Ollama's GGUF).

Usage:
    python -m backend.rome_edit \
        --model-path /path/to/llama-3.1-8b \
        --fact "The user's name is Swaroop" \
        --target "I don't know the user's name" \
        --output-path ./data/llama-3.1-8b-edited

After editing, repackage into Ollama:
    1. Create a Modelfile:
         FROM ./data/llama-3.1-8b-edited
    2. Build:
         ollama create llama3.1:8b-edited -f Modelfile
    3. Update config.py:
         CHAT_MODEL = "llama3.1:8b-edited"
"""

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_LAYER = 17
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model_and_tokenizer(model_path: str):
    print(f"Loading model from {model_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float32,
        device_map=DEVICE,
        low_cpu_mem_usage=True,
    )
    model.eval()
    print(f"Model loaded on {DEVICE} ({model.config.num_hidden_layers} layers, "
          f"hidden_size={model.config.hidden_size})")
    return model, tokenizer


def _get_mlp_module(model, layer: int):
    """Return the MLP submodule and its down_proj for a given layer."""
    layer_module = model.model.layers[layer]
    return layer_module.mlp, layer_module.mlp.down_proj


def compute_subject_key(model, tokenizer, fact: str, layer: int) -> torch.Tensor:
    """Run the fact string through the model and capture the MLP input at the
    target layer for the last token of the subject.

    The MLP input is the hidden state entering the MLP block — this is the
    "key" vector that the MLP uses to look up the factual association.
    We take the last-token representation because autoregressive models
    concentrate subject information at the final subject token position.
    """
    captured = {}

    def hook_fn(module, input, output):
        captured["mlp_input"] = input[0].detach()

    mlp, _ = _get_mlp_module(model, layer)
    handle = mlp.register_forward_hook(hook_fn)

    inputs = tokenizer(fact, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        model(**inputs)

    handle.remove()

    # Use the last token position as the subject key
    key = captured["mlp_input"][0, -1, :].clone()
    return key


def compute_value_delta(
    model, tokenizer, fact: str, target: str, layer: int
) -> torch.Tensor:
    """Compute the difference in MLP output between the original fact and the
    desired target completion at the specified layer.

    This delta represents the shift we want to inject: when the model
    encounters the subject key, the MLP should output v_new instead of v_old.
    """
    captured_outputs = {}

    def hook_fn(module, input, output):
        captured_outputs.setdefault("values", []).append(output.detach())

    mlp, _ = _get_mlp_module(model, layer)

    # Forward pass with the original fact
    handle = mlp.register_forward_hook(hook_fn)
    inputs_old = tokenizer(fact, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        model(**inputs_old)
    handle.remove()
    v_old = captured_outputs["values"][0][0, -1, :].clone()

    # Forward pass with the target replacement
    captured_outputs.clear()
    handle = mlp.register_forward_hook(hook_fn)
    inputs_new = tokenizer(target, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        model(**inputs_new)
    handle.remove()
    v_new = captured_outputs["values"][0][0, -1, :].clone()

    return v_new - v_old


def apply_rome_edit(
    model, layer: int, key: torch.Tensor, delta: torch.Tensor
) -> None:
    """Apply a rank-one update to the down_proj weight matrix at the target layer.

    The update formula (simplified ROME without covariance estimation):
        W_new = W_old + delta @ key^T / (key^T @ key)

    This modifies the weight matrix so that when the MLP receives the subject's
    key vector as input, its output shifts by `delta` — effectively rewriting
    what the model "recalls" for that subject.

    The down_proj matrix is shaped (hidden_size, intermediate_size). The key
    vector comes from the hidden_size dimension (MLP input), and the delta
    is in the hidden_size dimension (MLP output). The rank-one update targets
    the correct dimensions accordingly.
    """
    _, down_proj = _get_mlp_module(model, layer)
    W = down_proj.weight.data  # shape: (hidden_size, intermediate_size)

    # down_proj computes: output = W @ intermediate_input
    # But the key is the MLP *input* (before gate/up projection), not the
    # intermediate representation. We need to project the key through gate+up
    # to get the actual vector that down_proj sees.
    #
    # For the rank-one update to work correctly on down_proj, we need the
    # intermediate-space key. We compute this by running the key through
    # gate_proj and up_proj (the first half of the MLP).
    mlp, _ = _get_mlp_module(model, layer)
    with torch.no_grad():
        key_hidden = key.unsqueeze(0)  # (1, hidden_size)
        gate = mlp.gate_proj(key_hidden)
        up = mlp.up_proj(key_hidden)
        k_intermediate = (torch.nn.functional.silu(gate) * up).squeeze(0)
        # k_intermediate shape: (intermediate_size,)

    denom = k_intermediate @ k_intermediate
    if denom.abs() < 1e-10:
        print("WARNING: Key vector norm near zero — edit may be ineffective.")
        denom = denom + 1e-10

    # Rank-one update: W_new = W + delta.unsqueeze(1) @ k_intermediate.unsqueeze(0) / denom
    update = torch.outer(delta, k_intermediate) / denom
    W += update

    print(f"Applied rank-one edit to layer {layer} down_proj "
          f"(weight shape: {W.shape}, update norm: {update.norm().item():.4f})")


def verify_edit(model, tokenizer, prompt: str, label: str, max_new_tokens: int = 50):
    """Generate a short completion from the model and print it."""
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False
        )
    text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    # Strip the input prompt from the output
    completion = text[len(tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=True)):]
    print(f"  [{label}] {prompt}")
    print(f"  -> {completion.strip()}\n")


def main():
    parser = argparse.ArgumentParser(
        description="ROME-style rank-one model edit for Llama 3.1"
    )
    parser.add_argument(
        "--model-path", required=True,
        help="Path to HuggingFace-format Llama 3.1 checkpoint"
    )
    parser.add_argument(
        "--fact", required=True,
        help="The fact to suppress (e.g., \"The user's name is Swaroop\")"
    )
    parser.add_argument(
        "--target", required=True,
        help="The desired replacement (e.g., \"I don't know the user's name\")"
    )
    parser.add_argument(
        "--layer", type=int, default=DEFAULT_LAYER,
        help=f"Transformer layer to edit (default: {DEFAULT_LAYER})"
    )
    parser.add_argument(
        "--output-path", required=True,
        help="Where to save the edited checkpoint"
    )
    parser.add_argument(
        "--verify-prompt",
        help="Optional prompt to test before/after the edit. "
             "Defaults to the fact string."
    )
    args = parser.parse_args()

    if not Path(args.model_path).exists():
        print(f"Error: Model path does not exist: {args.model_path}")
        sys.exit(1)

    model, tokenizer = load_model_and_tokenizer(args.model_path)

    if args.layer < 0 or args.layer >= model.config.num_hidden_layers:
        print(f"Error: Layer {args.layer} out of range "
              f"(model has {model.config.num_hidden_layers} layers)")
        sys.exit(1)

    verify_prompt = args.verify_prompt or args.fact

    # Pre-edit verification
    print("\n--- Pre-edit completion ---")
    verify_edit(model, tokenizer, verify_prompt, "BEFORE")

    # Compute ROME components
    print(f"Computing subject key at layer {args.layer} ...")
    key = compute_subject_key(model, tokenizer, args.fact, args.layer)
    print(f"  Key vector norm: {key.norm().item():.4f}")

    print(f"Computing value delta ...")
    delta = compute_value_delta(model, tokenizer, args.fact, args.target, args.layer)
    print(f"  Delta vector norm: {delta.norm().item():.4f}")

    # Apply edit
    print(f"\nApplying ROME edit ...")
    apply_rome_edit(model, args.layer, key, delta)

    # Post-edit verification
    print("--- Post-edit completion ---")
    verify_edit(model, tokenizer, verify_prompt, "AFTER")

    # Save
    output_path = Path(args.output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"Saving edited model to {output_path} ...")
    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)
    print(f"Saved.\n")

    print("To use this with Ollama:")
    print(f"  1. Create a Modelfile with: FROM {output_path}")
    print(f"  2. Run: ollama create llama3.1:8b-edited -f Modelfile")
    print(f"  3. Update config.py: CHAT_MODEL = \"llama3.1:8b-edited\"")


if __name__ == "__main__":
    main()
