"""Fine-tune Qwen on fixed MGPHot and MagnaTagATune batches."""

import argparse
import gc
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from .common import odd_one_out_loss, split, validate, write_json
from .qwen_mixed import OUTPUT, ROOT, load
from .qwen_model import MODEL, Cache, Encoder

SETTINGS = {
    "model": MODEL,
    "lr": 5e-5,
    "temperature": 0.05,
    "seed": 42,
    "objective": "odd-one-out",
    "rank": 64,
    "alpha": 128,
    "window_seconds": 300,
}


def backward(cache, batch, pairs):
    total = 0.0
    for part in split(batch, pairs):
        embeddings, _, _ = cache.features(part)
        loss = odd_one_out_loss(embeddings, part, SETTINGS["temperature"])
        loss = loss * (len(part.prompts) / len(batch.prompts))
        loss.backward()
        total += loss.item()
        del embeddings, loss
    return total


def update(cache, optimizer, batch):
    for pairs in (4, 2, 1):
        optimizer.zero_grad(set_to_none=True)
        try:
            loss = backward(cache, batch, pairs)
            break
        except torch.cuda.OutOfMemoryError:
            if pairs == 1:
                raise
        gc.collect()
        torch.cuda.empty_cache()

    params = list(cache.encoder.params.values())
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    if cache.encoder.proj.weight.grad is None or params[0].grad is None:
        raise RuntimeError("Missing projection or adapter gradients")
    optimizer.step()
    return loss, norm.item()


def save(output, encoder, optimizer, settings, step, history, evaluated):
    path = output / (f"step-{step}.pt" if evaluated else "latest.pt")
    temp = path.with_suffix(".tmp")
    torch.save(
        {
            "settings": settings,
            "step": step,
            "history": history,
            "adapter": {k: v.detach().cpu() for k, v in encoder.params.items()},
            "optimizer": optimizer.state_dict(),
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(),
        },
        temp,
    )
    temp.replace(path)
    write_json(
        output / "training.json",
        dict(**settings, step=step, history=history, latest=path.name),
    )


def restore(path, encoder, optimizer, settings):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (
        state["settings"] != settings
        or state["adapter"].keys() != encoder.params.keys()
    ):
        raise ValueError("Data, model or optimizer settings differ from checkpoint")
    with torch.no_grad():
        for name, param in encoder.params.items():
            param.copy_(state["adapter"][name])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    return state["step"], state["history"]


def batch_slices(batches, done, max_steps):
    """Continue at the next recorded batch, wrapping without changing order."""
    while done < max_steps:
        offset = done % len(batches)
        chunk = batches[offset : offset + max_steps - done]
        yield chunk
        done += len(chunk)


def train(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if not args.resume and (
        (output / "training.json").exists() or any(output.glob("*.pt"))
    ):
        raise FileExistsError("Choose an empty --output or provide --resume")
    data = load(args.data)
    settings = dict(SETTINGS, data_sha256=data.digest)
    torch.manual_seed(settings["seed"])
    encoder = Encoder()
    optimizer = torch.optim.AdamW(
        encoder.params.values(), lr=settings["lr"], fused=True
    )
    done, history = 0, []
    if args.resume:
        done, history = restore(args.resume, encoder, optimizer, settings)

    with ThreadPoolExecutor(5) as workers:
        cache = Cache(encoder, data.paths, workers, cache_gib=56)
        for batches in batch_slices(data.train, done, args.max_steps):
            encoder.lm.train()
            for batch in cache.prefetched(batches):
                loss, norm = update(cache, optimizer, batch)
                done += 1
                if done == 1 or done % 8 == 0:
                    print(f"step={done} loss={loss:.5f} grad={norm:.4f}")
                evaluate = done % 2500 == 0 or done == args.max_steps
                if evaluate:
                    encoder.lm.eval()
                    scores = {
                        name: validate(cache, val)
                        for name, val in data.validation.items()
                    }
                    history.append(dict(step=done, **scores))
                    print(history[-1])
                if done == 1 or done % 125 == 0 or evaluate:
                    save(output, encoder, optimizer, settings, done, history, evaluate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--resume", type=Path, default=os.getenv("QWEN_RESUME"))
    parser.add_argument("--max-steps", type=int, default=7500)
    args = parser.parse_args()
    if args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    train(args)


if __name__ == "__main__":
    main()
