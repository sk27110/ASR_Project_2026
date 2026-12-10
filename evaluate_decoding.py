import argparse
import csv
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from tqdm.auto import tqdm

from src.datasets.data_utils import get_dataloaders
from src.metrics.utils import calc_cer, calc_wer
from src.text_encoder.ctc_beam_search import ctc_prefix_beam_search


def main():
    parser = argparse.ArgumentParser(description="Compare CTC decoders on the saved validation split.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--examples", type=int, default=8)
    args = parser.parse_args()
    if args.beam_width < 1 or args.examples < 0:
        parser.error("--beam-width must be positive and --examples must be nonnegative")

    config = OmegaConf.load(args.checkpoint.parent / "config.yaml")
    del config.datasets["train"]
    for part in list(config.datasets.keys()):
        if part != "val":
            del config.datasets[part]

    encoder = instantiate(config.text_encoder)
    loaders, transforms = get_dataloaders(config, encoder, args.device)
    model = instantiate(config.model, n_tokens=len(encoder)).to(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    del checkpoint
    model.eval()

    rows = []
    with torch.inference_mode():
        for batch in tqdm(loaders["val"], desc="val"):
            for name in config.trainer.device_tensors:
                batch[name] = batch[name].to(args.device)
            for name, transform in (transforms.get("inference") or {}).items():
                batch[name] = transform(batch[name])
            output = model(**batch)
            for scores, length, text, path in zip(
                output["log_probs"].cpu(),
                output["log_probs_length"].cpu().tolist(),
                batch["text"],
                batch["audio_path"],
            ):
                scores = scores[:length]
                reference = encoder.normalize_text(text)
                greedy = encoder.ctc_decode(scores.argmax(-1))
                beam = encoder.decode(ctc_prefix_beam_search(scores, args.beam_width))
                rows.append({
                    "audio_path": str(path),
                    "reference": reference,
                    "argmax": greedy,
                    "beam": beam,
                    "argmax_cer": calc_cer(reference, greedy),
                    "argmax_wer": calc_wer(reference, greedy),
                    "beam_cer": calc_cer(reference, beam),
                    "beam_wer": calc_wer(reference, beam),
                })

    if not rows:
        raise SystemExit("Validation split is empty")
    for decoder in ("argmax", "beam"):
        cer, wer = (
            sum(row[f"{decoder}_{metric}"] for row in rows) / len(rows)
            for metric in ("cer", "wer")
        )
        print(f"{decoder}: CER={cer:.2%} WER={wer:.2%} ({len(rows)} utterances)")

    report = args.checkpoint.with_name(f"{args.checkpoint.stem}_beam{args.beam_width}.tsv")
    with report.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    for row in rows[:args.examples]:
        print(f"\nReference: {row['reference']}\nArgmax:    {row['argmax']}\nBeam:      {row['beam']}")
    print(f"\nPredictions saved to {report}")


if __name__ == "__main__":
    main()
