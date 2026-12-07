import torch
from torch.nn.utils.rnn import pad_sequence


def collate_fn(dataset_items: list[dict]):
    """
    Collate and pad fields in the dataset items.
    Converts individual items into a batch.

    Args:
        dataset_items (list[dict]): list of objects from
            dataset.__getitem__.
    Returns:
        result_batch (dict[Tensor]): dict, containing batch-version
            of the tensors.
    """

    audio = [item["audio"].squeeze(0) for item in dataset_items]
    frames = [item["spectrogram"].squeeze(0).T for item in dataset_items]
    targets = [item["text_encoded"].flatten().long() for item in dataset_items]
    return {
        "audio": pad_sequence(audio, batch_first=True).unsqueeze(1),
        "audio_length": torch.tensor([len(wave) for wave in audio]),
        "spectrogram": pad_sequence(frames, batch_first=True).transpose(1, 2),
        "spectrogram_length": torch.tensor([len(frame) for frame in frames]),
        "text_encoded": pad_sequence(targets, batch_first=True),
        "text_encoded_length": torch.tensor([len(target) for target in targets]),
        "text": [item["text"] for item in dataset_items],
        "audio_path": [item["audio_path"] for item in dataset_items],
    }
