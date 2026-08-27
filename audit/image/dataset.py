"""Sidewalk label crops as a torch dataset.

The task is the reviewers' own: shown a crop centred on a label, decide whether
the label is correct. All four regimes load the crops this way.

Splits are grouped by neighbourhood, never by label -- two labels on one
panorama share lighting, camera and often the same pavement, so a random split
puts near-duplicates on both sides. `experiment.py` handles the grouping.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class CropDataset(Dataset):
    """Returns (image, label, uid)."""

    def __init__(self, meta: pd.DataFrame, root: Path, size: int = 224,
                 augment: bool = False):
        self.meta = meta.reset_index(drop=True)
        self.root = Path(root)
        self.size = size
        self.augment = augment
        self.mean = torch.tensor(MEAN)[:, None, None]
        self.std = torch.tensor(STD)[:, None, None]

    def __len__(self) -> int:
        return len(self.meta)

    def __getitem__(self, i):
        r = self.meta.iloc[i]
        im = Image.open(self.root / r.path).convert("RGB")

        if self.augment:
            # Crops are already centred on the label, so anything that shifts
            # the frame far risks pushing the label out of it. Flips and mild
            # brightness only; no random-resized-crop.
            if np.random.rand() < 0.5:
                im = im.transpose(Image.FLIP_LEFT_RIGHT)
            im = im.resize((self.size, self.size), Image.BILINEAR)
            x = torch.from_numpy(np.asarray(im, np.float32) / 255.0)
            x = x.permute(2, 0, 1)
            x = (x * np.random.uniform(0.9, 1.1)).clamp(0, 1)
        else:
            im = im.resize((self.size, self.size), Image.BILINEAR)
            x = torch.from_numpy(np.asarray(im, np.float32) / 255.0)
            x = x.permute(2, 0, 1)

        x = (x - self.mean) / self.std
        return x, int(r.y), str(r.uid)
