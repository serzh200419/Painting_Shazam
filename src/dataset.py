from pathlib import Path
from typing import Callable, Optional

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


def load_armenian_dataset(data_dir: str | Path | None = None) -> pd.DataFrame:
    """Load the Armenian paintings dataset, resolving image paths.

    Args:
        data_dir: Root of the armenian data folder (contains images/ and metadata/).
                  Defaults to data/armenian/armenian/ relative to this file's repo root.

    Returns:
        DataFrame with columns: image_path, painter, title, style, year.
    """
    if data_dir is None:
        repo_root = Path(__file__).parent.parent
        data_dir = repo_root / "data" / "armenian" / "armenian"

    data_dir = Path(data_dir)
    images_dir = data_dir / "images"
    metadata_path = data_dir / "metadata" / "Book1.xlsx"

    df = pd.read_excel(metadata_path, dtype=str)
    # Strip whitespace from column names (e.g. "painter " → "painter")
    df.columns = df.columns.str.strip()
    # The spreadsheet uses "type" for the style/movement column
    df = df.rename(columns={"type": "style"})

    rows = []
    skipped = 0

    for _, row in df.iterrows():
        filename = str(row["filename"]).strip()

        jpg_path = images_dir / f"{filename}.jpg"
        jpeg_path = images_dir / f"{filename}.jpeg"

        if jpg_path.exists():
            image_path = jpg_path
        elif jpeg_path.exists():
            image_path = jpeg_path
        else:
            skipped += 1
            continue

        rows.append(
            {
                "image_path": str(image_path),
                "painter": row.get("painter", ""),
                "title": row.get("title", ""),
                "style": row.get("style", ""),
                "year": row.get("year", ""),
            }
        )

    print(f"Skipped {skipped} row(s) due to missing image files.")
    return pd.DataFrame(rows)


class ArmenianPaintingsDataset(Dataset):
    """PyTorch Dataset for Armenian paintings, labelled by style."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        transform: Optional[Callable] = None,
    ) -> None:
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

        self.df["style"] = self.df["style"].fillna("Unknown")
        unique_styles = sorted(self.df["style"].unique())
        self.label_map: dict[str, int] = {s: i for i, s in enumerate(unique_styles)}
        self.df["label"] = self.df["style"].map(self.label_map)

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]

        image = Image.open(row["image_path"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        label = int(row["label"])
        return image, label

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def num_classes(self) -> int:
        return len(self.label_map)

    def get_label_map(self) -> dict[str, int]:
        return dict(self.label_map)


if __name__ == "__main__":
    from torchvision import transforms

    df = load_armenian_dataset()

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ]
    )

    dataset = ArmenianPaintingsDataset(df, transform=transform)

    print(f"\nDataset size : {len(dataset)}")
    print(f"Num classes  : {dataset.num_classes()}")
    print(f"Label map    : {dataset.get_label_map()}\n")

    image, label = dataset[0]
    print(f"Sample image shape : {image.shape}")
    print(f"Sample label index : {label}")
    print(f"Sample style name  : {list(dataset.label_map)[label]}")
