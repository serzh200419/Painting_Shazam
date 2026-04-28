"""
Embedding-based image retrieval using DINOv2.

Pipeline overview
-----------------
1. load_wikiart_dataset()  — metadata only, no images downloaded.
                             Reserved for style classification and unknown-image testing;
                             WikiArt is NEVER mixed into the Armenian identity index.

2. load_dino_model()       — loads facebook/dinov2-base once, eval mode.

3. extract_embedding()     — PIL image path → L2-normalised numpy vector.

4. build_armenian_index()  — embeds every Armenian painting with multiple augmented
                             views. Returns (embeddings, metadata) where each row
                             carries a painting_id so results can be grouped.

5. search_similar()        — cosine similarity search → aggregated per-painting
                             scores → threshold-gated structured result.
"""

from pathlib import Path
from typing import Any

import kagglehub
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModel

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Number of augmented views generated per painting during indexing.
# Higher = more robust, slower to build.
NUM_AUGMENTS: int = 15

# A query whose best aggregated score falls below this threshold is considered
# "not found" (i.e. not in the Armenian collection).
SIMILARITY_THRESHOLD: float = 0.80


# ---------------------------------------------------------------------------
# Part 1 — WikiArt metadata
# ---------------------------------------------------------------------------

def load_wikiart_dataset() -> pd.DataFrame:
    """Download and return WikiArt metadata from Kaggle (no images).

    NOTE: WikiArt is reserved for style classification and testing on unknown
    paintings.  It is NOT used in the Armenian identity/retrieval index.

    Returns:
        DataFrame with columns: style, artist, filename (relative path or URL).
        Exact columns depend on the Kaggle dataset structure.
    """
    print("Downloading WikiArt metadata via kagglehub …")
    dataset_path = kagglehub.dataset_download("steubk/wikiart", force_download=False)
    dataset_path = Path(dataset_path)
    print(f"WikiArt dataset path: {dataset_path}")

    candidates = (
        list(dataset_path.rglob("*.csv"))
        + list(dataset_path.rglob("*.parquet"))
        + list(dataset_path.rglob("*.tsv"))
    )
    if not candidates:
        raise FileNotFoundError(
            f"No metadata file found under {dataset_path}. "
            "Inspect the path manually and update this function."
        )

    meta_file = candidates[0]
    print(f"Using metadata file: {meta_file}")

    if meta_file.suffix == ".parquet":
        df = pd.read_parquet(meta_file)
    elif meta_file.suffix == ".tsv":
        df = pd.read_csv(meta_file, sep="\t", dtype=str)
    else:
        df = pd.read_csv(meta_file, dtype=str)

    rename_map = {
        "artist_name": "artist",
        "Artist": "artist",
        "Style": "style",
        "style": "style",
        "filename": "filename",
        "image_path": "filename",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    keep = [c for c in ("style", "artist", "filename") if c in df.columns]
    df = df[keep].reset_index(drop=True)

    print(f"WikiArt metadata loaded: {len(df)} rows, columns: {df.columns.tolist()}")
    return df


# ---------------------------------------------------------------------------
# Part 2 — DINOv2 model
# ---------------------------------------------------------------------------

_dino_model: Any = None
_dino_transform: transforms.Compose | None = None


def load_dino_model(device: str | None = None) -> tuple[Any, transforms.Compose, str]:
    """Load facebook/dinov2-base once; return (model, transform, device).

    Subsequent calls return the cached instance.
    """
    global _dino_model, _dino_transform

    if _dino_model is not None:
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        return _dino_model, _dino_transform, resolved_device

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading DINOv2 on {resolved_device} …")

    model = AutoModel.from_pretrained("facebook/dinov2-base")
    model.to(resolved_device)
    model.eval()

    # Standard ImageNet preprocessing used during DINOv2 pre-training
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    _dino_model = model
    _dino_transform = transform
    return model, transform, resolved_device


# ---------------------------------------------------------------------------
# Part 3 — Embedding extraction
# ---------------------------------------------------------------------------

# PIL-space augmentation pipeline used when building the index.
# Each call randomises independently, so repeated application yields
# different views of the same painting.
_PIL_AUGMENT = transforms.Compose([
    # Simulate slight reframing / photograph angle variation
    transforms.RandomApply(
        [transforms.RandomResizedCrop(256, scale=(0.85, 1.0), ratio=(0.9, 1.1))],
        p=0.7,
    ),
    # Simulate lighting / exposure differences
    transforms.RandomApply(
        [transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.1)],
        p=0.7,
    ),
    # Simulate slight tilt of camera or painting
    transforms.RandomApply(
        [transforms.RandomRotation(degrees=15)],
        p=0.5,
    ),
    # Simulate soft-focus or JPEG compression blur
    transforms.RandomApply(
        [transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))],
        p=0.3,
    ),
])


def _embed_pil(image: Image.Image) -> np.ndarray:
    """Return L2-normalised DINOv2 [CLS] embedding for a PIL image.

    Internal helper used by both extract_embedding and build_armenian_index
    to avoid re-opening the file when processing multiple augmented views.
    """
    model, transform, device = load_dino_model()

    tensor = transform(image).unsqueeze(0).to(device)   # (1, 3, 224, 224)
    with torch.no_grad():
        outputs = model(pixel_values=tensor)
        embedding = outputs.last_hidden_state[:, 0, :].squeeze(0).cpu().numpy()

    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm

    return embedding.astype(np.float32)


def extract_embedding(image_path: str) -> np.ndarray:
    """Return the L2-normalised DINOv2 [CLS] embedding for one image file.

    Args:
        image_path: Absolute or relative path to the image file.

    Returns:
        1-D float32 numpy array of shape (768,), L2-normalised.
    """
    image = Image.open(image_path).convert("RGB")
    return _embed_pil(image)


# ---------------------------------------------------------------------------
# Part 4 — Build Armenian index (multi-embedding)
# ---------------------------------------------------------------------------

def build_armenian_index(
    df: pd.DataFrame,
    num_augments: int = NUM_AUGMENTS,
) -> tuple[np.ndarray, list[dict]]:
    """Embed every Armenian painting using multiple augmented views.

    Each painting gets one clean embedding plus (num_augments - 1) randomly
    augmented versions.  Every row in the returned metadata carries a
    `painting_id` (int) so that search_similar() can group all views of
    the same painting and aggregate their similarity scores.

    IMPORTANT: Only Armenian paintings are indexed here.
               WikiArt data is intentionally excluded.

    Args:
        df:           DataFrame from load_armenian_dataset().
        num_augments: Total views per painting (1 clean + N-1 augmented).

    Returns:
        embeddings : np.ndarray of shape (num_paintings * num_augments, 768).
        metadata   : parallel list of dicts, each with painting_id + painting info.
    """
    embeddings: list[np.ndarray] = []
    metadata: list[dict] = []

    total = len(df)
    print(f"Building Armenian index: {total} paintings × {num_augments} views …")

    for painting_id, (_, row) in enumerate(df.iterrows()):
        path = row["image_path"]

        try:
            image = Image.open(path).convert("RGB")
        except Exception as exc:
            print(f"  [skip] {Path(path).name}: {exc}")
            continue

        painting_meta = {
            "painting_id": painting_id,
            "filename": Path(path).name,
            "image_path": path,
            "painter": row.get("painter", ""),
            "title": row.get("title", ""),
            "style": row.get("style", ""),
            "year": row.get("year", ""),
        }

        # View 0 is always the clean original; views 1..N-1 are augmented
        views = [image] + [_PIL_AUGMENT(image) for _ in range(num_augments - 1)]

        for view in views:
            try:
                emb = _embed_pil(view)
            except Exception as exc:
                print(f"  [skip aug] {Path(path).name}: {exc}")
                continue
            embeddings.append(emb)
            metadata.append(painting_meta)

        if (painting_id + 1) % 20 == 0 or (painting_id + 1) == total:
            print(f"  {painting_id + 1}/{total} paintings embedded")

    embeddings_array = np.stack(embeddings, axis=0)
    print(f"Index built: {embeddings_array.shape}  "
          f"({len(embeddings_array) // num_augments} paintings × {num_augments} views)")
    return embeddings_array, metadata


# ---------------------------------------------------------------------------
# Part 5 — Aggregated similarity search with unknown detection
# ---------------------------------------------------------------------------

def search_similar(
    query_image_path: str,
    embeddings: np.ndarray,
    metadata: list[dict],
    top_k: int = 5,
    threshold: float = SIMILARITY_THRESHOLD,
    aggregation: str = "max",
) -> dict:
    """Find the top-k most similar paintings using aggregated multi-view scores.

    Aggregation strategy
    --------------------
    Because each painting has multiple embeddings (one per augmented view),
    we compute per-painting scores by taking the MAX similarity across all
    views.  Max is preferred over mean here: a single strongly matching view
    is sufficient evidence of identity, whereas averaging would dilute the
    signal with weaker augmented views.

    Unknown detection
    -----------------
    If the best aggregated score is below `threshold`, the painting is
    considered "not found" in the Armenian collection.

    Args:
        query_image_path: Path to the query image.
        embeddings:       (N*aug, D) array from build_armenian_index().
        metadata:         Parallel list of dicts (each has painting_id).
        top_k:            Number of paintings to return when status=="found".
        threshold:        Minimum score to consider a match (default 0.80).
        aggregation:      "max" or "mean_top3" — how to combine per-view scores.

    Returns:
        {
            "status":     "found" | "not_found",
            "score":      float,          # best aggregated score
            "best_match": dict | None,    # top painting metadata (no painting_id)
            "top_k":      list[dict],     # all top_k results with scores
        }
    """
    query_emb = extract_embedding(query_image_path)      # (D,)
    similarities = embeddings @ query_emb                # (N*aug,) — fast dot product

    # --- Group per-view scores by painting_id ---
    painting_sims: dict[int, list[float]] = {}
    painting_meta_lookup: dict[int, dict] = {}

    for idx, sim in enumerate(similarities):
        pid = metadata[idx]["painting_id"]
        painting_sims.setdefault(pid, []).append(float(sim))
        if pid not in painting_meta_lookup:
            # Store metadata once per painting, dropping the internal painting_id key
            painting_meta_lookup[pid] = {
                k: v for k, v in metadata[idx].items() if k != "painting_id"
            }

    # --- Aggregate: max similarity across all views ---
    def _aggregate(sims: list[float]) -> float:
        if aggregation == "mean_top3":
            # Average the top-3 view scores — smoother but slightly less peak-sensitive
            return float(np.mean(sorted(sims, reverse=True)[:3]))
        # Default: max — a single strong view is sufficient evidence
        return max(sims)

    aggregated = {pid: _aggregate(sims) for pid, sims in painting_sims.items()}

    # --- Rank paintings ---
    ranked = sorted(aggregated.items(), key=lambda x: x[1], reverse=True)
    best_pid, best_score = ranked[0]

    top_k_results = []
    for pid, score in ranked[:top_k]:
        entry = dict(painting_meta_lookup[pid])
        entry["score"] = score
        top_k_results.append(entry)

    # --- Unknown detection ---
    if best_score < threshold:
        return {
            "status": "not_found",
            "score": best_score,
            "best_match": None,
            "top_k": top_k_results,
        }

    return {
        "status": "found",
        "score": best_score,
        "best_match": dict(painting_meta_lookup[best_pid]),
        "top_k": top_k_results,
    }


# ---------------------------------------------------------------------------
# Part 6 — Test pipeline
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from dataset import load_armenian_dataset

    def _print_result(label: str, result: dict) -> None:
        print(f"\n  Status : {result['status']}  (score={result['score']:.4f})")
        if result["best_match"]:
            m = result["best_match"]
            print(f"  Match  : {m['painter']} — {m['title']} ({m['year']})")
            print(f"  File   : {Path(m['image_path']).name}")
        else:
            print("  Match  : — (below threshold, painting not in collection)")
        print(f"  Top-3 aggregated scores:")
        for r in result["top_k"][:3]:
            print(f"    {r['score']:.4f}  {r['painter']} — {r['title']}")

    # 1. Load Armenian dataset
    print("=" * 60)
    print("Step 1: Load Armenian dataset")
    print("=" * 60)
    df = load_armenian_dataset()
    print(f"Loaded {len(df)} paintings.\n")

    # 2. Build multi-view index
    print("=" * 60)
    print("Step 2: Build multi-view embedding index")
    print("=" * 60)
    embeddings, metadata = build_armenian_index(df)
    print()

    # 3a. Test — exact same image (should always be found, score ≈ 1.0)
    query_path = metadata[0]["image_path"]
    print("=" * 60)
    print(f"Test A: Exact match query")
    print(f"  Query: {Path(query_path).name}")
    print("=" * 60)
    result_a = search_similar(query_path, embeddings, metadata, top_k=5)
    _print_result("A", result_a)

    # 3b. Test — augmented version of same image (should still be found)
    print("\n" + "=" * 60)
    print("Test B: Augmented version of same image")
    print("=" * 60)
    original_pil = Image.open(query_path).convert("RGB")
    augmented_pil = _PIL_AUGMENT(original_pil)
    # Save to a temp file so search_similar can open it
    tmp_path = Path(query_path).parent / "_tmp_augmented_query.jpg"
    augmented_pil.save(str(tmp_path))
    result_b = search_similar(str(tmp_path), embeddings, metadata, top_k=5)
    _print_result("B", result_b)
    tmp_path.unlink(missing_ok=True)

    # 3c. Test — synthetic random-noise image (should be not_found)
    print("\n" + "=" * 60)
    print("Test C: Random noise image (unknown / not in collection)")
    print("=" * 60)
    rng = np.random.default_rng(42)
    noise = (rng.integers(0, 256, (224, 224, 3), dtype=np.uint8))
    noise_pil = Image.fromarray(noise, mode="RGB")
    tmp_noise = Path(query_path).parent / "_tmp_noise_query.jpg"
    noise_pil.save(str(tmp_noise))
    result_c = search_similar(str(tmp_noise), embeddings, metadata, top_k=5)
    _print_result("C", result_c)
    tmp_noise.unlink(missing_ok=True)
