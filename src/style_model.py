"""
Style classifier for paintings using DINOv2 embeddings + Linear SVM.

Design
------
This module is the SECOND stage of the pipeline, completely independent of the
Armenian identity-recognition index.  It answers "what style is this painting?"
rather than "is this painting in our collection?".

Flow
----
1. load_wikiart_paths()         — scan kagglehub cache; random-sample 4000 images.
2. build_style_embeddings()     — DINOv2-embed each image; result is cached to disk.
3. train_style_classifier()     — fit a calibrated LinearSVC on the embeddings.
4. save_style_model() /
   load_style_model()           — joblib persistence for classifier + label encoder.
5. predict_style()              — single-image inference returning style + confidence.

Rules
-----
* Armenian dataset is NEVER used here — this is WikiArt-only training.
* Identity recognition pipeline (embeddings.py) is not modified.
* No FAISS, no YOLO, no detection.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import kagglehub
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).parent))
from embeddings import extract_embedding  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Total number of WikiArt images to use for training (random subsample).
TOTAL_SAMPLES: int = 4000

# Styles with fewer images than this are excluded — too rare to learn reliably.
MIN_PER_STYLE: int = 20

# Default paths for model artefacts
_REPO_ROOT = Path(__file__).parent.parent
DEFAULT_MODEL_DIR = _REPO_ROOT / "models"
DEFAULT_CLF_PATH = DEFAULT_MODEL_DIR / "style_classifier.joblib"
DEFAULT_ENCODER_PATH = DEFAULT_MODEL_DIR / "style_label_encoder.joblib"
DEFAULT_EMBEDDING_CACHE = DEFAULT_MODEL_DIR / "wikiart_embeddings.npz"


# ---------------------------------------------------------------------------
# Part 1 — Load WikiArt image paths (4000 random sample)
# ---------------------------------------------------------------------------

def load_wikiart_paths(
    total_samples: int = TOTAL_SAMPLES,
    min_per_style: int = MIN_PER_STYLE,
    seed: int = 42,
) -> pd.DataFrame:
    """Scan the local WikiArt kagglehub cache and return a random 4000-image sample.

    WikiArt (steubk/wikiart) stores images as:
        wikiart/<StyleName>/<artist>_<title>.jpg

    The top-level directory name IS the style label — no CSV required.
    After dropping rare styles, the full path list is globally shuffled and
    trimmed to `total_samples`, giving a proportional-but-random subsample.

    Args:
        total_samples: Maximum total images to return across all styles.
        min_per_style: Drop styles that have fewer images than this.
        seed:          Random seed for reproducible sampling.

    Returns:
        DataFrame with columns: image_path (str), style (str).

    Raises:
        FileNotFoundError: if the dataset has not been downloaded yet.
    """
    dataset_root = kagglehub.dataset_download("steubk/wikiart", force_download=False)
    dataset_root = Path(dataset_root)

    # Locate the directory that holds the per-style subdirectories.
    # steubk/wikiart unpacks as: <cache>/versions/1/1/<StyleName>/*.jpg
    # The intermediate folder name varies by version, so we search for the
    # first subdirectory whose children look like style folders (contain images).
    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

    def _find_style_root(path: Path) -> Path | None:
        """Walk up to two levels down to find the directory that contains
        style subdirectories (i.e. dirs whose children are image files)."""
        for candidate in [path] + sorted(path.iterdir() if path.is_dir() else []):
            if not candidate.is_dir():
                continue
            children = [p for p in candidate.iterdir() if p.is_dir()]
            # A style root has multiple subdirectories that contain images
            if len(children) >= 5 and any(
                any(f.suffix.lower() in IMAGE_EXTS for f in c.iterdir() if f.is_file())
                for c in children[:3]
            ):
                return candidate
        return None

    wikiart_dir = _find_style_root(dataset_root)
    if wikiart_dir is None:
        raise FileNotFoundError(
            f"Cannot find style subdirectories under {dataset_root}. "
            "The dataset may still be downloading or the layout has changed."
        )
    print(f"WikiArt style root: {wikiart_dir}")

    all_rows: list[dict] = []
    style_dirs = sorted(p for p in wikiart_dir.iterdir() if p.is_dir())

    if not style_dirs:
        raise FileNotFoundError(
            f"No style subdirectories found under {wikiart_dir}. "
            "The dataset may still be downloading."
        )

    for style_dir in style_dirs:
        style = style_dir.name
        images = [p for p in style_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS]

        if len(images) < min_per_style:
            continue  # skip rare styles

        for img_path in images:
            all_rows.append({"image_path": str(img_path), "style": style})

    df = pd.DataFrame(all_rows)
    print(f"WikiArt full scan: {len(df)} images across {df['style'].nunique()} styles.")

    # Global random sample of exactly total_samples rows
    if len(df) > total_samples:
        df = df.sample(n=total_samples, random_state=seed).reset_index(drop=True)

    print(
        f"Using {len(df)} randomly sampled images across "
        f"{df['style'].nunique()} styles."
    )
    return df


# ---------------------------------------------------------------------------
# Part 2 — Build embedding dataset (with disk cache)
# ---------------------------------------------------------------------------

def build_style_embeddings(
    df: pd.DataFrame,
    cache_path: str | Path = DEFAULT_EMBEDDING_CACHE,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute DINOv2 embeddings for all WikiArt images, with disk caching.

    Embeddings are expensive to compute on CPU (~0.1–0.2 s each).
    The first run saves results to `cache_path` as a compressed .npz file.
    Subsequent runs load from cache instantly.

    NOTE: This uses WikiArt images ONLY. Armenian dataset is not involved.

    Args:
        df:         DataFrame from load_wikiart_paths() with image_path + style.
        cache_path: Path to .npz file for caching embeddings.

    Returns:
        X : np.ndarray of shape (N, 768), float32 DINOv2 embeddings.
        y : np.ndarray of shape (N,), string style labels (parallel to X).
    """
    cache_path = Path(cache_path)

    if cache_path.exists():
        print(f"Loading cached embeddings from {cache_path} …")
        data = np.load(cache_path, allow_pickle=True)
        X = data["X"].astype(np.float32)
        y = data["y"]
        print(f"  Loaded: X={X.shape}, {len(np.unique(y))} styles")
        return X, y

    cache_path.parent.mkdir(parents=True, exist_ok=True)

    embeddings: list[np.ndarray] = []
    labels: list[str] = []
    skipped = 0
    total = len(df)

    print(f"Computing embeddings for {total} WikiArt images …")
    for i, (_, row) in enumerate(df.iterrows()):
        try:
            emb = extract_embedding(row["image_path"])
        except Exception as exc:
            skipped += 1
            if skipped <= 5:
                print(f"  [skip] {Path(row['image_path']).name}: {exc}")
            continue

        embeddings.append(emb)
        labels.append(row["style"])

        if (i + 1) % 200 == 0 or (i + 1) == total:
            print(f"  {i + 1}/{total} done  ({skipped} skipped)")

    X = np.stack(embeddings, axis=0).astype(np.float32)
    y = np.array(labels)

    np.savez_compressed(cache_path, X=X, y=y)
    print(f"Embeddings cached to {cache_path}  shape={X.shape}")
    return X, y


# ---------------------------------------------------------------------------
# Part 3 — Train classifier
# ---------------------------------------------------------------------------

def train_style_classifier(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[CalibratedClassifierCV, LabelEncoder, dict]:
    """Train a calibrated LinearSVC on DINOv2 embeddings.

    LinearSVC is chosen because:
    - DINOv2 embeddings are 768-dim and already highly separable
    - LinearSVC trains in seconds even on thousands of samples
    - CalibratedClassifierCV wraps it to provide per-class probabilities

    Args:
        X:            (N, 768) embedding matrix from build_style_embeddings().
        y:            (N,) string style labels.
        test_size:    Fraction of data held out for evaluation.
        random_state: Seed for reproducible splits.

    Returns:
        clf     : Fitted CalibratedClassifierCV ready for prediction.
        encoder : Fitted LabelEncoder (style string ↔ int index).
        metrics : Dict with accuracy and full classification report string.
    """
    encoder = LabelEncoder()
    y_enc = encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=test_size, random_state=random_state, stratify=y_enc
    )

    print(
        f"Training on {len(X_train)} samples, "
        f"evaluating on {len(X_test)} …  "
        f"({len(encoder.classes_)} classes)"
    )

    base_svm = LinearSVC(max_iter=2000, C=0.1)
    clf = CalibratedClassifierCV(base_svm, cv=3)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    report = classification_report(
        y_test, y_pred, target_names=encoder.classes_, zero_division=0
    )
    accuracy = float((y_pred == y_test).mean())

    print(f"\nTest accuracy: {accuracy:.4f}\n")
    print(report)

    return clf, encoder, {"accuracy": accuracy, "report": report}


# ---------------------------------------------------------------------------
# Part 4 — Save / load model artefacts
# ---------------------------------------------------------------------------

def save_style_model(
    clf: CalibratedClassifierCV,
    encoder: LabelEncoder,
    clf_path: str | Path = DEFAULT_CLF_PATH,
    encoder_path: str | Path = DEFAULT_ENCODER_PATH,
) -> None:
    """Persist classifier and label encoder to disk via joblib."""
    clf_path = Path(clf_path)
    encoder_path = Path(encoder_path)
    clf_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(clf, clf_path)
    joblib.dump(encoder, encoder_path)
    print(f"Model saved:   {clf_path}")
    print(f"Encoder saved: {encoder_path}")


def load_style_model(
    clf_path: str | Path = DEFAULT_CLF_PATH,
    encoder_path: str | Path = DEFAULT_ENCODER_PATH,
) -> tuple[CalibratedClassifierCV, LabelEncoder]:
    """Load a previously saved classifier and label encoder from disk."""
    clf_path = Path(clf_path)
    if not clf_path.exists():
        raise FileNotFoundError(
            f"No saved model at {clf_path}. Run the __main__ block to train first."
        )
    clf = joblib.load(clf_path)
    encoder = joblib.load(encoder_path)
    print(f"Model loaded from {clf_path}")
    return clf, encoder


# ---------------------------------------------------------------------------
# Part 5 — Prediction
# ---------------------------------------------------------------------------

def predict_style(
    image_path: str,
    clf: CalibratedClassifierCV,
    encoder: LabelEncoder,
    top_n: int = 5,
) -> dict:
    """Predict the painting style for a single image.

    Args:
        image_path: Path to the image file.
        clf:        Fitted classifier from train_style_classifier() or load_style_model().
        encoder:    Fitted LabelEncoder from the same training run.
        top_n:      Number of top-scoring styles to include in the response.

    Returns:
        {
            "predicted_style": str,
            "confidence":      float,
            "top_styles": [{"style": str, "confidence": float}, ...]
        }
    """
    emb = extract_embedding(image_path).reshape(1, -1)  # (1, 768)
    proba = clf.predict_proba(emb)[0]                   # (num_classes,)

    top_indices = np.argsort(proba)[::-1][:top_n]
    top_styles = [
        {"style": encoder.classes_[i], "confidence": float(proba[i])}
        for i in top_indices
    ]

    return {
        "predicted_style": top_styles[0]["style"],
        "confidence": top_styles[0]["confidence"],
        "top_styles": top_styles,
    }


# ---------------------------------------------------------------------------
# Main / training script
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Step 1 — Sample 4000 random WikiArt images
    print("=" * 60)
    print("Step 1: Load WikiArt paths (4000 random sample)")
    print("=" * 60)
    try:
        wikiart_df = load_wikiart_paths(total_samples=TOTAL_SAMPLES)
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        print(
            "\nThe WikiArt dataset must finish downloading before training.\n"
            "Run again once kagglehub has completed the download."
        )
        sys.exit(1)

    print("\nClass distribution:")
    print(wikiart_df["style"].value_counts().to_string())
    print()

    # Step 2 — Build / load embedding cache
    print("=" * 60)
    print("Step 2: Build DINOv2 embeddings  (cached after first run)")
    print("=" * 60)
    X, y = build_style_embeddings(wikiart_df)
    print()

    # Step 3 — Train
    print("=" * 60)
    print("Step 3: Train LinearSVC classifier")
    print("=" * 60)
    clf, encoder, metrics = train_style_classifier(X, y)
    print()

    # Step 4 — Save artefacts
    print("=" * 60)
    print("Step 4: Save model artefacts")
    print("=" * 60)
    save_style_model(clf, encoder)
    print()

    # Step 5 — Demo inference on one sample
    print("=" * 60)
    print("Step 5: Single-image inference demo")
    print("=" * 60)
    sample_path = wikiart_df["image_path"].iloc[0]
    sample_true = wikiart_df["style"].iloc[0]
    result = predict_style(sample_path, clf, encoder, top_n=5)

    print(f"Image      : {Path(sample_path).name}")
    print(f"True style : {sample_true}")
    print(f"Predicted  : {result['predicted_style']}  "
          f"(confidence={result['confidence']:.3f})")
    print("Top-5 predictions:")
    for entry in result["top_styles"]:
        marker = " <-- TRUE" if entry["style"] == sample_true else ""
        print(f"  {entry['confidence']:.3f}  {entry['style']}{marker}")
