"""
Unified inference pipeline: identity recognition → style classification.

Two-stage design
----------------
Stage 1 — Identity (Armenian collection)
    DINOv2 embedding → cosine similarity against the Armenian index.
    Decision is made using both absolute score and margin over second-best:

        CONFIDENT_MATCH  best >= confident_threshold (0.85) AND margin >= min_margin (0.05)
        UNCERTAIN_MATCH  best >= uncertain_threshold (0.80) but confident conditions fail
        NO_MATCH         best < uncertain_threshold (0.80)

Stage 2 — Style (WikiArt classifier, fallback only)
    Same embedding → calibrated LinearSVC → predicted art style.
    Runs ONLY on NO_MATCH.

Single embedding guarantee
--------------------------
extract_embedding() is called exactly ONCE per predict() call.
The resulting vector is passed directly to both stages.

Usage
-----
    pipeline = PaintingPipeline()
    pipeline.load_armenian_index(embeddings, metadata)
    pipeline.load_style_classifier(clf, encoder)   # optional
    result = pipeline.predict("path/to/query.jpg")
"""

from __future__ import annotations

import logging
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
from embeddings import _embed_pil, _PIL_AUGMENT  # noqa: E402

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def preprocess_image(
    image_path: str,
    border_crop_pct: float = 0.03,
) -> Image.Image:
    """Load and normalise an image before embedding extraction.

    All inference paths must call this before passing an image to DINOv2.
    It handles real-world degradations that would otherwise harm match quality.

    Steps
    -----
    1. Safe open — forces full pixel decode to catch truncated files early.
    2. EXIF orientation — phones embed rotation metadata; this rotates pixels
       to match so DINOv2 always sees an upright image.
    3. RGB conversion — unifies RGBA, greyscale (L), CMYK, and palette modes.
    4. Border crop — removes scan edges, gallery matting, and black borders
       that appear when a painting is photographed on a dark background.

    Note: resize and normalise are intentionally left to _embed_pil's model
    transform so DINOv2 always receives input in exactly the format it expects.

    Args:
        image_path:      Path to the image file.
        border_crop_pct: Fraction of each edge to remove (default 3 %).
                         Set to 0 to disable.

    Returns:
        RGB PIL Image ready for _embed_pil().

    Raises:
        ValueError: if the file cannot be opened or decoded.
    """
    try:
        image = Image.open(image_path)
        image.load()   # force full decode — catches truncated / corrupt files
    except Exception as exc:
        raise ValueError(f"Cannot decode image {image_path!r}: {exc}") from exc

    # EXIF orientation — silently ignore if no EXIF data present
    try:
        image = ImageOps.exif_transpose(image)
    except Exception:
        pass

    # Unify colour mode
    if image.mode != "RGB":
        image = image.convert("RGB")

    # Border crop — removes ~3 % framing noise from each edge
    if border_crop_pct > 0:
        w, h = image.size
        dw, dh = max(1, int(w * border_crop_pct)), max(1, int(h * border_crop_pct))
        image = image.crop((dw, dh, w - dw, h - dh))

    return image


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Decision state constants — used in result["decision"]
CONFIDENT_MATCH = "CONFIDENT_MATCH"
UNCERTAIN_MATCH = "UNCERTAIN_MATCH"
NO_MATCH        = "NO_MATCH"


@dataclass
class PipelineConfig:
    """All tunable knobs for the inference pipeline in one place."""

    # Stage 1 — identity thresholds
    confident_threshold: float = 0.85
    """Min score for a CONFIDENT_MATCH (must also satisfy min_margin)."""

    uncertain_threshold: float = 0.80
    """Min score for an UNCERTAIN_MATCH (relaxed — margin not required)."""

    min_margin: float = 0.05
    """Min gap between best and second-best scores for CONFIDENT_MATCH.
    A small margin means another painting scored nearly as well, which
    indicates the match is not reliable even if the absolute score is high."""

    aggregation: str = "max"
    """How to combine per-view scores for each painting: 'max' or 'mean_top3'."""

    identity_top_k: int = 3
    """Number of runner-up candidates to include in the response."""

    # Stage 2 — style
    style_top_n: int = 5
    """Number of top styles to return in the unknown-painting response."""


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class PaintingPipeline:
    """Single entry-point for painting identification and style prediction.

    Load the two components independently, then call predict() for inference.

    Attributes:
        config: PipelineConfig controlling thresholds and output size.
    """

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()

        # Armenian identity index (populated by load_armenian_index)
        self._armenian_embeddings: np.ndarray | None = None
        self._armenian_metadata: list[dict] | None = None

        # Style classifier (populated by load_style_classifier)
        self._style_clf = None
        self._style_encoder = None

    # ------------------------------------------------------------------
    # Loaders
    # ------------------------------------------------------------------

    def load_armenian_index(
        self,
        embeddings: np.ndarray,
        metadata: list[dict],
    ) -> None:
        """Register the pre-built Armenian index from build_armenian_index().

        Args:
            embeddings: (N*aug, 768) array of per-view embeddings.
            metadata:   Parallel list of dicts; each must contain 'painting_id'.
        """
        self._armenian_embeddings = embeddings
        self._armenian_metadata = metadata
        n_paintings = len({m["painting_id"] for m in metadata})
        print(f"Identity index loaded: {n_paintings} paintings, "
              f"{len(embeddings)} total views.")

    def load_style_classifier(self, clf, encoder) -> None:
        """Register the pre-loaded style classifier from load_style_model().

        If not called, unknown paintings will lack style predictions.

        Args:
            clf:     CalibratedClassifierCV from style_model.load_style_model().
            encoder: LabelEncoder from the same training run.
        """
        self._style_clf = clf
        self._style_encoder = encoder
        print(f"Style classifier loaded: {len(encoder.classes_)} classes.")

    # ------------------------------------------------------------------
    # Core inference
    # ------------------------------------------------------------------

    def predict(self, image_path: str) -> dict:
        """Run the full two-stage pipeline on a single query image.

        The DINOv2 embedding is computed exactly once and reused across
        both stages. No preprocessing logic is duplicated.

        Decision states
        ---------------
        CONFIDENT_MATCH  best >= confident_threshold AND margin >= min_margin
                         → identity returned immediately, style skipped.
        UNCERTAIN_MATCH  best >= uncertain_threshold but confident check fails
                         → identity returned with a warning field populated.
        NO_MATCH         best < uncertain_threshold
                         → style classifier runs as fallback.

        Args:
            image_path: Absolute or relative path to the query image.

        Returns:
            {
                "decision":  "CONFIDENT_MATCH" | "UNCERTAIN_MATCH" | "NO_MATCH",
                "identity":  {title, painter, year, style, runner_up} | None,
                "style":     {predicted_style, confidence, top_styles}  | None,
                "scores":    {best, second_best, margin},
                "warning":   str | None,
            }
        """
        if self._armenian_embeddings is None:
            raise RuntimeError(
                "Armenian index not loaded. Call load_armenian_index() first."
            )

        # ── Preprocessing → single embedding extraction ────────────────────
        # preprocess_image handles EXIF, mode, and border noise.
        # _embed_pil applies the model transform (resize/crop/normalize) and
        # runs the DINOv2 forward pass.  No other code path bypasses this.
        pil_image = preprocess_image(image_path)
        query_emb = _embed_pil(pil_image)            # (768,) float32, L2-normalised

        # ── Stage 1: identity + margin decision ────────────────────────────
        id_result = self._run_identity(query_emb)
        decision  = id_result["decision"]
        scores    = id_result["scores"]

        identity_payload = None
        style_payload    = None
        warning          = id_result["warning"]

        if decision in (CONFIDENT_MATCH, UNCERTAIN_MATCH):
            best = id_result["best_match"]
            identity_payload = {
                "title":    best.get("title",   ""),
                "painter":  best.get("painter", ""),
                "year":     best.get("year",    ""),
                "style":    best.get("style",   ""),
                "runner_up": id_result["runner_up"],
            }

        # ── Stage 2: style fallback (NO_MATCH only) ─────────────────────────
        if decision == NO_MATCH:
            style_payload = self._run_style(query_emb)

        return {
            "decision": decision,
            "identity": identity_payload,
            "style":    style_payload,
            "scores":   scores,
            "warning":  warning,
        }

    # ------------------------------------------------------------------
    # Internal stages — package-private, not part of the public API
    # ------------------------------------------------------------------

    def _run_identity(self, query_emb: np.ndarray) -> dict:
        """Cosine similarity search, aggregation, margin computation, and decision.

        Decision rules
        --------------
        CONFIDENT_MATCH  best >= confident_threshold AND margin >= min_margin
        UNCERTAIN_MATCH  best >= uncertain_threshold  (but not CONFIDENT_MATCH)
        NO_MATCH         best <  uncertain_threshold

        The margin test guards against cases where one painting scores 0.87 but
        another scores 0.86 — a 0.01 gap is noise, not a reliable identification.

        Returns:
            {
                "decision":   CONFIDENT_MATCH | UNCERTAIN_MATCH | NO_MATCH,
                "best_match": dict | None,
                "runner_up":  list[dict],
                "scores":     {"best", "second_best", "margin"},
                "warning":    str | None,
            }
        """
        cfg = self.config

        # ── Similarity computation ───────────────────────────────────────────
        similarities = self._armenian_embeddings @ query_emb   # (N*aug,)

        painting_sims: dict[int, list[float]] = {}
        painting_meta: dict[int, dict] = {}

        for idx, sim in enumerate(similarities):
            pid = self._armenian_metadata[idx]["painting_id"]
            painting_sims.setdefault(pid, []).append(float(sim))
            if pid not in painting_meta:
                painting_meta[pid] = {
                    k: v for k, v in self._armenian_metadata[idx].items()
                    if k != "painting_id"
                }

        def _agg(sims: list[float]) -> float:
            if cfg.aggregation == "mean_top3":
                return float(np.mean(sorted(sims, reverse=True)[:3]))
            return max(sims)

        aggregated = {pid: _agg(sims) for pid, sims in painting_sims.items()}
        ranked = sorted(aggregated.items(), key=lambda x: x[1], reverse=True)

        # ── Scores & margin ─────────────────────────────────────────────────
        best_pid,  best_score  = ranked[0]
        second_pid, second_score = ranked[1] if len(ranked) > 1 else (None, 0.0)
        margin = best_score - second_score

        scores = {
            "best":        round(best_score,   4),
            "second_best": round(second_score, 4),
            "margin":      round(margin,        4),
        }

        # ── Debug logging ────────────────────────────────────────────────────
        logger.debug("Top-5 identity matches:")
        for pid, score in ranked[:5]:
            m = painting_meta[pid]
            logger.debug("  %.4f  %s — %s", score, m.get("painter", "?"), m.get("title", "?"))
        logger.debug("Margin: %.4f  (best=%.4f  second=%.4f)", margin, best_score, second_score)

        # ── Decision ─────────────────────────────────────────────────────────
        if best_score >= cfg.confident_threshold and margin >= cfg.min_margin:
            decision = CONFIDENT_MATCH
        elif best_score >= cfg.uncertain_threshold:
            decision = UNCERTAIN_MATCH
        else:
            decision = NO_MATCH

        logger.debug("Decision: %s", decision)

        # ── Warning for uncertain cases ──────────────────────────────────────
        warning: str | None = None
        if decision == UNCERTAIN_MATCH:
            if best_score >= cfg.confident_threshold:
                # Score is high but margin is too small — a near-duplicate painting scored closely
                warning = (
                    f"Score {best_score:.3f} meets the threshold but the margin "
                    f"({margin:.3f}) is below {cfg.min_margin}. "
                    "Another painting scored almost as well — verify manually."
                )
            else:
                # Score is in the uncertain band [uncertain_threshold, confident_threshold)
                warning = (
                    f"Low-confidence match (score={best_score:.3f}, "
                    f"threshold={cfg.confident_threshold}). "
                    "The painting may exist in the collection but the image quality "
                    "or angle is degraded."
                )

        # ── Runner-up list ───────────────────────────────────────────────────
        runner_up = []
        for pid, score in ranked[1: cfg.identity_top_k + 1]:
            entry = dict(painting_meta[pid])
            entry["confidence"] = round(score, 4)
            runner_up.append(entry)

        return {
            "decision":   decision,
            "best_match": painting_meta[best_pid] if decision != NO_MATCH else None,
            "runner_up":  runner_up,
            "scores":     scores,
            "warning":    warning,
        }

    def _run_style(self, query_emb: np.ndarray) -> dict:
        """Run the style classifier on a pre-computed embedding.

        Uses the embedding directly (no second extract_embedding call).

        Returns:
            {
                "predicted_style": str,
                "confidence":      float,
                "top_styles":      list[{"style": str, "confidence": float}],
            }
            or an empty dict if the style classifier is not loaded.
        """
        if self._style_clf is None:
            warnings.warn(
                "Style classifier not loaded — style prediction unavailable. "
                "Call load_style_classifier() after training style_model.py.",
                RuntimeWarning,
                stacklevel=3,
            )
            return {}

        proba = self._style_clf.predict_proba(
            query_emb.reshape(1, -1)
        )[0]                                        # (num_classes,)

        top_indices = np.argsort(proba)[::-1][: self.config.style_top_n]
        top_styles = [
            {
                "style":      self._style_encoder.classes_[i],
                "confidence": float(proba[i]),
            }
            for i in top_indices
        ]

        return {
            "predicted_style": top_styles[0]["style"],
            "confidence":      top_styles[0]["confidence"],
            "top_styles":      top_styles,
        }



# ---------------------------------------------------------------------------
# CLI / test block
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    # Enable DEBUG logging so _run_identity's top-5 and margin lines are visible
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(levelname)-8s %(name)s | %(message)s",
    )

    sys.path.insert(0, str(Path(__file__).parent))
    from dataset import load_armenian_dataset
    from embeddings import build_armenian_index
    from style_model import load_style_model, DEFAULT_CLF_PATH

    def _print_result(tag: str, result: dict) -> None:
        d = result["decision"]
        s = result["scores"]
        print(f"\n[{tag}] decision = {d}")
        print(f"  Scores   : best={s['best']:.4f}  "
              f"second={s['second_best']:.4f}  margin={s['margin']:.4f}")

        if result["identity"]:
            idt = result["identity"]
            print(f"  Painter  : {idt['painter']}")
            print(f"  Title    : {idt['title']}  ({idt['year']})")
            if idt["runner_up"]:
                print("  Runner-up:")
                for r in idt["runner_up"]:
                    print(f"    {r['confidence']:.4f}  {r['painter']} — {r['title']}")

        if result["style"]:
            sty = result["style"]
            print(f"  Style    : {sty.get('predicted_style', '?')}  "
                  f"(confidence={sty.get('confidence', 0):.3f})")
            for s in sty.get("top_styles", [])[:3]:
                print(f"    {s['confidence']:.3f}  {s['style']}")

        if result["warning"]:
            print(f"  WARNING  : {result['warning']}")

    # ── Build components ────────────────────────────────────────────────────
    print("=" * 60)
    print("Loading Armenian dataset + building index …")
    print("=" * 60)
    df = load_armenian_dataset()
    embeddings, metadata = build_armenian_index(df)

    pipeline = PaintingPipeline()   # uses default config: confident=0.85, margin=0.05
    pipeline.load_armenian_index(embeddings, metadata)

    if DEFAULT_CLF_PATH.exists():
        clf, encoder = load_style_model()
        pipeline.load_style_classifier(clf, encoder)
    else:
        print("Style classifier not found — NO_MATCH will lack style predictions.\n"
              "Run src/style_model.py to train it.\n")

    # ── Test A: exact image → CONFIDENT_MATCH ───────────────────────────────
    print("\n" + "=" * 60)
    print("Test A: Exact image from the collection  (expect CONFIDENT_MATCH)")
    print("=" * 60)
    query_path = metadata[0]["image_path"]
    print(f"  Query: {Path(query_path).name}")
    _print_result("A", pipeline.predict(query_path))

    # ── Test B: augmented version → should still match ───────────────────────
    print("\n" + "=" * 60)
    print("Test B: Augmented version of same image  (expect CONFIDENT or UNCERTAIN)")
    print("=" * 60)
    aug_pil = _PIL_AUGMENT(Image.open(query_path).convert("RGB"))
    tmp_aug = Path(query_path).parent / "_tmp_pipeline_aug.jpg"
    aug_pil.save(str(tmp_aug))
    _print_result("B", pipeline.predict(str(tmp_aug)))
    tmp_aug.unlink(missing_ok=True)

    # ── Test C: random noise → NO_MATCH → style fallback ────────────────────
    print("\n" + "=" * 60)
    print("Test C: Random noise image  (expect NO_MATCH)")
    print("=" * 60)
    rng = np.random.default_rng(42)
    noise_arr = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
    noise_pil = Image.fromarray(noise_arr, mode="RGB")
    tmp_noise = Path(query_path).parent / "_tmp_pipeline_noise.jpg"
    noise_pil.save(str(tmp_noise))
    _print_result("C", pipeline.predict(str(tmp_noise)))
    tmp_noise.unlink(missing_ok=True)
