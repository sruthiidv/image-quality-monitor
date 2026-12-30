# Architecture

```text
Browser (React/TypeScript)
  -> FastAPI upload/history/detail/health
     -> image validation and RGB decode
     -> quality Random Forest: native 512-pixel patches, five scores
     -> defect classifier: all 224-pixel patches -> frozen ResNet-18 features
        -> logistic regression patch scores -> max image score and heatmap
     -> product score and label -> SQLite completed-analysis record
```

## Runtime

The backend accepts JPEG, PNG, and WebP subject to configured byte/pixel limits. Each valid image runs both required models. If either model fails, return a structured error and save nothing; health is unready when model artifacts or database are missing. Upload bytes are not saved by default. The SQLite record contains result JSON, including the compact PNG data URL heatmap, and metadata needed for history/detail. The frontend shows upload preview, quality score, issues, defect status/score/heatmap, and paginated history.

The quality extractor and image aggregation are shared between training and inference. It uses native-resolution 512-pixel crops with 256-pixel stride and at most 64 spread samples. For blur, noise, and severe degradation, aggregate the top 10% patch scores; average exposure scores. Global exposure measurements use the full image. The defect extractor uses every 224-pixel patch with 224-pixel stride, including edge positions. Its image score is the maximum patch score; the heatmap averages overlapping patch scores over image coordinates. On huge inputs, whole-image scanning can take substantial CPU time.

The defect runtime constructs torchvision ResNet-18 with `weights=None`, verifies and loads a local pretrained weights file, freezes its parameters, removes its classification head, and extracts CPU-only 512-dimensional features. A small logistic regression classifier predicts patch defect scores. There is no inference-time network access or category gate. Output status is `detected` or `not_detected`, with confidence score and heatmap. The score is not calibrated probability; the heatmap localizes patch evidence rather than exact defect boundaries.

## Data flow and model lifecycle

The quality model fits on all 900 public DIV2K HR originals, split by photo 700/100/100 before synthetic quality damage. Some originals may already contain quality problems, making clean labels noisy. Its eight damage versions provide five binary outputs; severe degradation includes heavy compression and missing/scrambled blocks. The defect classifier fits on VisA normal and defective images, with masked defective patches balanced against good patches. Split both VisA labels approximately 60/20/20 per category before fitting and keep near-identical item views together. Choose quality thresholds on DIV2K validation and the defect threshold on VisA validation. The pretrained ResNet-18 weights come from official torchvision `IMAGENET1K_V1`; the verified file remains beside the defect classifier artifact.

Evaluate the frozen quality model on DIV2K test originals and the frozen defect model on held-out VisA test images once. Run a separate final evaluation on 30-50 frozen-label phone photos. Phone images never influence training or thresholds. Report per-output quality metrics, overall and per-category VisA defect metrics, false alarms, and failure examples. State that defect detection learned from 12 VisA object types and may be unreliable elsewhere. Keep all dataset images, private paths, and large artifacts outside Git.

## API and persistence

See [API contract](03-api-contract.md). `POST /api/v1/analyses` returns the completed result with ID and timestamp; `GET /api/v1/analyses` provides paginated history; `GET /api/v1/analyses/{id}` retrieves a result; `GET /api/v1/health` reports readiness. A detected defect lowers the score by 20 and sets `POTENTIALLY_DEFECTIVE`; otherwise quality thresholds determine `DEGRADED` or `ACCEPTABLE`. The score is a product summary, not a scientific quality scale.
