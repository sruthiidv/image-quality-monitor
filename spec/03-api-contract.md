# Image Quality Monitor — API Contract

Base path: `/api/v1`  
All JSON timestamps are UTC ISO-8601. Image upload uses `multipart/form-data`.

## `POST /api/v1/analyses`

Form field: `file` (one image). Maximum request size is configurable; default target is 10 MiB. Accepted formats: JPEG, PNG, and WebP, subject to successful decoding.

Example success response (`201 Created`):

```json
{
  "id": "9d2c5db4-2ce3-443e-a6d3-7cf16336fb38",
  "created_at": "2026-12-30T08:00:00Z",
  "quality_score": 82,
  "quality_label": "DEGRADED",
  "issues": [
    {"type": "noise", "severity": "low", "confidence": 0.71}
  ],
  "image_stats": {
    "width": 1280,
    "height": 720,
    "brightness_mean": 0.53,
    "sharpness_laplacian_variance": 142.8
  },
  "defect": {"status": "not_detected", "type": null, "confidence": 0.12},
  "model_version": "quality-rf-1"
}
```

The response is intentionally close to the assessment’s sample. The additional ID, timestamp, dimensions, model version, and defect status support history, reproducibility, and clear capability reporting. Keep image statistics limited to values shown in the UI or useful for explanation.

### Response field rules

- `quality_score`: integer or one-decimal number in `[0, 100]`.
- `quality_label`: `ACCEPTABLE`, `DEGRADED`, or `POTENTIALLY_DEFECTIVE`.
- `issues`: zero or more quality issues. `type` is `blur`, `noise`, `underexposure`, or `overexposure`; `severity` is `low`, `medium`, or `high`; `confidence` is in `[0,1]`.
- `defect.status`: `detected`, `not_detected`, or `not_evaluated`. The submitted app must have a trained or fitted, held-out-evaluated scoped detector available. Use `not_evaluated` only when a particular image cannot be assessed within its documented scope; never use it as a substitute for an unavailable required model. `defect.confidence` is a model score unless calibration is demonstrated.
- `image_stats`: finite JSON numbers only; omit unavailable metrics rather than returning NaN/Infinity.

## `GET /api/v1/analyses`

Query parameters: `limit` (default 20, max 100), `offset` (default 0). Returns newest first.

```json
{
  "items": [
    {"id": "9d2c5db4-2ce3-443e-a6d3-7cf16336fb38", "created_at": "2026-12-30T08:00:00Z", "quality_score": 82, "quality_label": "DEGRADED", "original_filename": "sample.png"}
  ],
  "limit": 20,
  "offset": 0,
  "total": 1
}
```

## `GET /api/v1/analyses/{analysis_id}`

Returns the same detail schema as `POST`; return `404` when the UUID is not present.

## `GET /api/v1/health`

```json
{"status": "ok", "model_ready": true, "model_version": "quality-rf-1", "defect_model_ready": true, "defect_model_version": "scoped-defect-1", "database_ready": true}
```

Return `503 Service Unavailable` if either required model or database initialization failed. Do not report ready if quality or scoped defect inference cannot run.

## Error schema

```json
{"error": {"code": "image_decode_failed", "message": "The uploaded file could not be decoded as a supported image."}}
```

| HTTP | Example code | Meaning |
|---:|---|---|
| 400 | `empty_upload`, `unsupported_image`, `image_decode_failed` | Upload is empty, unsupported, or unreadable. |
| 413 | `file_too_large`, `image_dimensions_too_large` | Configured byte/pixel limit exceeded. |
| 404 | `analysis_not_found` | Requested saved record does not exist. |
| 422 | `invalid_request` | Request fields are invalid. |
| 500 | `analysis_failed` | Unexpected processing failure; do not expose stack trace. |
| 503 | `model_not_ready` | Either required local model is unavailable. |

## API behavior

- Never return a fabricated quality result for an invalid upload.
- Only save successful completed analyses in the first version.
- Sanitize filename for display and do not use it as a filesystem path.
- Keep generated OpenAPI docs enabled for local development.
