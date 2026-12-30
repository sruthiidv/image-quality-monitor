# Image Quality Monitor — Repository Structure

Repository name: `image-quality-monitor`

```text
image-quality-monitor/
├── README.md
├── SPEC.md                         # SDD entry point and links to these docs
├── docker-compose.yml
├── .env.example
├── .gitignore
├── docs/
│   ├── product-spec.md
│   ├── architecture.md
│   ├── api-contract.md
│   ├── data-and-model.md
├── backend/
│   ├── pyproject.toml
│   ├── Dockerfile
│   ├── app/
│   │   ├── main.py                 # FastAPI app and startup/lifespan
│   │   ├── api/
│   │   │   ├── routes_health.py
│   │   │   └── routes_analyses.py
│   │   ├── schemas/                # Pydantic request/response schemas
│   │   ├── services/
│   │   │   ├── image_validation.py
│   │   │   ├── analysis_service.py
│   │   │   ├── score_service.py
│   │   │   └── defect_service.py
│   │   ├── ml/
│   │   │   ├── features.py         # Shared train/inference feature extractor
│   │   │   ├── quality_model.py    # Model loading and prediction adapter
│   │   │   ├── defect_model.py     # Separate defect detector adapter
│   │   │   └── artifacts/          # Local artifacts; ignored by Git
│   │   ├── db/
│   │   │   ├── database.py
│   │   │   ├── models.py
│   │   │   └── repository.py
│   │   └── config.py
│   └── scripts/
│       └── seed_demo_data.py        # Optional small local demo records
├── frontend/
│   ├── package.json
│   ├── vite.config.ts
│   ├── Dockerfile
│   └── src/
│       ├── api/client.ts
│       ├── types/analysis.ts
│       ├── components/
│       │   ├── ImageUploader.tsx
│       │   ├── AnalysisResult.tsx
│       │   ├── IssueList.tsx
│       │   └── AnalysisHistory.tsx
│       ├── pages/HomePage.tsx
│       └── main.tsx
├── ml/
│   ├── README.md
│   ├── requirements.txt            # Or use backend extras consistently
│   ├── configs/quality-model.yaml
│   ├── data/                       # Downloaded data; ignored by Git
│   ├── manifests/
│   │   ├── dataset_manifest.csv
│   │   └── split_manifest.csv
│   ├── scripts/
│   │   ├── inspect_kadid.py
│   │   ├── build_manifest.py
│   │   ├── extract_features.py
│   │   ├── train_quality_model.py
│   │   └── evaluate_quality_model.py
│   ├── reports/                    # Metrics and figures committed if small
│   └── artifacts/                  # Serialized model; ignored unless tiny
└── sample-images/
    ├── README.md
    └── ...                         # Small, permitted examples only
```

## Structure rules

- Keep training scripts and runtime inference code in separate modules, but import the exact same feature extractor from both.
- Keep dataset files, user uploads, SQLite database, and large model binaries out of Git.
- Commit a compact split manifest and metrics report, not the full dataset.
- API routes should call services; routes should not contain image-processing or database logic.
- Frontend API types should mirror `docs/api-contract.md`.
- If time is tight, combine small modules rather than create empty abstractions; preserve the boundaries for validation, ML, persistence, and API.
