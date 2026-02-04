# YOLO Object Detection on Databricks

This project demonstrates training a YOLO (You Only Look Once) object detection model on Databricks with MLflow integration, model registration in Unity Catalog, and scalable batch inference using Spark.

## Overview

The project provides an end-to-end example of:
- **Data Preparation**: Validating dataset structure and creating necessary Unity Catalog resources
- **Model Training**: Training YOLOv8 models with MLflow experiment tracking
- **Model Registration**: Registering trained models to Unity Catalog for governance and versioning
- **Batch Inference**: Scalable inference using `applyInPandas` to process images in parallel

## Project Structure

```
yolo_db/
├── databricks.yml              # Databricks Asset Bundle configuration
├── resources/
│   └── yolo_detection_job.yml  # Job definition for orchestrated workflow
├── src/
│   └── yolo_detection/
│       ├── 01_data_prep.py     # Dataset validation and setup
│       ├── 02_train_model.py   # YOLO training with MLflow
│       └── 03_batch_inference.py # Batch inference at scale
└── tests/                      # Unit tests
```

## Dataset Structure

The training dataset should follow the standard YOLO format and be stored in a Unity Catalog volume:

```
/Volumes/<catalog>/<schema>/datasets/<dataset_name>/
├── data.yaml           # Dataset configuration
├── train/
│   ├── images/         # Training images
│   └── labels/         # Training labels (YOLO format)
├── valid/
│   ├── images/         # Validation images
│   └── labels/         # Validation labels
└── test/
    ├── images/         # Test images
    └── labels/         # Test labels
```

## Configuration

### Bundle Variables

The project uses Databricks Asset Bundle variables for configuration. Set these in `databricks.yml` or override at deployment:

| Variable | Description | Example |
|----------|-------------|---------|
| `catalog` | Unity Catalog name | `main` |
| `schema` | Schema name | `object_detection` |
| `dataset_name` | Name of the dataset folder | `utility-pole` |
| `model_name` | Name for the registered model | `yolov8_detector` |

### Compute Requirements

- **Data Prep**: Standard compute (no GPU required)
- **Training**: GPU cluster (e.g., NVIDIA A100, T4, or V100)
- **Batch Inference**: GPU cluster for optimal performance

## Getting Started

### Prerequisites

1. Databricks workspace with Unity Catalog enabled
2. Databricks CLI installed and configured
3. Access to GPU-enabled compute (for training and inference)

### Local Development

Install dependencies using UV:

```bash
uv sync --dev
```

### Deployment

1. **Configure authentication**:
   ```bash
   databricks configure
   ```

2. **Deploy to development**:
   ```bash
   databricks bundle deploy --target dev
   ```

3. **Run the job**:
   ```bash
   databricks bundle run yolo_detection_job --target dev
   ```

4. **Deploy to production**:
   ```bash
   databricks bundle deploy --target prod
   ```

## Workflow

The job executes three tasks in sequence:

1. **Data Preparation** (`01_data_prep.py`)
   - Validates dataset exists and has correct structure
   - Creates prediction output volume if needed
   - Logs dataset statistics

2. **Model Training** (`02_train_model.py`)
   - Loads YOLOv8 base model
   - Trains on the specified dataset
   - Logs metrics and artifacts to MLflow
   - Registers model to Unity Catalog

3. **Batch Inference** (`03_batch_inference.py`)
   - Loads the registered model
   - Processes test images in parallel using Spark
   - Writes predictions to output volume

## MLflow Integration

Training runs are automatically logged to MLflow with:
- Hyperparameters and training configuration
- Training metrics (loss, mAP, precision, recall)
- Model artifacts (weights, configuration)
- Model signature for inference

## Testing

Run tests locally:

```bash
uv run pytest
```

## Future Enhancements

- Migration to serverless GPU compute (when available)
- Real-time inference endpoint deployment
- Automated retraining pipelines
- Model monitoring and drift detection
