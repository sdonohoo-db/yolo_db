# Databricks notebook source
# MAGIC %md
# MAGIC # Data Preparation for YOLO Object Detection
# MAGIC 
# MAGIC This notebook validates the dataset structure and prepares Unity Catalog resources
# MAGIC for YOLO model training and inference.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration

# COMMAND ----------

# Set up widgets for parameterization
dbutils.widgets.text("catalog", "main", "Unity Catalog")
dbutils.widgets.text("schema", "object_detection", "Schema")
dbutils.widgets.text("dataset_name", "utility-pole", "Dataset Name")

# Get parameter values
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
dataset_name = dbutils.widgets.get("dataset_name")

# Construct paths
dataset_path = f"/Volumes/{catalog}/{schema}/datasets/{dataset_name}"
predictions_path = f"/Volumes/{catalog}/{schema}/predictions"

print(f"Catalog: {catalog}")
print(f"Schema: {schema}")
print(f"Dataset path: {dataset_path}")
print(f"Predictions path: {predictions_path}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Validate Dataset Structure

# COMMAND ----------

import os

def validate_dataset_structure(dataset_path: str) -> dict:
    """
    Validate that the dataset follows the expected YOLO format.
    
    Expected structure:
    dataset_path/
    ├── data.yaml
    ├── train/
    │   ├── images/
    │   └── labels/
    ├── valid/
    │   ├── images/
    │   └── labels/
    └── test/
        ├── images/
        └── labels/
    
    Returns a dict with validation results and statistics.
    """
    results = {
        "valid": True,
        "errors": [],
        "warnings": [],
        "stats": {}
    }
    
    # Check if dataset path exists
    if not os.path.exists(dataset_path):
        results["valid"] = False
        results["errors"].append(f"Dataset path does not exist: {dataset_path}")
        return results
    
    # Check for data.yaml
    data_yaml_path = os.path.join(dataset_path, "data.yaml")
    if not os.path.exists(data_yaml_path):
        results["valid"] = False
        results["errors"].append(f"Missing data.yaml at: {data_yaml_path}")
    
    # Check for required directories
    required_dirs = ["train", "valid"]
    optional_dirs = ["test"]
    
    for dir_name in required_dirs:
        dir_path = os.path.join(dataset_path, dir_name)
        if not os.path.exists(dir_path):
            results["valid"] = False
            results["errors"].append(f"Missing required directory: {dir_name}")
        else:
            # Check for images and labels subdirectories
            images_path = os.path.join(dir_path, "images")
            labels_path = os.path.join(dir_path, "labels")
            
            if not os.path.exists(images_path):
                results["valid"] = False
                results["errors"].append(f"Missing images directory in {dir_name}")
            else:
                # Count images
                image_count = len([f for f in os.listdir(images_path) 
                                   if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
                results["stats"][f"{dir_name}_images"] = image_count
            
            if not os.path.exists(labels_path):
                results["valid"] = False
                results["errors"].append(f"Missing labels directory in {dir_name}")
            else:
                # Count labels
                label_count = len([f for f in os.listdir(labels_path) 
                                   if f.lower().endswith('.txt')])
                results["stats"][f"{dir_name}_labels"] = label_count
    
    # Check optional directories
    for dir_name in optional_dirs:
        dir_path = os.path.join(dataset_path, dir_name)
        if os.path.exists(dir_path):
            images_path = os.path.join(dir_path, "images")
            labels_path = os.path.join(dir_path, "labels")
            
            if os.path.exists(images_path):
                image_count = len([f for f in os.listdir(images_path) 
                                   if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
                results["stats"][f"{dir_name}_images"] = image_count
            
            if os.path.exists(labels_path):
                label_count = len([f for f in os.listdir(labels_path) 
                                   if f.lower().endswith('.txt')])
                results["stats"][f"{dir_name}_labels"] = label_count
        else:
            results["warnings"].append(f"Optional directory not found: {dir_name}")
    
    return results

# COMMAND ----------

# Run validation
validation_results = validate_dataset_structure(dataset_path)

print("=" * 60)
print("DATASET VALIDATION RESULTS")
print("=" * 60)

if validation_results["valid"]:
    print("✅ Dataset structure is valid!")
else:
    print("❌ Dataset validation failed!")
    for error in validation_results["errors"]:
        print(f"  ERROR: {error}")

if validation_results["warnings"]:
    print("\nWarnings:")
    for warning in validation_results["warnings"]:
        print(f"  ⚠️  {warning}")

print("\nDataset Statistics:")
for key, value in validation_results["stats"].items():
    print(f"  {key}: {value}")

# Fail the notebook if validation fails
if not validation_results["valid"]:
    raise ValueError("Dataset validation failed. Please check the errors above.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create Predictions Volume (if needed)

# COMMAND ----------

# Create predictions volume if it doesn't exist
predictions_volume_path = f"/Volumes/{catalog}/{schema}/predictions"

if not os.path.exists(predictions_volume_path):
    print(f"Creating predictions volume...")
    spark.sql(f"""
        CREATE VOLUME IF NOT EXISTS {catalog}.{schema}.predictions
    """)
    print(f"✅ Created predictions volume at: {predictions_volume_path}")
else:
    print(f"✅ Predictions volume already exists at: {predictions_volume_path}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create Training Runs Directory

# COMMAND ----------

# Create training runs directory in the dataset volume
training_runs_path = os.path.join(dataset_path, "training_runs")

if not os.path.exists(training_runs_path):
    os.makedirs(training_runs_path, exist_ok=True)
    print(f"✅ Created training runs directory at: {training_runs_path}")
else:
    print(f"✅ Training runs directory already exists at: {training_runs_path}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary

# COMMAND ----------

# Store values for downstream tasks using task values
dbutils.jobs.taskValues.set(key="dataset_path", value=dataset_path)
dbutils.jobs.taskValues.set(key="predictions_path", value=predictions_path)
dbutils.jobs.taskValues.set(key="training_runs_path", value=training_runs_path)

print("=" * 60)
print("DATA PREPARATION COMPLETE")
print("=" * 60)
print(f"Dataset path: {dataset_path}")
print(f"Predictions path: {predictions_path}")
print(f"Training runs path: {training_runs_path}")
print(f"Train images: {validation_results['stats'].get('train_images', 'N/A')}")
print(f"Valid images: {validation_results['stats'].get('valid_images', 'N/A')}")
print(f"Test images: {validation_results['stats'].get('test_images', 'N/A')}")
