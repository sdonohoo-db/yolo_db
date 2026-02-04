# Databricks notebook source
# MAGIC %md
# MAGIC # YOLO Model Training
# MAGIC 
# MAGIC This notebook trains a YOLOv8 object detection model using the Ultralytics library,
# MAGIC logs metrics and artifacts to MLflow, and registers the model to Unity Catalog.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Install Dependencies

# COMMAND ----------

# MAGIC %pip install ultralytics==8.2.74 opencv-python
# MAGIC %restart_python

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration

# COMMAND ----------

import os

# Set up widgets for parameterization
dbutils.widgets.text("catalog", "main", "Unity Catalog")
dbutils.widgets.text("schema", "object_detection", "Schema")
dbutils.widgets.text("dataset_name", "utility-pole", "Dataset Name")
dbutils.widgets.text("model_name", "yolov8_detector", "Model Name")
dbutils.widgets.text("epochs", "50", "Training Epochs")
dbutils.widgets.text("batch_size", "8", "Batch Size")
dbutils.widgets.text("base_model", "yolov8l.pt", "Base Model")

# Get parameter values
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
dataset_name = dbutils.widgets.get("dataset_name")
model_name = dbutils.widgets.get("model_name")
epochs = int(dbutils.widgets.get("epochs"))
batch_size = int(dbutils.widgets.get("batch_size"))
base_model = dbutils.widgets.get("base_model")

# Construct paths
dataset_path = f"/Volumes/{catalog}/{schema}/datasets/{dataset_name}"
uc_model_name = f"{catalog}.{schema}.{model_name}"

print(f"Unity Catalog Model: {uc_model_name}")
print(f"Dataset path: {dataset_path}")
print(f"Epochs: {epochs}")
print(f"Batch size: {batch_size}")
print(f"Base model: {base_model}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Set Up Environment

# COMMAND ----------

# Configure CUDA settings
os.environ["CUDA_LAUNCH_BLOCKING"] = "0"
os.environ["OMP_NUM_THREADS"] = "16"

# Set up training directory
training_runs_path = os.path.join(dataset_path, "training_runs")
os.makedirs(training_runs_path, exist_ok=True)
os.chdir(training_runs_path)

print(f"Working directory: {os.getcwd()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configure MLflow and Ultralytics

# COMMAND ----------

from ultralytics import YOLO, settings
import mlflow
from mlflow.types.schema import Schema, ColSpec
from mlflow.models.signature import ModelSignature

# Enable MLflow autologging
mlflow.autolog()

# Configure Ultralytics integrations
settings.update({
    'mlflow': True,
    'clearml': False,
    'comet': False,
    'dvc': False,
    'hub': False,
    'neptune': False,
    'raytune': True,
    'tensorboard': False,
    'wandb': False
})

print("MLflow and Ultralytics configured")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Define Model Wrapper for MLflow

# COMMAND ----------

# Define expected input and output schema of the model for inference
input_schema = Schema([
    ColSpec("string", "image_source"),
])
output_schema = Schema([
    ColSpec("string", "class_name"),
    ColSpec("integer", "class_num"),
    ColSpec("double", "confidence")
])

signature = ModelSignature(inputs=input_schema, outputs=output_schema)


class YOLOModelWrapper(mlflow.pyfunc.PythonModel):
    """
    MLflow PythonModel wrapper for YOLO models.
    
    YOLO models are not a built-in flavor of MLflow, so we wrap them
    in a Python class and register as a pyfunc.
    """
    
    def __init__(self, model_path):
        self.model_path = model_path
    
    def load_context(self, context):
        from ultralytics import YOLO
        self.model = YOLO(context.artifacts['best_weights'])
    
    def predict(self, context, model_input):
        """
        Run inference on input images.
        
        Args:
            model_input: DataFrame with 'image_source' column containing paths to images
            
        Returns:
            DataFrame with predictions (class_name, class_num, confidence)
        """
        import pandas as pd
        
        results = []
        for _, row in model_input.iterrows():
            image_path = row['image_source']
            predictions = self.model.predict(image_path)
            
            for pred in predictions:
                boxes = pred.boxes
                for box in boxes:
                    results.append({
                        'class_name': self.model.names[int(box.cls)],
                        'class_num': int(box.cls),
                        'confidence': float(box.conf)
                    })
        
        return pd.DataFrame(results)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Train the Model

# COMMAND ----------

# Load base model
model = YOLO(base_model)

print(f"Loaded base model: {base_model}")
print(f"Starting training with {epochs} epochs...")

# COMMAND ----------

# Train the model with MLflow tracking
with mlflow.start_run(run_name=f"{model_name}_training") as run:
    
    # Train the model
    model.train(
        batch=batch_size,
        device=[0],  # Use first GPU
        data=f"{dataset_path}/data.yaml",
        epochs=epochs,
        project=training_runs_path,
        exist_ok=True,
        # Data augmentation parameters
        fliplr=0.5,
        flipud=0.5,
        perspective=0.001,
        degrees=0.45
    )
    
    # Log additional parameters
    mlflow.log_params(vars(model.trainer.model.args))
    
    # Create model wrapper
    yolo_wrapper = YOLOModelWrapper(model.trainer.best)
    
    # Log and register the model to Unity Catalog
    mlflow.pyfunc.log_model(
        artifact_path="model",
        artifacts={
            'model_path': str(model.trainer.save_dir),
            'best_weights': str(model.trainer.best)
        },
        python_model=yolo_wrapper,
        signature=signature,
        registered_model_name=uc_model_name
    )
    
    run_id = run.info.run_id
    print(f"Training complete! MLflow run ID: {run_id}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Set Model Alias

# COMMAND ----------

from mlflow import MlflowClient

client = MlflowClient()

# Get the latest version of the model
latest_version = client.search_model_versions(f"name='{uc_model_name}'")[0].version

# Set alias to "Production" for the latest version
# Note: In practice, you would validate the model before promoting to production
client.set_registered_model_alias(uc_model_name, "Production", latest_version)

print(f"✅ Model registered: {uc_model_name}")
print(f"✅ Version {latest_version} aliased as 'Production'")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary

# COMMAND ----------

# Store values for downstream tasks
dbutils.jobs.taskValues.set(key="uc_model_name", value=uc_model_name)
dbutils.jobs.taskValues.set(key="model_version", value=latest_version)
dbutils.jobs.taskValues.set(key="mlflow_run_id", value=run_id)

print("=" * 60)
print("MODEL TRAINING COMPLETE")
print("=" * 60)
print(f"Model: {uc_model_name}")
print(f"Version: {latest_version}")
print(f"MLflow Run ID: {run_id}")
print(f"Training artifacts: {model.trainer.save_dir}")
