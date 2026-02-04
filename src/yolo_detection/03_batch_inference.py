# Databricks notebook source
# MAGIC %md
# MAGIC # Batch Inference with YOLO Model
# MAGIC 
# MAGIC This notebook performs scalable batch inference using the trained YOLO model
# MAGIC registered in Unity Catalog. It uses `applyInPandas` to distribute inference
# MAGIC across Spark workers.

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
dbutils.widgets.text("model_alias", "Production", "Model Alias")
dbutils.widgets.text("num_workers", "3", "Number of Workers")
dbutils.widgets.text("image_limit", "100", "Image Limit (0 for all)")

# Get parameter values
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
dataset_name = dbutils.widgets.get("dataset_name")
model_name = dbutils.widgets.get("model_name")
model_alias = dbutils.widgets.get("model_alias")
num_workers = int(dbutils.widgets.get("num_workers"))
image_limit = int(dbutils.widgets.get("image_limit"))

# Construct paths
dataset_path = f"/Volumes/{catalog}/{schema}/datasets/{dataset_name}"
predictions_path = f"/Volumes/{catalog}/{schema}/predictions"
test_images_path = f"{dataset_path}/test/images"
uc_model_name = f"{catalog}.{schema}.{model_name}"

print(f"Model: {uc_model_name}@{model_alias}")
print(f"Test images: {test_images_path}")
print(f"Predictions output: {predictions_path}")
print(f"Workers: {num_workers}")
print(f"Image limit: {image_limit if image_limit > 0 else 'All'}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load Test Images

# COMMAND ----------

# Get list of test images from the volume
limit_clause = f"LIMIT {image_limit}" if image_limit > 0 else ""

images_df = spark.sql(f"""
    SELECT path as imagePath, name, size, modification_time
    FROM LIST '{test_images_path}'
    WHERE name LIKE '%.jpg' OR name LIKE '%.jpeg' OR name LIKE '%.png'
    {limit_clause}
""")

image_count = images_df.count()
print(f"Found {image_count} images for inference")

display(images_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Define Batch Inference UDF

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, BooleanType, DoubleType, ArrayType
import pandas as pd

# Define output schema for the UDF
inference_schema = StructType([
    StructField("filename", StringType(), False),
    StructField("success", BooleanType(), False),
    StructField("num_detections", IntegerType(), True),
    StructField("error_message", StringType(), True)
])


def predict_on_images_batch(df: pd.DataFrame) -> pd.DataFrame:
    """
    Process a batch of images and run YOLO inference.
    
    This function is designed to be used with applyInPandas for distributed processing.
    It loads the model once per partition and processes all images in that partition.
    
    Args:
        df: DataFrame with 'imagePath' column containing paths to images
        
    Returns:
        DataFrame with inference results for each image
    """
    import cv2
    import mlflow
    import os
    
    # These will be broadcast to workers
    model_uri = f"models:/{uc_model_name}@{model_alias}"
    output_path = predictions_path
    
    results = {
        'filename': [],
        'success': [],
        'num_detections': [],
        'error_message': []
    }
    
    # Load model once for this partition
    try:
        pyfunc_model = mlflow.pyfunc.load_model(model_uri)
        # Get the underlying YOLO model from the wrapper
        model = pyfunc_model.unwrap_python_model().model
    except Exception as e:
        # If model loading fails, mark all images as failed
        for _, row in df.iterrows():
            results['filename'].append(os.path.basename(row['imagePath']))
            results['success'].append(False)
            results['num_detections'].append(None)
            results['error_message'].append(f"Model loading failed: {str(e)}")
        return pd.DataFrame(results)
    
    # Process each image in the batch
    for _, row in df.iterrows():
        image_path = row['imagePath']
        image_filename = os.path.basename(image_path)
        
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not read image: {image_path}")
            
            # Run inference
            model_results = model.predict(image)
            
            # Write predictions to file
            prediction_file = os.path.join(output_path, f"{os.path.splitext(image_filename)[0]}.txt")
            num_detections = 0
            
            with open(prediction_file, "w") as f:
                for result in model_results:
                    boxes = result.boxes
                    for box in boxes:
                        cls = int(box.cls)
                        conf = box.conf.item()
                        xyxy = box.xyxy.tolist()[0]
                        
                        # Write in YOLO format: class_name confidence x1 y1 x2 y2
                        f.write(f"{model.names[cls]} {conf:.4f} {xyxy[0]:.2f} {xyxy[1]:.2f} {xyxy[2]:.2f} {xyxy[3]:.2f}\n")
                        num_detections += 1
            
            results['filename'].append(image_filename)
            results['success'].append(True)
            results['num_detections'].append(num_detections)
            results['error_message'].append(None)
            
        except Exception as e:
            results['filename'].append(image_filename)
            results['success'].append(False)
            results['num_detections'].append(None)
            results['error_message'].append(str(e))
    
    return pd.DataFrame(results)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run Distributed Inference

# COMMAND ----------

# Add batch column for partitioning
images_with_batch = images_df.withColumn(
    "batch", 
    F.floor(F.rand(seed=42) * num_workers)
)

# Repartition by batch for optimal distribution
images_repartitioned = images_with_batch.repartition(num_workers, "batch").cache()

# Verify partitioning
actual_partitions = images_repartitioned.rdd.getNumPartitions()
print(f"Data partitioned into {actual_partitions} partitions")

# COMMAND ----------

# Run batch inference using applyInPandas
print("Starting batch inference...")

inference_results = (
    images_repartitioned
    .groupby("batch")
    .applyInPandas(predict_on_images_batch, schema=inference_schema)
)

# Cache results for multiple operations
inference_results.cache()

# Show results
display(inference_results)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Inference Summary

# COMMAND ----------

# Calculate summary statistics
summary = inference_results.agg(
    F.count("*").alias("total_images"),
    F.sum(F.when(F.col("success") == True, 1).otherwise(0)).alias("successful"),
    F.sum(F.when(F.col("success") == False, 1).otherwise(0)).alias("failed"),
    F.sum("num_detections").alias("total_detections"),
    F.avg("num_detections").alias("avg_detections_per_image")
).collect()[0]

print("=" * 60)
print("BATCH INFERENCE SUMMARY")
print("=" * 60)
print(f"Total images processed: {summary['total_images']}")
print(f"Successful: {summary['successful']}")
print(f"Failed: {summary['failed']}")
print(f"Total detections: {summary['total_detections']}")
print(f"Avg detections per image: {summary['avg_detections_per_image']:.2f}")
print(f"Predictions saved to: {predictions_path}")

# COMMAND ----------

# Show any errors
errors = inference_results.filter(F.col("success") == False)
error_count = errors.count()

if error_count > 0:
    print(f"\n⚠️ {error_count} images failed during inference:")
    display(errors.select("filename", "error_message"))
else:
    print("\n✅ All images processed successfully!")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Store Results

# COMMAND ----------

# Store summary values for job reporting
dbutils.jobs.taskValues.set(key="total_images", value=int(summary['total_images']))
dbutils.jobs.taskValues.set(key="successful_images", value=int(summary['successful']))
dbutils.jobs.taskValues.set(key="failed_images", value=int(summary['failed']))
dbutils.jobs.taskValues.set(key="total_detections", value=int(summary['total_detections'] or 0))

print("Batch inference complete!")
