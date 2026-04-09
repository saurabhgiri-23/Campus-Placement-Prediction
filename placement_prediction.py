1.
# Start Spark session if not already started
from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("Campus Placement Prediction").getOrCreate()

# Load the dataset from your Desktop
df = spark.read.csv(
    "C:/Users/Acer/Desktop/Placement_Data_Full_Class.csv",  # Use forward slashes
    header=True,
    inferSchema=True
)

# Preview first 5 rows
print("First 5 rows of the dataset:")
df.show(5)

# Check data types
print("Schema of the dataset:")
df.printSchema()

2.
 numeric_cols = ['ssc_p', 'hsc_p', 'degree_p', 'etest_p', 'mba_p']
>>> for col_name in numeric_cols:
...                          mean_val = df.selectExpr(f"avg({col_name}) as avg").collect()[0]['avg']
...                          df = df.na.fill({col_name: mean_val})
...
>>> df.select([col(c).isNull().alias(c+"_isNull") for c in numeric_cols]).show(5)


3.
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml import Pipeline

# List of categorical columns to encode
categorical_cols = ['gender', 'ssc_b', 'hsc_b', 'hsc_s', 'degree_t', 'workex', 'specialisation', 'status']

# Create StringIndexer for each categorical column
indexers = [StringIndexer(inputCol=col, outputCol=col+"_index", handleInvalid='keep') for col in categorical_cols]

# Create a pipeline to apply all indexers
pipeline = Pipeline(stages=indexers)
df = pipeline.fit(df).transform(df)

# Assemble features vector
# Exclude 'status' from features because it is the label
feature_cols = [c+"_index" for c in categorical_cols if c != "status"] + numeric_cols
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
df = assembler.transform(df)

# Show features and label
df.select("features", "status_index").show(5)


4.
from pyspark.ml.classification import RandomForestClassifier

# Split data: 70% training, 30% testing
train_df, test_df = df.randomSplit([0.7, 0.3], seed=42)

print("Training rows:", train_df.count())
print("Testing rows :", test_df.count())

# Create Random Forest classifier
rf = RandomForestClassifier(
    labelCol="status_index",    # Target variable
    featuresCol="features",     # Features vector
    numTrees=100                # Number of trees
)

# Train the model
model = rf.fit(train_df)

# Make predictions on test set
predictions = model.transform(test_df)

# Show predictions
predictions.select("features", "status_index", "prediction").show(5)


5.
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# -----------------------
# Model Evaluation
# -----------------------
evaluator = MulticlassClassificationEvaluator(
    labelCol="status_index",
    predictionCol="prediction"
)

precision = evaluator.evaluate(predictions, {evaluator.metricName: "weightedPrecision"})
recall    = evaluator.evaluate(predictions, {evaluator.metricName: "weightedRecall"})
f1_score  = evaluator.evaluate(predictions, {evaluator.metricName: "f1"})

print("\nModel Evaluation Metrics:")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-Score : {f1_score:.4f}")

# -----------------------
# Confusion Matrix Visualization
# -----------------------
y_true = predictions.select("status_index").toPandas()
y_pred = predictions.select("prediction").toPandas()

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(5,4))
plt.imshow(cm, cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j], ha='center', va='center', color='red')
plt.show()

# -----------------------
# Feature Importance Visualization
# -----------------------
importances = model.featureImportances
importance_list = list(importances)

# Pair features with importances and sort
feature_importance_pairs = list(zip(feature_cols, importance_list))
feature_importance_pairs.sort(key=lambda x: x[1], reverse=True)

features_sorted, importances_sorted = zip(*feature_importance_pairs)

plt.figure(figsize=(10,6))
plt.barh(features_sorted, importances_sorted)
plt.gca().invert_yaxis()  # Highest importance on top
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Feature Importance")
plt.tight_layout()
plt.show()

# Optional: Save feature importance chart
plt.savefig("C:/Users/Acer/Desktop/feature_importance.png")
print("\nFeature importance chart saved to Desktop.")


