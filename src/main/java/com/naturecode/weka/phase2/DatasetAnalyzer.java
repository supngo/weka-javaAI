package com.naturecode.weka.phase2;

import weka.core.Instances;
import weka.core.converters.ConverterUtils.DataSource;
import weka.core.AttributeStats;

// Counts instances and features → gives a sense of dataset size.
// Checks for missing values → recommends ReplaceMissingValues if needed.
// Checks class distribution → calculates imbalance ratio and suggests resampling if necessary.
// Analyzes number of features → recommends feature selection if dataset is high-dimensional.
// Suggests hyperparameter tuning → small datasets benefit more from tuning.
// Checks for numeric features → suggests normalization/standardization.
public class DatasetAnalyzer {
  public static void main(String[] args) throws Exception {
    DataSource source = new DataSource("data/dataset/glass.arff");
    Instances dataset = source.getDataSet();
    dataset.setClassIndex(dataset.numAttributes() - 1);

    analyzeDataset(dataset);
  }

  public static void analyzeDataset(Instances data) {
    int numInstances = data.numInstances();
    int numFeatures = data.numAttributes() - 1; // exclude class
    System.out.println("Number of instances: " + numInstances);
    System.out.println("Number of features: " + numFeatures);

    // 1 Check for missing values
    int missingCount = 0;
    for (int i = 0; i < data.numAttributes(); i++) {
      AttributeStats stats = data.attributeStats(i);
      missingCount += stats.missingCount;
    }
    if (missingCount > 0) {
      System.out.println("Dataset has missing values → consider ReplaceMissingValues filter");
    } else {
      System.out.println("No missing values detected");
    }

    // 2 Check class imbalance
    AttributeStats classStats = data.attributeStats(data.classIndex());
    int[] classCounts = classStats.nominalCounts;
    int maxCount = 0, minCount = Integer.MAX_VALUE;
    for (int count : classCounts) {
      if (count > maxCount)
        maxCount = count;
      if (count < minCount)
        minCount = count;
    }
    double imbalanceRatio = (double) minCount / maxCount;
    System.out.println("Class counts:");
    for (int i = 0; i < classCounts.length; i++) {
      System.out.println("  " + data.classAttribute().value(i) + ": " + classCounts[i]);
    }
    if (imbalanceRatio < 0.5) {
      System.out.println("Warning: Class imbalance detected → consider resampling (SMOTE/Resample)");
    } else {
      System.out.println("Class distribution is fairly balanced");
    }

    // 3 Suggest preprocessing
    if (numFeatures > 5) {
      System.out.println("High number of features → consider feature selection (InfoGain/CfsSubsetEval)");
    } else {
      System.out.println("Number of features is small → feature selection optional");
    }

    // 4 Suggest hyperparameter tuning
    if (numInstances < 500) {
      System.out.println("Small dataset → hyperparameter tuning may improve performance");
    } else {
      System.out.println("Large dataset → default parameters may suffice, tuning optional");
    }

    // 5 Scaling suggestion
    boolean hasNumeric = false;
    for (int i = 0; i < data.numAttributes(); i++) {
      if (data.attribute(i).isNumeric() && i != data.classIndex()) {
        hasNumeric = true;
        break;
      }
    }
    if (hasNumeric) {
      System.out.println("Numeric features detected → consider normalization/standardization");
    }

    // 6 Suggest tuning ranges for J48
    suggestJ48Params(numInstances);

    // 7 Suggest tuning ranges for RandomForest
    suggestRFParams(numInstances, numFeatures);
  }

  private static void suggestJ48Params(int numInstances) {
    System.out.println("\n=== Suggested J48 Parameter Ranges ===");
    if (numInstances < 500) {
      System.out.println(" - Confidence factor (C): 0.05 - 0.25 step 0.05  (allow deeper trees)");
      System.out.println(" - MinNumObj (M): 2 - 5 step 1  (small leaves, useful for small data)");
    } else {
      System.out.println(" - Confidence factor (C): 0.1 - 0.5 step 0.1  (more pruning on large data)");
      System.out.println(" - MinNumObj (M): 5 - 20 step 5");
    }
  }

  private static void suggestRFParams(int numInstances, int numFeatures) {
    System.out.println("\n=== Suggested RandomForest Parameter Ranges ===");
    int treesLow = (numInstances < 500) ? 100 : 200;
    int treesHigh = (numInstances < 500) ? 300 : 500;

    int kLow = Math.max(1, (int) Math.sqrt(numFeatures) - 1);
    int kHigh = Math.min(numFeatures, (int) Math.sqrt(numFeatures) + 2);

    System.out.println(" - Number of Trees (I): " + treesLow + " - " + treesHigh + " step 50");
    System.out.println(" - Features per Split (K): " + kLow + " - " + kHigh);
    System.out.println(" - Max Depth: 0 (unlimited) or 10 - 30 step 10");
  }
}
