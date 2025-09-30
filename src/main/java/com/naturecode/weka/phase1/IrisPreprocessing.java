package com.naturecode.weka.phase1;

import weka.classifiers.evaluation.Evaluation;
import weka.classifiers.trees.J48;
import weka.core.Debug.Random;
import weka.core.Instances;
import weka.core.converters.ConverterUtils.DataSource;
import weka.filters.Filter;
import weka.filters.unsupervised.attribute.Normalize;
import weka.filters.unsupervised.attribute.ReplaceMissingValues;

// Prepocessing - replace missing value with the mean value
public class IrisPreprocessing {
  public static void main(String[] args) throws Exception {
    DataSource source = new DataSource("data/dataset/iris_missing.arff");
    Instances dataset = source.getDataSet();
    dataset.setClassIndex(dataset.numAttributes() - 1);

    // Setup the filter
    ReplaceMissingValues replaceMissing = new ReplaceMissingValues();
    replaceMissing.setInputFormat(dataset);

    // Apply the filter
    Instances cleanData = Filter.useFilter(dataset, replaceMissing);

    // Check results
    // System.out.println(cleanData);

    Normalize normalize = new Normalize();
    normalize.setInputFormat(cleanData); // can use cleanData from missing value filter
    Instances normalizedData = Filter.useFilter(cleanData, normalize);

    // Check normalized data
    System.out.println(normalizedData);

    // Train classifier (J48 Decision Tree)
    J48 tree = new J48();
    tree.buildClassifier(normalizedData);

    // Evaluate classifier using 10-fold CV
    Evaluation eval = new Evaluation(normalizedData);
    eval.crossValidateModel(tree, normalizedData, 10, new Random(1));

    // Print results
    System.out.println("=== J48 Classifier Results ===");
    System.out.println(eval.toSummaryString("\nSummary:\n", false));
    System.out.println(eval.toMatrixString("Confusion Matrix:\n"));
  }
}
