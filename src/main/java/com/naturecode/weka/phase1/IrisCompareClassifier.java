package com.naturecode.weka.phase1;

import weka.classifiers.Classifier;
import weka.classifiers.bayes.NaiveBayes;
import weka.classifiers.evaluation.Evaluation;
import weka.classifiers.trees.J48;
import weka.classifiers.trees.RandomForest;
import weka.core.Debug.Random;
import weka.core.Instances;
import weka.core.converters.ConverterUtils.DataSource;

// Comparing 3 Classifiers (J48 - Decision Tree, NaiveBayes, and RandomForest)
public class IrisCompareClassifier {
  public static void main(String[] args) throws Exception {
    // Load dataset
    DataSource source = new DataSource("data/dataset/iris.arff");
    Instances dataset = source.getDataSet();
    dataset.setClassIndex(dataset.numAttributes() - 1);

    // Define classifiers
    Classifier[] classifiers = {
        new J48(), // Decision Tree
        new NaiveBayes(), // Probabilistic
        new RandomForest() // Ensemble of trees
    };
    String[] names = { "J48 (Decision Tree)", "NaiveBayes", "RandomForest" };

    // Evaluate each classifier with 10-fold CV
    for (int i = 0; i < classifiers.length; i++) {
      Classifier cls = classifiers[i];
      Evaluation eval = new Evaluation(dataset);
      eval.crossValidateModel(cls, dataset, 10, new Random(1));

      System.out.println("=== " + names[i] + " ===");
      System.out.println(eval.toSummaryString("\nResults (10-fold CV)\n", false));
      System.out.println(eval.toMatrixString("Confusion Matrix\n"));

      // Precision, Recall, F1 per class
      for (int j = 0; j < dataset.numClasses(); j++) {
        System.out.printf("Class %s:\n", dataset.classAttribute().value(j));
        System.out.printf("  Precision: %.3f\n", eval.precision(j));
        System.out.printf("  Recall:    %.3f\n", eval.recall(j));
        System.out.printf("  F1-score:  %.3f\n\n", eval.fMeasure(j));
      }
      System.out.println("--------------------------------------\n");
    }
  }
}
