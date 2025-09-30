package com.naturecode.weka.phase3;

import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.classifiers.bayes.NaiveBayes;
import weka.classifiers.functions.SMO;
import weka.classifiers.lazy.IBk;
import weka.classifiers.trees.J48;
import weka.classifiers.trees.RandomForest;
import weka.core.Instances;
import weka.core.converters.ConverterUtils.DataSource;

import java.io.FileWriter;
import java.util.Random;

public class ModelComparison {
  public static void main(String[] args) throws Exception {
    // Load dataset
    DataSource source = new DataSource("data/dataset/glass.arff"); // <-- replace with your dataset
    Instances data = source.getDataSet();
    if (data.classIndex() == -1)
      data.setClassIndex(data.numAttributes() - 1);

    // Define classifiers
    Classifier[] models = {
        new J48(),
        new RandomForest(),
        new NaiveBayes(),
        createIBk(),   // fixed for probabilities
        createSMO()    // fixed for probabilities
    };

    String[] modelNames = {
        "J48 Decision Tree",
        "RandomForest",
        "NaiveBayes",
        "kNN (k=5)",
        "SVM (SMO)"
    };

    // Prepare CSV file
    FileWriter writer = new FileWriter("data/results/model_comparison.csv");
    writer.append("Model,Accuracy,Weighted Precision,Weighted Recall,Weighted F1,AUC (macro avg)\n");

    // Evaluate each classifier
    for (int i = 0; i < models.length; i++) {
      Evaluation eval = new Evaluation(data);
      eval.crossValidateModel(models[i], data, 10, new Random(1));

      // Metrics
      double accuracy = eval.pctCorrect();
      double precision = eval.weightedPrecision();
      double recall = eval.weightedRecall();
      double f1 = eval.weightedFMeasure();

      // Compute macro-average AUC (average across classes)
      // Fix AUC handling
      double aucSum = 0;
      int aucCount = 0;
      for (int c = 0; c < data.numClasses(); c++) {
        double auc = eval.areaUnderROC(c);
        if (!Double.isNaN(auc)) {
          aucSum += auc;
          aucCount++;
        }
      }
      double aucMacro = (aucCount > 0) ? aucSum / aucCount : Double.NaN;
      // double aucSum = 0;
      // for (int c = 0; c < data.numClasses(); c++) {
      // aucSum += eval.areaUnderROC(c);
      // }
      // double aucMacro = aucSum / data.numClasses();

      // Write to CSV
      writer.append(modelNames[i] + ",");
      writer.append(String.format("%.2f", accuracy) + ",");
      writer.append(String.format("%.4f", precision) + ",");
      writer.append(String.format("%.4f", recall) + ",");
      writer.append(String.format("%.4f", f1) + ",");
      writer.append(Double.isNaN(aucMacro) ? "N/A" : String.format("%.3f", aucMacro) + "\n");

      // Also print summary to console
      System.out.println("======================================");
      System.out.println("Evaluating: " + modelNames[i]);
      System.out.println(eval.toSummaryString("\nResults\n======\n", false));
    }

    writer.flush();
    writer.close();
    System.out.println("\nResults saved to model_comparison.csv");
  }

  // IBk with probability estimates
  private static IBk createIBk() {
    IBk ibk = new IBk(5);
    ibk.setCrossValidate(true); // enables probability estimates
    return ibk;
  }

  // SMO with probability estimates
  private static SMO createSMO() {
    SMO smo = new SMO();
    smo.setBuildCalibrationModels(true); // enables probability estimates
    return smo;
  }
}
