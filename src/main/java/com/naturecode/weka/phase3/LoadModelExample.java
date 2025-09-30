package com.naturecode.weka.phase3;

import java.io.FileWriter;

import weka.classifiers.Classifier;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.SerializationHelper;
import weka.core.converters.ConverterUtils.DataSource;

public class LoadModelExample {
  public static void main(String[] args) throws Exception {
    // Load the saved model
    Classifier model = (Classifier) SerializationHelper.read("data/models/glass_best_model.model");

    // Load new dataset for prediction
    DataSource source = new DataSource("data/dataset/glass.arff");
    Instances testData = source.getDataSet();
    if (testData.classIndex() == -1)
      testData.setClassIndex(testData.numAttributes() - 1);

    FileWriter csv = new FileWriter("data/results/predictions.csv");
    // Header: Instance, PredictedClass, Prob_Class0, Prob_Class1, ...
    StringBuilder header = new StringBuilder("Instance,PredictedClass");
    for (int c = 0; c < testData.numClasses(); c++) {
      header.append(",Prob_").append(testData.classAttribute().value(c));
    }
    csv.write(header + "\n");

    // Predict each instance
    for (int i = 0; i < testData.numInstances(); i++) {
      Instance inst = testData.instance(i);
      double pred = model.classifyInstance(inst);
      String predictedClass = testData.classAttribute().value((int) pred);
      System.out.println("Instance " + i + ": Predicted = " + predictedClass);
      
      // Get probabilities for all classes
      double[] probs = model.distributionForInstance(inst);

      StringBuilder line = new StringBuilder(i + "," + predictedClass);
      for (double p : probs) {
          line.append(",").append(String.format("%.2f", p));
      }
      csv.write(line + "\n");
    }

    csv.close();
    System.out.println("Predictions with probabilities saved to predictions.csv");
  }
}
