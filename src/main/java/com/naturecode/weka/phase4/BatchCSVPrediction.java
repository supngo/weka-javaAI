package com.naturecode.weka.phase4;

import weka.classifiers.Classifier;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.SerializationHelper;
import weka.core.converters.CSVLoader;

import java.io.File;
import java.io.FileWriter;

public class BatchCSVPrediction {
  public static void main(String[] args) throws Exception {
    // 1 Load the saved model
    Classifier bestModel = (Classifier) SerializationHelper.read("data/models/glass_best_model.model");
    System.out.println("Model loaded");

    // 2 Load input CSV
    CSVLoader loader = new CSVLoader();
    loader.setSource(new File("data/dataset/glass_test.csv")); // replace with your CSV file
    Instances testData = loader.getDataSet();

    // Make sure class attribute is set (last column assumed as class)
    if (testData.classIndex() == -1)
      testData.setClassIndex(testData.numAttributes() - 1);

    // 3 Prepare output CSV
    FileWriter csv = new FileWriter("data/results/glass_predictions.csv");
    csv.write("Instance,PredictedClass\n");

    // 4 Predict each row
    for (int i = 0; i < testData.numInstances(); i++) {
      Instance inst = testData.instance(i);
      double predIndex = bestModel.classifyInstance(inst);
      String predictedClass = testData.classAttribute().value((int) predIndex);

      csv.write(i + "," + predictedClass + "\n");
    }

    csv.close();
    System.out.println("Predictions saved to glass_predictions.csv");
  }
}
