package com.naturecode.weka.phase1;

import weka.classifiers.Classifier;
import weka.classifiers.evaluation.Evaluation;
import weka.classifiers.trees.J48;
import weka.core.Debug.Random;
import weka.core.Instances;
import weka.core.converters.ConverterUtils.DataSource;

public class IrisClassifier {
  public static void main(String[] args) throws Exception {
    // Load dataset (Iris dataset comes with Weka)
    DataSource source = new DataSource("data/dataset/iris.arff");
    Instances dataset = source.getDataSet();

    // Set class index to the last attribute (species)
    if (dataset.classIndex() == -1) {
      dataset.setClassIndex(dataset.numAttributes() - 1);
    }

    // Choose classifier (J48 decision tree)
    Classifier cls = new J48();

    // Spliting the dataset to 70 training, 30 testing
    // ////////////////////////////////////////////////////////
    // dataset.randomize(new Random(1));
    // int trainSize = (int) Math.round(dataset.numInstances() * 0.7);
    // int testSize = dataset.numInstances() - trainSize;

    // Instances train = new Instances(dataset, 0, trainSize);
    // Instances test = new Instances(dataset, trainSize, testSize);

    // cls.buildClassifier(train);

    // // Evaluate
    // Evaluation eval = new Evaluation(train);
    // eval.evaluateModel(cls, test);
    ///////////////////////////////////////////////////////////////////////////////////////////////////////////

    // Using k-fold, a set of 10 folds
    // ////////////////////////////////////////////////////////////////////////////////////////////////////////
    Evaluation eval = new Evaluation(dataset);
    eval.crossValidateModel(cls, dataset, 10, new Random(1));
    ///////////////////////////////////////////////////////////////////////////////////////////////////////////

    // Print summary
    System.out.println(eval.toSummaryString("\nResults\n======\n", false));
    System.out.println(eval.toMatrixString("\nConfusion Matrix\n"));

    // Print precision, recall, F1 for each class
    for (int i = 0; i < dataset.numClasses(); i++) {
      System.out.printf("Class %s:\n", dataset.classAttribute().value(i));
      System.out.printf("  Precision: %.3f\n", eval.precision(i));
      System.out.printf("  Recall:    %.3f\n", eval.recall(i));
      System.out.printf("  F1-score:  %.3f\n\n", eval.fMeasure(i));
    }
  }
}