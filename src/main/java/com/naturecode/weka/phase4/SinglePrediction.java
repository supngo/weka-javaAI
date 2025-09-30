package com.naturecode.weka.phase4;

import weka.classifiers.Classifier;
import weka.core.Attribute;
import weka.core.DenseInstance;
import weka.core.Instances;
import weka.core.SerializationHelper;

import java.util.ArrayList;

public class SinglePrediction {
  public static void main(String[] args) throws Exception {
    // 1 Load saved model
    Classifier bestModel = (Classifier) SerializationHelper.read("data/models/glass_best_model.model");
    System.out.println("Model loaded");

    // 2 Define attributes (using Glass dataset as example)
    ArrayList<Attribute> attributes = new ArrayList<>();
    attributes.add(new Attribute("RI")); // refractive index
    attributes.add(new Attribute("Na")); // sodium
    attributes.add(new Attribute("Mg")); // magnesium
    attributes.add(new Attribute("Al")); // aluminum
    attributes.add(new Attribute("Si")); // silicon
    attributes.add(new Attribute("K")); // potassium
    attributes.add(new Attribute("Ca")); // calcium
    attributes.add(new Attribute("Ba")); // barium
    attributes.add(new Attribute("Fe")); // iron

    // Class attribute (target)
    ArrayList<String> classValues = new ArrayList<>();
    classValues.add("building_windows_float");
    classValues.add("building_windows_non_float");
    classValues.add("vehicle_windows_float");
    classValues.add("vehicle_windows_non_float");
    classValues.add("containers");
    classValues.add("tableware");
    classValues.add("headlamps");
    Attribute classAttr = new Attribute("class", classValues);
    attributes.add(classAttr);

    // 3 Create empty dataset
    Instances data = new Instances("TestInstances", attributes, 0);
    data.setClassIndex(data.numAttributes() - 1);

    // 4 Create a new instance (example values)
    double[] vals = new double[data.numAttributes()];
    vals[0] = 1.52101; // RI
    vals[1] = 13.64; // Na
    vals[2] = 4.49; // Mg
    vals[3] = 1.10; // Al
    vals[4] = 71.78; // Si
    vals[5] = 0.06; // K
    vals[6] = 8.75; // Ca
    vals[7] = 0.00; // Ba
    vals[8] = 0.00; // Fe
    vals[9] = Double.NaN; // class unknown
    data.add(new DenseInstance(1.0, vals));

    // 5 Predict
    double predIndex = bestModel.classifyInstance(data.instance(0));
    String predictedClass = data.classAttribute().value((int) predIndex);
    System.out.println("Prediction: " + predictedClass);
  }
}
