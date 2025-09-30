package com.naturecode.weka.phase4;

import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;

import jakarta.annotation.PostConstruct;
import weka.classifiers.Classifier;
import weka.core.Attribute;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.converters.CSVLoader;

import java.io.InputStream;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

@RestController
@RequestMapping("/predict")
public class PredictController {

  private Classifier model;
  private Instances datasetStructure;

  @PostConstruct
  public void init() throws Exception {
    // Load trained model
    model = (Classifier) weka.core.SerializationHelper.read("data/models/glass_best_model.model");

    // Define dataset structure (must match training data)
    ArrayList<Attribute> attrs = new ArrayList<>();
    attrs.add(new Attribute("RI"));
    attrs.add(new Attribute("Na"));
    attrs.add(new Attribute("Mg"));
    attrs.add(new Attribute("Al"));
    attrs.add(new Attribute("Si"));
    attrs.add(new Attribute("K"));
    attrs.add(new Attribute("Ca"));
    attrs.add(new Attribute("Ba"));
    attrs.add(new Attribute("Fe"));

    // Class attribute (nominal, 1–7)
    List<String> classVals = new ArrayList<>();
    for (int i = 1; i <= 7; i++)
      classVals.add(String.valueOf(i));
    attrs.add(new Attribute("glass", classVals));

    datasetStructure = new Instances("GlassPrediction", attrs, 0);
    datasetStructure.setClassIndex(datasetStructure.numAttributes() - 1);
  }

  @PostMapping("/csv")
  public List<PredictionResponse> predictCSV(@RequestParam("file") MultipartFile file) throws Exception {
    InputStream inputStream = file.getInputStream();

    // Load CSV file as Weka Instances
    CSVLoader loader = new CSVLoader();
    loader.setSource(inputStream);
    Instances data = loader.getDataSet();

    // Ensure class index is last column
    if (data.classIndex() == -1) {
      data.setClassIndex(data.numAttributes() - 1);
    }

    // Add predictions list
    List<PredictionResponse> results = new ArrayList<>();

    // Iterate over instances
    for (int i = 0; i < data.numInstances(); i++) {
      Instance inst = data.instance(i);
      double predIndex = model.classifyInstance(inst);
      String predictedClass = data.classAttribute().value((int) predIndex);

      double[] probs = model.distributionForInstance(inst);
      Map<String, Double> classProbabilities = new LinkedHashMap<>();
      for (int j = 0; j < probs.length; j++) {
        classProbabilities.put(data.classAttribute().value(j), probs[j]);
      }

      results.add(new PredictionResponse(predictedClass, classProbabilities));
    }

    return results;
  }
}
