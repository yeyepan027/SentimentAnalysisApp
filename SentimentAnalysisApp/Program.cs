
using Microsoft.ML;
using Microsoft.ML.Data;
using System;
using System.IO;
using System.Linq;
using static Microsoft.ML.DataOperationsCatalog;

namespace SentimentAnalysisApp
{
    class Program
    {
        // Data class for input
        public class SentimentData
        {
            [LoadColumn(0)]
            public string SentimentText { get; set; }

            [LoadColumn(1)]
            public bool Label { get; set; }
        }

        // Prediction output class
        public class SentimentPrediction
        {
            [ColumnName("PredictedLabel")]
            public bool PredictedLabel { get; set; }
            public float Probability { get; set; }
            public float Score { get; set; }
        }

        static void Main(string[] args)
        {
            string dataPath = @"C:\SentimentData\yelp_labelled.txt";
            string modelPath = @"C:\SentimentData\sentimentModel.zip";

            MLContext mlContext = new MLContext();

            // Clean dataset before loading
            CleanDataset(dataPath);

            var splitData = LoadData(mlContext, dataPath);
            var model = BuildAndTrainModel(mlContext, splitData.TrainSet);

            Evaluate(mlContext, model, splitData.TestSet);

            mlContext.Model.Save(model, splitData.TrainSet.Schema, modelPath);
            Console.WriteLine($"✅ Model saved to {modelPath}");
        }

        // Remove invalid lines
        static void CleanDataset(string path)
        {
            var lines = File.ReadAllLines(path)
                            .Where(line => !string.IsNullOrWhiteSpace(line) && line.Split('\t').Length == 2)
                            .ToList();
            File.WriteAllLines(path, lines);
        }

        static TrainTestData LoadData(MLContext mlContext, string dataPath)
        {
            IDataView dataView = mlContext.Data.LoadFromTextFile<SentimentData>(
                dataPath, hasHeader: false, separatorChar: '\t');
            return mlContext.Data.TrainTestSplit(dataView, testFraction: 0.2);
        }

        static ITransformer BuildAndTrainModel(MLContext mlContext, IDataView trainSet)
        {
            var pipeline = mlContext.Transforms.Text.FeaturizeText("Features", nameof(SentimentData.SentimentText))
                .Append(mlContext.BinaryClassification.Trainers.SdcaLogisticRegression(
                    labelColumnName: "Label", featureColumnName: "Features"));

            Console.WriteLine("✅ Training model...");
            return pipeline.Fit(trainSet);
        }

        static void Evaluate(MLContext mlContext, ITransformer model, IDataView testSet)
        {
            var predictions = model.Transform(testSet);
            var metrics = mlContext.BinaryClassification.Evaluate(predictions, "Label");

            Console.WriteLine($"Accuracy: {metrics.Accuracy:P2}");
            Console.WriteLine($"AUC: {metrics.AreaUnderRocCurve:P2}");
            Console.WriteLine($"F1 Score: {metrics.F1Score:P2}");
            Console.WriteLine($"Precision: {metrics.PositivePrecision:P2}");
            Console.WriteLine($"Recall: {metrics.PositiveRecall:P2}");
        }
    }
}
