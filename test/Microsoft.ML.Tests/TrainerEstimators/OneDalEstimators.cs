// Licensed to the .NET Foundation under one or more agreements.
// The .NET Foundation licenses this file to you under the MIT license.
// See the LICENSE file in the project root for more information.

using System;
using System.Globalization;
using System.IO;
using System.Linq;
using Microsoft.DotNet.RemoteExecutor;
using Microsoft.ML.Data;
using Microsoft.ML.RunTests;
using Microsoft.ML.TestFramework.Attributes;
using Microsoft.ML.Trainers;
using Microsoft.ML.Trainers.FastTree;
using Xunit;

namespace Microsoft.ML.Tests.TrainerEstimators
{
    public partial class TrainerEstimators : TestDataPipeBase
    {

        [NativeDependencyFact("OneDalNative")]
        public void OneDalFastTreeBinaryEstimator()
        {
            var originalBackend = Environment.GetEnvironmentVariable("MLNET_BACKEND");
            var trainDataPath = GetDataPath("binary_synth_data_train.csv");
            var testDataPath = GetDataPath("binary_synth_data_test.csv");

            var remote = RemoteExecutor.Invoke(TrainOneDalFastForest, trainDataPath, testDataPath, CreateOneDalOptions());
            var output = remote.Process.StandardOutput.ReadToEndAsync();
            remote.Dispose();

            Assert.Contains("Decision Forest Classification parameters:", output.GetAwaiter().GetResult());
            Assert.Equal(originalBackend, Environment.GetEnvironmentVariable("MLNET_BACKEND"));
        }

        [NativeDependencyFact("OneDalNative")]
        public void OneDalLbfgsPoissonRegressionUsesDefaultImplementation()
        {
            // The labels are only 0 and 1, so oneDAL's logistic regression would accept them and silently return a different model.
            var expected = TrainLbfgsPoissonRegression();

            var remote = RemoteExecutor.Invoke(
                CheckLbfgsPoissonRegression,
                expected.Bias.ToString("R", CultureInfo.InvariantCulture),
                string.Join(";", expected.Weights.Select(w => w.ToString("R", CultureInfo.InvariantCulture))),
                CreateOneDalOptions());
            var output = remote.Process.StandardOutput.ReadToEndAsync();
            remote.Dispose();

            Assert.DoesNotContain("Logistic Regression parameters:", output.GetAwaiter().GetResult());
        }

        [NativeDependencyFact("OneDalNative")]
        public void OneDalLbfgsLogisticRegressionBinaryUsesOneDal()
        {
            var remote = RemoteExecutor.Invoke(TrainOneDalLbfgsLogisticRegressionBinary, CreateOneDalOptions());
            var output = remote.Process.StandardOutput.ReadToEndAsync();
            remote.Dispose();

            Assert.Contains("Logistic Regression parameters:", output.GetAwaiter().GetResult());
        }

        [NativeDependencyFact("OneDalNative")]
        public void OneDalLbfgsMaximumEntropyMulticlassUsesOneDal()
        {
            var remote = RemoteExecutor.Invoke(TrainOneDalLbfgsMaximumEntropyMulticlass, CreateOneDalOptions());
            var output = remote.Process.StandardOutput.ReadToEndAsync();
            remote.Dispose();

            Assert.Contains("Logistic Regression parameters:", output.GetAwaiter().GetResult());
        }

        private static RemoteInvokeOptions CreateOneDalOptions()
        {
            // oneDAL has to be selected before static initialization of MLContext runs, which means using RemoteExecutor here.
            var options = new RemoteInvokeOptions();
            options.StartInfo.EnvironmentVariables["MLNET_BACKEND"] = "ONEDAL";
            // Enable verbose output for oneDAL, so that the tests can verify whether oneDAL is being used.
            options.StartInfo.EnvironmentVariables["MLNET_BACKEND_VERBOSE"] = "1";
            // oneDAL loads its threading runtime dynamically; test dependencies are beside the test assembly.
            options.StartInfo.EnvironmentVariables["PATH"] =
                Path.GetDirectoryName(typeof(TrainerEstimators).Assembly.Location) + Path.PathSeparator + Environment.GetEnvironmentVariable("PATH");
            options.StartInfo.RedirectStandardOutput = true;
            return options;
        }

        private static void CheckLbfgsPoissonRegression(string expectedBias, string expectedWeights)
        {
            var actual = TrainLbfgsPoissonRegression();
            Assert.True(MLContext.OneDalDispatchingEnabled);

            Assert.Equal(float.Parse(expectedBias, CultureInfo.InvariantCulture), actual.Bias, 0.0001f);
            var weights = expectedWeights.Split(';').Select(w => float.Parse(w, CultureInfo.InvariantCulture)).ToArray();
            Assert.Equal(weights.Length, actual.Weights.Count);
            for (int i = 0; i < weights.Length; i++)
                Assert.Equal(weights[i], actual.Weights[i], 0.0001f);
        }

        private static PoissonRegressionModelParameters TrainLbfgsPoissonRegression()
        {
            var ml = new MLContext(seed: 1);
            var trainer = ml.Regression.Trainers.LbfgsPoissonRegression(new LbfgsPoissonRegressionTrainer.Options { NumberOfThreads = 1 });
            return trainer.Fit(ml.Data.LoadFromEnumerable(CreateLbfgsExamples())).Model;
        }

        private static void TrainOneDalLbfgsLogisticRegressionBinary()
        {
            var ml = new MLContext(seed: 1);
            var trainer = ml.BinaryClassification.Trainers.LbfgsLogisticRegression(nameof(LbfgsExample.BinaryLabel));
            trainer.Fit(ml.Data.LoadFromEnumerable(CreateLbfgsExamples()));
        }

        private static void TrainOneDalLbfgsMaximumEntropyMulticlass()
        {
            var ml = new MLContext(seed: 1);
            var data = ml.Data.LoadFromEnumerable(CreateLbfgsExamples());
            ml.Transforms.Conversion.MapValueToKey(nameof(LbfgsExample.Label))
                .Append(ml.MulticlassClassification.Trainers.LbfgsMaximumEntropy())
                .Fit(data);
        }

        private static LbfgsExample[] CreateLbfgsExamples()
        {
            var random = new Random(1);
            return Enumerable.Range(0, 1000).Select(_ =>
            {
                var features = new[] { (float)random.NextDouble(), (float)random.NextDouble() };
                var label = random.NextDouble() < Math.Exp(-1 + 0.8 * features[0] - 0.5 * features[1]);
                return new LbfgsExample { Features = features, Label = label ? 1 : 0, BinaryLabel = label };
            }).ToArray();
        }

        private sealed class LbfgsExample
        {
            [VectorType(2)]
            public float[] Features { get; set; }

            public float Label { get; set; }

            public bool BinaryLabel { get; set; }
        }

        private static void TrainOneDalFastForest(string trainDataPath, string testDataPath)
        {
            var ml = new MLContext(seed: 1);
            Assert.True(MLContext.OneDalDispatchingEnabled);

            var loader = ml.Data.CreateTextLoader(columns: new[] {
              new TextLoader.Column("f0", DataKind.Single, 0),
              new TextLoader.Column("f1", DataKind.Single, 1),
              new TextLoader.Column("f2", DataKind.Single, 2),
              new TextLoader.Column("f3", DataKind.Single, 3),
              new TextLoader.Column("f4", DataKind.Single, 4),
              new TextLoader.Column("f5", DataKind.Single, 5),
              new TextLoader.Column("f6", DataKind.Single, 6),
              new TextLoader.Column("f7", DataKind.Single, 7),
              new TextLoader.Column("target", DataKind.Boolean,8)},
              separatorChar: ',',
              hasHeader: true
             );

            var trainingData = loader.Load(trainDataPath);
            var testingData = loader.Load(testDataPath);

            var preprocessingPipeline = ml.Transforms.Concatenate("Features", new string[] { "f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7" });

            var preprocessedTrainingData = preprocessingPipeline.Fit(trainingData).Transform(trainingData);
            var preprocessedTestingData = preprocessingPipeline.Fit(trainingData).Transform(testingData);

            FastForestBinaryTrainer.Options options = new FastForestBinaryTrainer.Options();
            options.LabelColumnName = "target";
            options.FeatureColumnName = "Features";
            options.NumberOfTrees = 100;
            options.NumberOfLeaves = 128;
            options.MinimumExampleCountPerLeaf = 5;
            options.FeatureFraction = 1.0;

            var trainer = ml.BinaryClassification.Trainers.FastForest(options);
            var model = trainer.Fit(preprocessedTrainingData);
            var trainingPredictions = model.Transform(preprocessedTrainingData);
            var trainingMetrics = ml.BinaryClassification.EvaluateNonCalibrated(trainingPredictions, labelColumnName: "target");
            var testingPredictions = model.Transform(preprocessedTestingData);
            var testingMetrics = ml.BinaryClassification.EvaluateNonCalibrated(testingPredictions, labelColumnName: "target");

            Assert.True(testingMetrics.Accuracy > 0.8);
        }
    }
}
