// Licensed to the .NET Foundation under one or more agreements.
// The .NET Foundation licenses this file to you under the MIT license.
// See the LICENSE file in the project root for more information.

using System;
using System.Collections.Generic;
using System.Linq;
using Microsoft.ML.Data;
using Microsoft.ML.TestFramework;
using Xunit;
using Xunit.Abstractions;

namespace Microsoft.ML.AutoML.Test
{
    public class SamplingKeyTests : BaseTestClass
    {
        private const string Label = "Label";
        private const string Group = "Group";
        private const string GroupSeenInTraining = "GroupSeenInTraining";
        private const int GroupCount = 100;
        private const uint Folds = 5;

        // Below this row count Execute(trainData, ...) cross-validates; from it on, it uses a train/validation split.
        private const int FewRows = 2000;
        private const int ManyRows = 15000;

        public SamplingKeyTests(ITestOutputHelper output) : base(output)
        {
        }

        public enum Split
        {
            CrossValidation,
            DefaultWithFewRows,
            DefaultWithManyRows,
        }

        [Theory]
        [InlineData(Split.CrossValidation)]
        [InlineData(Split.DefaultWithFewRows)]
        [InlineData(Split.DefaultWithManyRows)]
        public void BinaryExperimentKeepsSamplingKeyGroupsTogether(Split split)
        {
            var context = new MLContext(1);
            var data = CreateGroupedData(context, split, TaskKind.BinaryClassification);
            var settings = new BinaryExperimentSettings { MaxModels = 1 };
            settings.Trainers.Remove(BinaryClassificationTrainer.LightGbm);
            var experiment = context.Auto().CreateBinaryClassificationExperiment(settings);

            var models = split == Split.CrossValidation
                ? experiment.Execute(data, Folds, Label, Group, RememberTrainingGroups(context)).BestRun.Results.Select(r => r.Model)
                : new[] { experiment.Execute(data, Label, Group, RememberTrainingGroups(context)).BestRun.Model };

            AssertEachModelWasTrainedWithoutSomeGroups(models, data);
        }

        [Theory]
        [InlineData(Split.CrossValidation)]
        [InlineData(Split.DefaultWithFewRows)]
        [InlineData(Split.DefaultWithManyRows)]
        public void MulticlassExperimentKeepsSamplingKeyGroupsTogether(Split split)
        {
            var context = new MLContext(1);
            var data = CreateGroupedData(context, split, TaskKind.MulticlassClassification);
            var settings = new MulticlassExperimentSettings { MaxModels = 1 };
            settings.Trainers.Remove(MulticlassClassificationTrainer.LightGbm);
            var experiment = context.Auto().CreateMulticlassClassificationExperiment(settings);

            var models = split == Split.CrossValidation
                ? experiment.Execute(data, Folds, Label, Group, RememberTrainingGroups(context)).BestRun.Results.Select(r => r.Model)
                : new[] { experiment.Execute(data, Label, Group, RememberTrainingGroups(context)).BestRun.Model };

            AssertEachModelWasTrainedWithoutSomeGroups(models, data);
        }

        [Theory]
        [InlineData(Split.CrossValidation)]
        [InlineData(Split.DefaultWithFewRows)]
        [InlineData(Split.DefaultWithManyRows)]
        public void RegressionExperimentKeepsSamplingKeyGroupsTogether(Split split)
        {
            var context = new MLContext(1);
            var data = CreateGroupedData(context, split, TaskKind.Regression);
            var settings = new RegressionExperimentSettings { MaxModels = 1 };
            settings.Trainers.Remove(RegressionTrainer.LightGbm);
            var experiment = context.Auto().CreateRegressionExperiment(settings);

            var models = split == Split.CrossValidation
                ? experiment.Execute(data, Folds, Label, Group, RememberTrainingGroups(context)).BestRun.Results.Select(r => r.Model)
                : new[] { experiment.Execute(data, Label, Group, RememberTrainingGroups(context)).BestRun.Model };

            AssertEachModelWasTrainedWithoutSomeGroups(models, data);
        }

        [Theory]
        [InlineData(Split.CrossValidation)]
        [InlineData(Split.DefaultWithFewRows)]
        [InlineData(Split.DefaultWithManyRows)]
        public void ExperimentRejectsSamplingKeyColumnThatDoesNotExist(Split split)
        {
            var context = new MLContext(1);
            var data = CreateGroupedData(context, split, TaskKind.BinaryClassification);
            var experiment = context.Auto().CreateBinaryClassificationExperiment(new BinaryExperimentSettings { MaxModels = 1 });

            var exception = split == Split.CrossValidation
                ? Assert.ThrowsAny<Exception>(() => experiment.Execute(data, Folds, Label, "NoSuchColumn"))
                : Assert.ThrowsAny<Exception>(() => experiment.Execute(data, Label, "NoSuchColumn"));

            Assert.Contains("Could not find SamplingKeyColumn column 'NoSuchColumn'", exception.ToString());
        }

        // Every group has many rows, so a split that ignores the sampling key puts rows of every group in the training set.
        private static IDataView CreateGroupedData(MLContext context, Split split, TaskKind task)
        {
            var rowCount = split == Split.DefaultWithManyRows ? ManyRows : FewRows;
            var rows = Enumerable.Range(0, rowCount).ToArray();

            var builder = new ArrayDataViewBuilder(context);
            if (task == TaskKind.BinaryClassification)
                builder.AddColumn(Label, BooleanDataViewType.Instance, rows.Select(i => i % 2 == 0).ToArray());
            else
                builder.AddColumn(Label, NumberDataViewType.Single, rows.Select(i => (float)(i % 3)).ToArray());

            builder.AddColumn("Feature", NumberDataViewType.Single, rows.Select(i => (float)(i % 7)).ToArray());
            builder.AddColumn(Group, rows.Select(i => $"group{i % GroupCount}").ToArray());
            return builder.GetDataView();
        }

        // The pre-featurizer is fit on the training split only, so its key mapping holds the groups that the model was trained on.
        private static IEstimator<ITransformer> RememberTrainingGroups(MLContext context)
            => context.Transforms.Conversion.MapValueToKey(GroupSeenInTraining, Group);

        private static void AssertEachModelWasTrainedWithoutSomeGroups(IEnumerable<ITransformer> models, IDataView data)
        {
            foreach (var model in models)
            {
                // A group that is missing from the key mapping gets the key 0.
                var keys = model.Transform(data).GetColumn<uint>(GroupSeenInTraining);
                var seenGroups = keys.Where(key => key != 0).Distinct().Count();

                Assert.True(seenGroups < GroupCount, "The model was trained on rows of every group.");
            }
        }
    }
}
