// Licensed to the .NET Foundation under one or more agreements.
// The .NET Foundation licenses this file to you under the MIT license.
// See the LICENSE file in the project root for more information.

using Microsoft.ML.Data;
using Microsoft.ML.RunTests;
using Microsoft.ML.TestFrameworkCommon;
using Xunit;

namespace Microsoft.ML.Tests.TrainerEstimators
{
    public partial class TrainerEstimators
    {
        private IDataView GetBreastCancerDataviewWithTextColumns()
        {
            return new TextLoader(Env,
                    new TextLoader.Options()
                    {
                        HasHeader = false,
                        Columns = new[]
                        {
                            new TextLoader.Column("Label", DataKind.Boolean, 0),
                            new TextLoader.Column("F1", DataKind.String, 1),
                            new TextLoader.Column("F2", DataKind.Int32, 2),
                            new TextLoader.Column("Rest", DataKind.Single, new [] { new TextLoader.Range(3, 9) })
                        }
                    }).Load(GetDataPath(TestDatasets.breastCancer.trainFilename));
        }

        [Fact]
        public void TestEstimatorPrior()
        {
            var dataView = GetBreastCancerDataviewWithTextColumns();

            var pipe = ML.BinaryClassification.Trainers.Prior("Label");
            TestEstimatorCore(pipe, dataView);
            Done();
        }

        [Fact]
        public void TestEstimatorOneVersusAllPrior()
        {
            var dataView = ML.Data.LoadFromTextFile(GetDataPath(TestDatasets.iris.trainFilename), new[]
            {
                new TextLoader.Column("Label", DataKind.Single, 0),
                new TextLoader.Column("Features", DataKind.Single, 1, 4),
            }, hasHeader: true);

            var pipe = ML.Transforms.Conversion.MapValueToKey("Label")
                .Append(ML.MulticlassClassification.Trainers.OneVersusAll(ML.BinaryClassification.Trainers.Prior()));

            var model = pipe.Fit(dataView);
            var metrics = ML.MulticlassClassification.Evaluate(model.Transform(dataView));
            Assert.True(metrics.MacroAccuracy > 0);
            Done();
        }
    }
}
