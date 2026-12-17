// Licensed to the .NET Foundation under one or more agreements.
// The .NET Foundation licenses this file to you under the MIT license.
// See the LICENSE file in the project root for more information.

using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using Microsoft.ML.Data;
using Microsoft.ML.TestFrameworkCommon;

namespace Microsoft.ML.AutoML.Test
{
    internal static class DatasetUtil
    {
        public const string UciAdultLabel = DefaultColumnNames.Label;
        public const string TaxiFareLabel = "fare_amount";
        public const string TrivialMulticlassDatasetLabel = "Target";
        public const string MlNetGeneratedRegressionLabel = "target";
        public const string NewspaperChurnLabel = "Subscriber";
        public const int IrisDatasetLabelColIndex = 0;

        public static string TrivialMulticlassDatasetPath = Path.Combine("TestData", "TrivialMulticlassDataset.txt");

        private static readonly object _flowersDatasetLock = new object();

        private static IDataView _uciAdultDataView;

        private static IDataView _taxiFareTrainDataView;

        private static IDataView _taxiFareTestDataView;

        private static IDataView _irisDataView;

        private static IDataView _newspaperChurnDataView;

        public static string GetUciAdultDataset() => GetDataPath("adult.tiny.with-schema.txt");

        public static string GetMlNetGeneratedRegressionDataset() => GetDataPath("generated_regression_dataset.csv");

        public static string GetIrisDataset() => GetDataPath("iris.txt");

        public static string GetMLSRDataset() => GetDataPath("MSLRWeb1K-tiny.tsv");

        public static string GetDataPath(string fileName)
        {
            return Path.Combine(TestCommon.GetRepoRoot(), "test", "data", fileName);
        }

        public static IDataView GetUciAdultDataView()
        {
            if (_uciAdultDataView == null)
            {
                var context = new MLContext(1);
                var uciAdultDataFile = GetUciAdultDataset();
                var columnInferenceResult = context.Auto().InferColumns(uciAdultDataFile, UciAdultLabel);
                var textLoader = context.Data.CreateTextLoader(columnInferenceResult.TextLoaderOptions);
                _uciAdultDataView = textLoader.Load(uciAdultDataFile);
            }
            return _uciAdultDataView;
        }

        public static IDataView GetIrisDataView()
        {
            if (_irisDataView == null)
            {
                var context = new MLContext(1);
                var dataFile = GetIrisDataset();
                var columnInferenceResult = context.Auto().InferColumns(dataFile, 0, groupColumns: false);
                var textLoader = context.Data.CreateTextLoader(columnInferenceResult.TextLoaderOptions);
                _irisDataView = textLoader.Load(dataFile);
            }
            return _irisDataView;
        }

        public static IDataView GetTaxiFareTrainDataView()
        {
            if (_taxiFareTrainDataView == null)
            {
                var context = new MLContext(1);
                var taxiFareFile = GetDataPath("taxi-fare-train.csv");
                var columnInferenceResult = context.Auto().InferColumns(taxiFareFile, TaxiFareLabel);
                var textLoader = context.Data.CreateTextLoader(columnInferenceResult.TextLoaderOptions);
                _taxiFareTrainDataView = textLoader.Load(taxiFareFile);
            }
            return _taxiFareTrainDataView;
        }

        public static IDataView GetNewspaperChurnDataView()
        {
            if (_newspaperChurnDataView == null)
            {
                var context = new MLContext(1);
                var file = GetDataPath("newspaperchurn.csv");
                var columnInferenceResult = context.Auto().InferColumns(file, NewspaperChurnLabel);
                var textLoader = context.Data.CreateTextLoader(columnInferenceResult.TextLoaderOptions);
                _newspaperChurnDataView = textLoader.Load(file);
            }

            return _newspaperChurnDataView;
        }

        public static IDataView GetCreditApprovalDataView()
        {
            var context = new MLContext(1);
            var file = GetDataPath(@"creditapproval_train.csv");
            var columnInferenceResult = context.Auto().InferColumns(file, "A16");
            var textLoader = context.Data.CreateTextLoader(columnInferenceResult.TextLoaderOptions);
            return textLoader.Load(file);
        }

        public static IDataView GetTaxiFareTestDataView()
        {
            if (_taxiFareTestDataView == null)
            {
                var context = new MLContext(1);
                var taxiFareFile = GetDataPath("taxi-fare-test.csv");
                var columnInferenceResult = context.Auto().InferColumns(taxiFareFile, TaxiFareLabel);
                var textLoader = context.Data.CreateTextLoader(columnInferenceResult.TextLoaderOptions);
                _taxiFareTestDataView = textLoader.Load(taxiFareFile);
            }
            return _taxiFareTestDataView;
        }

        // Use a separate cache from the old in-place extraction, which could leave partial files.
        public static string GetFlowersDataset() => GetFlowersDataset(GetAbsolutePath(Path.Combine("assets", "flowers")));

        internal static string GetFlowersDataset(string datasetFolder)
        {
            const string imageSet = "flower_photos_tiny_set_for_unit_tests";
            string manifestPath = Path.Combine(datasetFolder, "flowers.csv");

            lock (_flowersDatasetLock)
            {
                if (File.Exists(manifestPath))
                    return manifestPath;

                string imagesFolder = Path.Combine(datasetFolder, imageSet);
                if (!Directory.Exists(imagesFolder))
                {
                    string archivePath = imagesFolder + ".zip";
                    const string url = "https://mlpublicassets.blob.core.windows.net/assets/datasets/" + imageSet + ".zip";
                    TestDownloadUtils.DownloadFile(url, archivePath, TimeSpan.FromSeconds(100));
                    ExtractImages(archivePath, imagesFolder);
                }

                string temporaryManifest = manifestPath + "." + Path.GetRandomFileName();
                try
                {
                    using (var file = new StreamWriter(temporaryManifest))
                    {
                        file.WriteLine("Label,ImagePath");
                        foreach (var image in LoadImagesFromDirectory(imagesFolder))
                            file.WriteLine(image.Label + "," + image.ImagePath);
                    }

                    File.Move(temporaryManifest, manifestPath);
                }
                finally
                {
                    File.Delete(temporaryManifest);
                }

                return manifestPath;
            }
        }

        public static IEnumerable<ImageData> LoadImagesFromDirectory(string folder)
        {
            var files = Directory.GetFiles(folder, "*",
                searchOption: SearchOption.AllDirectories);
            /*
             * This is only needed as Linux can produce files in a different 
             * order than other OSes. As this is a test case we want to maintain
             * consistent accuracy across all OSes, so we sort to remove this discrepancy.
             */
            Array.Sort(files);
            foreach (var file in files)
            {
                var extension = Path.GetExtension(file).ToLower();
                if (extension != ".jpg" &&
                    extension != ".jpeg" &&
                    extension != ".png" &&
                    extension != ".gif"
                )
                    continue;

                var label = Path.GetFileName(file);
                label = Directory.GetParent(file).Name;
                yield return new ImageData()
                {
                    ImagePath = file,
                    Label = label
                };

            }
        }

        private static void ExtractImages(string archivePath, string imagesFolder)
        {
            string stagingFolder = Path.Combine(Path.GetDirectoryName(imagesFolder), Path.GetRandomFileName());
            try
            {
                ZipFile.ExtractToDirectory(archivePath, stagingFolder);
                Directory.Move(Path.Combine(stagingFolder, Path.GetFileName(imagesFolder)), imagesFolder);
            }
            finally
            {
                if (Directory.Exists(stagingFolder))
                    Directory.Delete(stagingFolder, recursive: true);
            }
        }

        public static string GetAbsolutePath(string relativePath) =>
            Path.Combine(new FileInfo(typeof(
                DatasetUtil).Assembly.Location).Directory.FullName, relativePath);

        public class ImageData
        {
            [LoadColumn(0)]
            public string ImagePath;

            [LoadColumn(1)]
            public string Label;
        }
    }
}
