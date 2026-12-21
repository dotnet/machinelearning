using System;
using System.Linq;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Transforms.Image;

namespace Samples.Dynamic
{
    public static class ClassifyInMemoryImages
    {
        // Example on how to feed images that already live in memory (for example
        // a byte[] received over the network, or an MLImage created from pixels)
        // into a pipeline that resizes them and classifies them, without ever
        // writing them to disk and without using LoadImages.
        public static void Example()
        {
            var mlContext = new MLContext(seed: 1);

            // The pipeline starts directly from the MLImage column. There is no
            // LoadImages step, because the images are already loaded.
            // ResizeImages brings every image to the same size, so the size of the
            // incoming images does not matter. ExtractPixels turns the resized
            // images into the numeric feature vector the trainer expects.
            var pipeline = mlContext.Transforms.ResizeImages(
                    outputColumnName: "ResizedImage",
                    imageWidth: 4,
                    imageHeight: 4,
                    inputColumnName: nameof(InputData.Image))
                .Append(mlContext.Transforms.ExtractPixels(
                    outputColumnName: "Features",
                    inputColumnName: "ResizedImage"))
                .Append(mlContext.Transforms.Conversion.MapValueToKey(
                    outputColumnName: "LabelKey",
                    inputColumnName: nameof(InputData.Label)))
                .Append(mlContext.MulticlassClassification.Trainers
                    .LbfgsMaximumEntropy(
                        labelColumnName: "LabelKey",
                        featureColumnName: "Features"))
                .Append(mlContext.Transforms.Conversion.MapKeyToValue(
                    outputColumnName: nameof(OutputData.PredictedLabel),
                    inputColumnName: "PredictedLabel"));

            // Build a few training images in memory. Here they are created from
            // raw pixels; images that arrive as encoded bytes (PNG, JPEG, ...)
            // can be wrapped with MLImage.CreateFromStream(new MemoryStream(bytes)).
            // Both kinds end up as MLImage and are used the same way.
            var trainingData = new[]
            {
                new InputData(CreateSolidImage(8, 8, 255, 0, 0), "red"),
                new InputData(CreateSolidImage(6, 9, 250, 10, 10), "red"),
                new InputData(CreateSolidImage(8, 8, 0, 0, 255), "blue"),
                new InputData(CreateSolidImage(9, 6, 10, 10, 250), "blue"),
            };

            // LoadFromEnumerable reads the MLImage objects straight from memory.
            var trainingDataView = mlContext.Data.LoadFromEnumerable(trainingData);

            var model = pipeline.Fit(trainingDataView);

            // Predict on a new image that is again only in memory.
            var predictionEngine = mlContext.Model
                .CreatePredictionEngine<InputData, OutputData>(model);

            using (var newImage = CreateSolidImage(12, 7, 255, 20, 20))
            {
                var prediction = predictionEngine.Predict(
                    new InputData(newImage, label: null));
                Console.WriteLine($"Predicted label: {prediction.PredictedLabel}");
            }

            // Expected output:
            //   Predicted label: red

            foreach (var item in trainingData)
                item.Image.Dispose();
        }

        // Creates a solid color image from raw Bgra32 pixels held in memory.
        private static MLImage CreateSolidImage(int width, int height, byte red,
            byte green, byte blue)
        {
            var pixels = new byte[width * height * 4];
            for (int i = 0; i < pixels.Length; i += 4)
            {
                pixels[i] = blue;
                pixels[i + 1] = green;
                pixels[i + 2] = red;
                pixels[i + 3] = 255;
            }

            return MLImage.CreateFromPixels(width, height, MLPixelFormat.Bgra32,
                pixels);
        }

        private class InputData
        {
            // An MLImage column in a C# class needs the ImageType attribute,
            // otherwise ML.NET cannot map the property to an image column. The
            // size given here is not used to resize anything: because the
            // pipeline resizes the images with ResizeImages, the real size of
            // each image can differ from these values.
            [ImageType(1, 1)]
            public MLImage Image { get; set; }

            public string Label { get; set; }

            public InputData()
            {
            }

            public InputData(MLImage image, string label)
            {
                Image = image;
                Label = label;
            }
        }

        private class OutputData
        {
            public string PredictedLabel { get; set; }
        }
    }
}
