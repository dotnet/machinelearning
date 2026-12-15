using System;
using Microsoft.ML;

namespace Samples.Dynamic
{
    public static class NormalizeMeanVarianceMulticolumn
    {
        public static void Example()
        {
            var mlContext = new MLContext();

            // Area is in square meters and age is in years.
            var data = mlContext.Data.LoadFromEnumerable(new[]
            {
                new House { Area = 60, Age = 10 },
                new House { Area = 80, Age = 20 },
                new House { Area = 100, Age = 0 }
            });

            // Give each output a new name to keep the original columns.
            var columns = new[]
            {
                new InputOutputColumnPair(nameof(NormalizedHouse.NormalizedArea),
                    nameof(House.Area)),
                new InputOutputColumnPair(nameof(NormalizedHouse.NormalizedAge),
                    nameof(House.Age))
            };

            // By default, zero stays zero. Set fixZero to false to subtract
            // each column's own mean and divide by its population standard
            // deviation.
            var estimator = mlContext.Transforms.NormalizeMeanVariance(
                columns, fixZero: false);
            var transformed = estimator.Fit(data).Transform(data);
            var rows = mlContext.Data.CreateEnumerable<NormalizedHouse>(
                transformed, reuseRowObject: false);

            Console.WriteLine("Area  Age  NormalizedArea  NormalizedAge");
            foreach (var row in rows)
            {
                Console.WriteLine(FormattableString.Invariant(
                    $"{row.Area,4}  {row.Age,3}  {row.NormalizedArea,14:F2}  {row.NormalizedAge,13:F2}"));
            }

            // The mean area (80) and mean age (10) each map to zero.
            // Expected output:
            // Area  Age  NormalizedArea  NormalizedAge
            //   60   10           -1.22           0.00
            //   80   20            0.00           1.22
            //  100    0            1.22          -1.22
        }

        private class House
        {
            public float Area { get; set; }
            public float Age { get; set; }
        }

        private class NormalizedHouse : House
        {
            public float NormalizedArea { get; set; }
            public float NormalizedAge { get; set; }
        }
    }
}
