// Licensed to the .NET Foundation under one or more agreements.
// The .NET Foundation licenses this file to you under the MIT license.
// See the LICENSE file in the project root for more information.

using System;
using System.Data;
using System.Data.SqlClient;
using System.Data.SQLite;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using Microsoft.ML.Data;
using Microsoft.ML.RunTests;
using Microsoft.ML.TestFramework;
using Microsoft.ML.TestFramework.Attributes;
using Microsoft.ML.TestFrameworkCommon;
using Xunit;
using Xunit.Abstractions;

namespace Microsoft.ML.Tests
{
    [CollectionDefinition(nameof(NoParallelizationDefinition), DisableParallelization = true)]
    public class NoParallelizationDefinition { }
    [Collection(nameof(NoParallelizationDefinition))]
    public class DatabaseLoaderTests : BaseTestClass
    {
        private string _temporaryDatabaseName;
        private string _temporaryDatabaseDirectory;

        public DatabaseLoaderTests(ITestOutputHelper output)
            : base(output)
        {
        }

        protected override void Cleanup()
        {
            try
            {
                if (_temporaryDatabaseName == null)
                    return;

#pragma warning disable CS0618 // 'SqlConnection' is obsolete: 'Use the Microsoft.Data.SqlClient package instead.'
                SqlConnection.ClearAllPools();

                try
                {
                    using (var connection = new SqlConnection(@"Data Source=(LocalDB)\MSSQLLocalDB;Database=master;Integrated Security=True;Connect Timeout=120"))
                    using (var command = connection.CreateCommand())
                    {
                        command.CommandText = $@"
IF DB_ID(@databaseName) IS NOT NULL
BEGIN
    ALTER DATABASE [{_temporaryDatabaseName}] SET SINGLE_USER WITH ROLLBACK IMMEDIATE;
    DROP DATABASE [{_temporaryDatabaseName}];
END";
                        command.Parameters.Add("@databaseName", SqlDbType.NVarChar, 128).Value = _temporaryDatabaseName;
                        connection.Open();
                        command.ExecuteNonQuery();
                    }
                }
                finally
                {
                    SqlConnection.ClearAllPools();
                }
            }
            catch (SqlException ex)
            {
                Output.WriteLine($"Failed to drop temporary LocalDB database '{_temporaryDatabaseName}': {ex}");
            }
#pragma warning restore CS0618 // 'SqlConnection' is obsolete: 'Use the Microsoft.Data.SqlClient package instead.'
            finally
            {
                try
                {
                    if (_temporaryDatabaseDirectory != null && Directory.Exists(_temporaryDatabaseDirectory))
                        Directory.Delete(_temporaryDatabaseDirectory, recursive: true);
                }
                catch (IOException ex)
                {
                    Output.WriteLine($"Failed to delete temporary LocalDB directory '{_temporaryDatabaseDirectory}': {ex}");
                }
                catch (UnauthorizedAccessException ex)
                {
                    Output.WriteLine($"Failed to delete temporary LocalDB directory '{_temporaryDatabaseDirectory}': {ex}");
                }
                finally
                {
                    base.Cleanup();
                }
            }
        }

        [LightGBMFact]
        public void IrisLightGbm()
        {
            DatabaseSource dbs = GetIrisDatabaseSource("SELECT * FROM {0}");
            IrisLightGbmImpl(dbs);
        }

        [LightGBMFact]
        public void IrisLightGbmWithTimeout()
        {
            if (!RuntimeInformation.IsOSPlatform(OSPlatform.Windows)) //sqlite does not have built-in command for sleep
                return;
            DatabaseSource dbs = GetIrisDatabaseSource("WAITFOR DELAY '00:00:01'; SELECT * FROM {0}", 1);
            var ex = Assert.Throws<System.Reflection.TargetInvocationException>(() => IrisLightGbmImpl(dbs));
            Assert.Contains("Timeout", ex.InnerException.Message);
        }

        private void IrisLightGbmImpl(DatabaseSource dbs)
        {
            var mlContext = new MLContext(seed: 1);

            var loaderColumns = new DatabaseLoader.Column[]
            {
                new DatabaseLoader.Column() { Name = "Label", Type = DbType.Int32 },
                new DatabaseLoader.Column() { Name = "SepalLength", Type = DbType.Single },
                new DatabaseLoader.Column() { Name = "SepalWidth", Type = DbType.Single },
                new DatabaseLoader.Column() { Name = "PetalLength", Type = DbType.Single },
                new DatabaseLoader.Column() { Name = "PetalWidth", Type = DbType.Single }
            };

            var loader = mlContext.Data.CreateDatabaseLoader(loaderColumns);

            var trainingData = loader.Load(dbs);

            IEstimator<ITransformer> pipeline = mlContext.Transforms.Conversion.MapValueToKey("Label")
                .Append(mlContext.Transforms.Concatenate("Features", "SepalLength", "SepalWidth", "PetalLength", "PetalWidth"))
                .AppendCacheCheckpoint(mlContext)
                .Append(mlContext.MulticlassClassification.Trainers.LightGbm())
                .Append(mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

            var model = pipeline.Fit(trainingData);

            var engine = mlContext.Model.CreatePredictionEngine<IrisData, IrisPrediction>(model);

            Assert.Equal(0, engine.Predict(new IrisData()
            {
                SepalLength = 4.5f,
                SepalWidth = 5.6f,
                PetalLength = 0.5f,
                PetalWidth = 0.5f,
            }).PredictedLabel);

            Assert.Equal(1, engine.Predict(new IrisData()
            {
                SepalLength = 4.9f,
                SepalWidth = 2.4f,
                PetalLength = 3.3f,
                PetalWidth = 1.0f,
            }).PredictedLabel);
        }

        [LightGBMFact]
        public void IrisLightGbmWithLoadColumnName()
        {
            var mlContext = new MLContext(seed: 1);

            var loader = mlContext.Data.CreateDatabaseLoader<IrisDataWithLoadColumnName>();

            var trainingData = loader.Load(GetIrisDatabaseSource("SELECT Label as [My Label], SepalLength, SepalWidth, PetalLength, PetalWidth FROM {0}"));

            IEstimator<ITransformer> pipeline = mlContext.Transforms.Conversion.MapValueToKey("Label")
                .Append(mlContext.Transforms.Concatenate("Features", "SepalLength", "SepalWidth", "PetalLength", "PetalWidth"))
                .AppendCacheCheckpoint(mlContext)
                .Append(mlContext.MulticlassClassification.Trainers.LightGbm())
                .Append(mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

            var model = pipeline.Fit(trainingData);

            var engine = mlContext.Model.CreatePredictionEngine<IrisData, IrisPrediction>(model);

            Assert.Equal(0, engine.Predict(new IrisData()
            {
                SepalLength = 4.5f,
                SepalWidth = 5.6f,
                PetalLength = 0.5f,
                PetalWidth = 0.5f,
            }).PredictedLabel);

            Assert.Equal(1, engine.Predict(new IrisData()
            {
                SepalLength = 4.9f,
                SepalWidth = 2.4f,
                PetalLength = 3.3f,
                PetalWidth = 1.0f,
            }).PredictedLabel);
        }

        [LightGBMFact]
        public void IrisVectorLightGbm()
        {
            var mlContext = new MLContext(seed: 1);

            var loader = mlContext.Data.CreateDatabaseLoader<IrisVectorData>();

            var trainingData = loader.Load(GetIrisDatabaseSource("SELECT * FROM {0}"));

            IEstimator<ITransformer> pipeline = mlContext.Transforms.Conversion.MapValueToKey("Label")
                .Append(mlContext.Transforms.Concatenate("Features", "SepalInfo", "PetalInfo"))
                .AppendCacheCheckpoint(mlContext)
                .Append(mlContext.MulticlassClassification.Trainers.LightGbm())
                .Append(mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

            var model = pipeline.Fit(trainingData);

            var engine = mlContext.Model.CreatePredictionEngine<IrisVectorData, IrisPrediction>(model);

            Assert.Equal(0, engine.Predict(new IrisVectorData()
            {
                SepalInfo = new float[] { 4.5f, 5.6f },
                PetalInfo = new float[] { 0.5f, 0.5f },
            }).PredictedLabel);

            Assert.Equal(1, engine.Predict(new IrisVectorData()
            {
                SepalInfo = new float[] { 4.9f, 2.4f },
                PetalInfo = new float[] { 3.3f, 1.0f },
            }).PredictedLabel);
        }

        [LightGBMFact]
        public void IrisVectorLightGbmWithLoadColumnName()
        {
            var mlContext = new MLContext(seed: 1);

            var loader = mlContext.Data.CreateDatabaseLoader<IrisVectorDataWithLoadColumnName>();

            var trainingData = loader.Load(GetIrisDatabaseSource("SELECT * FROM {0}"));

            IEstimator<ITransformer> pipeline = mlContext.Transforms.Conversion.MapValueToKey("Label")
                .Append(mlContext.Transforms.Concatenate("Features", "SepalInfo", "PetalInfo"))
                .AppendCacheCheckpoint(mlContext)
                .Append(mlContext.MulticlassClassification.Trainers.LightGbm())
                .Append(mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

            var model = pipeline.Fit(trainingData);

            var engine = mlContext.Model.CreatePredictionEngine<IrisVectorData, IrisPrediction>(model);

            Assert.Equal(0, engine.Predict(new IrisVectorData()
            {
                SepalInfo = new float[] { 4.5f, 5.6f },
                PetalInfo = new float[] { 0.5f, 0.5f },
            }).PredictedLabel);

            Assert.Equal(1, engine.Predict(new IrisVectorData()
            {
                SepalInfo = new float[] { 4.9f, 2.4f },
                PetalInfo = new float[] { 3.3f, 1.0f },
            }).PredictedLabel);
        }

        [X86X64FactAttribute("The SQLite un-managed code, SQLite.interop, only supports x86/x64 architectures.")]
        public void IrisSdcaMaximumEntropy()
        {
            var mlContext = new MLContext(seed: 1);

            var loader = mlContext.Data.CreateDatabaseLoader<IrisData>();

            var trainingData = loader.Load(GetIrisDatabaseSource("SELECT * FROM {0}"));

            var pipeline = mlContext.Transforms.Conversion.MapValueToKey("Label")
                .Append(mlContext.Transforms.Concatenate("Features", "SepalLength", "SepalWidth", "PetalLength", "PetalWidth"))
                .AppendCacheCheckpoint(mlContext)
                .Append(mlContext.MulticlassClassification.Trainers.SdcaMaximumEntropy())
                .Append(mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

            var model = pipeline.Fit(trainingData);

            var engine = mlContext.Model.CreatePredictionEngine<IrisData, IrisPrediction>(model);

            Assert.Equal(0, engine.Predict(new IrisData()
            {
                SepalLength = 4.5f,
                SepalWidth = 5.6f,
                PetalLength = 0.5f,
                PetalWidth = 0.5f,
            }).PredictedLabel);

            Assert.Equal(1, engine.Predict(new IrisData()
            {
                SepalLength = 4.9f,
                SepalWidth = 2.4f,
                PetalLength = 3.3f,
                PetalWidth = 1.0f,
            }).PredictedLabel);
        }

        [X86X64FactAttribute("The SQLite un-managed code, SQLite.interop, only supports x86/x64 architectures.")]
        public void TestLoadDatetimeColumnWithNullValue()
        {
            var connectionString = "DataSource=Dummy;Mode=Memory;Version=3;Timeout=120;Cache=Shared";
            using (var connection = new SQLiteConnection(connectionString))
            {
                connection.Open();
                using (var command = new SQLiteCommand(connection))
                {
                    // Make sure the table doesn't exist.
                    command.CommandText = """
                        BEGIN;
                        DROP TABLE IF EXISTS Datetime;
                        COMMIT;
                        """;
                    command.ExecuteNonQuery();

                    command.CommandText = """
                        BEGIN;
                        CREATE TABLE IF NOT EXISTS Datetime (datetime Datetime NULL);
                        INSERT INTO Datetime VALUES (NULL);
                        INSERT INTO Datetime VALUES ('2018-01-01 00:00:00');
                        COMMIT;
                        """;
                    command.ExecuteNonQuery();
                }
            }
            var mlContext = new MLContext(seed: 1);
            var loader = mlContext.Data.CreateDatabaseLoader(new DatabaseLoader.Column("datetime", DbType.DateTime, 0));
            var source = new DatabaseSource(SQLiteFactory.Instance, connectionString, "SELECT datetime FROM Datetime");
            var data = loader.Load(source);
            var datetimes = data.GetColumn<DateTime>("datetime").ToArray();

            // Convert null value to DateTime.MinValue, aka 0001-01-01 00:00:00
            // This is the default behavior of TextLoader as well.
            Assert.Collection(datetimes,
                datetime => Assert.Equal(DateTime.MinValue, datetime),
                datetime => Assert.Equal(new DateTime(2018, 1, 1, 0, 0, 0), datetime));
        }

        [X86X64FactAttribute("The SQLite un-managed code, SQLite.interop, only supports x86/x64 architectures.")]
        public void SaveToDatabaseSelectedColumns()
        {
            var mlContext = new MLContext(seed: 1);
            var rows = new[]
            {
                new PredictionRow { Score = 0.5f, Name = "alpha", Count = 1 },
                new PredictionRow { Score = 1.5f, Name = "beta", Count = 2 },
                new PredictionRow { Score = 2.5f, Name = "gamma", Count = 3 },
            };
            var data = mlContext.Data.LoadFromEnumerable(rows);

            using (var connection = new SQLiteConnection("Data Source=:memory:"))
            {
                connection.Open();
                using (var command = connection.CreateCommand())
                {
                    command.CommandText = "CREATE TABLE Predictions (Score REAL, Name TEXT)";
                    command.ExecuteNonQuery();
                }

                // Only Score and Name are saved; Count is left out. Batch size 2 with 3 rows
                // exercises both a full batch and the partial final batch.
                long written = mlContext.Data.SaveToDatabase(data, connection, "Predictions",
                    new[] { "Score", "Name" }, batchSize: 2);
                Assert.Equal(3, written);

                using (var command = connection.CreateCommand())
                {
                    command.CommandText = "SELECT Score, Name FROM Predictions ORDER BY Score";
                    using (var reader = command.ExecuteReader())
                    {
                        Assert.True(reader.Read());
                        Assert.Equal(0.5, reader.GetDouble(0), 6);
                        Assert.Equal("alpha", reader.GetString(1));
                        Assert.True(reader.Read());
                        Assert.Equal(1.5, reader.GetDouble(0), 6);
                        Assert.Equal("beta", reader.GetString(1));
                        Assert.True(reader.Read());
                        Assert.Equal(2.5, reader.GetDouble(0), 6);
                        Assert.Equal("gamma", reader.GetString(1));
                        Assert.False(reader.Read());
                    }
                }
            }
        }

        [X86X64FactAttribute("The SQLite un-managed code, SQLite.interop, only supports x86/x64 architectures.")]
        public void SaveToDatabaseExpandsVectorColumn()
        {
            var mlContext = new MLContext(seed: 1);
            var rows = new[]
            {
                new VectorRow { Vector = new float[] { 1f, 2f } },
                new VectorRow { Vector = new float[] { 3f, 4f } },
            };
            var data = mlContext.Data.LoadFromEnumerable(rows);

            using (var connection = new SQLiteConnection("Data Source=:memory:"))
            {
                connection.Open();
                using (var command = connection.CreateCommand())
                {
                    command.CommandText = "CREATE TABLE Vectors (Vector_0 REAL, Vector_1 REAL)";
                    command.ExecuteNonQuery();
                }

                long written = mlContext.Data.SaveToDatabase(data, connection, "Vectors", new[] { "Vector" });
                Assert.Equal(2, written);

                using (var command = connection.CreateCommand())
                {
                    command.CommandText = "SELECT Vector_0, Vector_1 FROM Vectors ORDER BY Vector_0";
                    using (var reader = command.ExecuteReader())
                    {
                        Assert.True(reader.Read());
                        Assert.Equal(1.0, reader.GetDouble(0), 6);
                        Assert.Equal(2.0, reader.GetDouble(1), 6);
                        Assert.True(reader.Read());
                        Assert.Equal(3.0, reader.GetDouble(0), 6);
                        Assert.Equal(4.0, reader.GetDouble(1), 6);
                        Assert.False(reader.Read());
                    }
                }
            }
        }

        [X86X64FactAttribute("The SQLite un-managed code, SQLite.interop, only supports x86/x64 architectures.")]
        public void SaveToDatabaseWithProviderFactory()
        {
            var mlContext = new MLContext(seed: 1);
            var rows = new[] { new PredictionRow { Score = 0.25f, Name = "only", Count = 7 } };
            var data = mlContext.Data.LoadFromEnumerable(rows);

            string dbPath = Path.Combine(Path.GetTempPath(), "mlnet_savetodb_" + Guid.NewGuid().ToString("N") + ".sqlite");
            string connectionString = $"Data Source={dbPath}";
            try
            {
                using (var connection = SQLiteFactory.Instance.CreateConnection())
                {
                    connection.ConnectionString = connectionString;
                    connection.Open();
                    using (var command = connection.CreateCommand())
                    {
                        command.CommandText = "CREATE TABLE Predictions (Score REAL, Name TEXT, Count INTEGER)";
                        command.ExecuteNonQuery();
                    }
                }

                // No column list: all non-hidden columns are saved.
                long written = mlContext.Data.SaveToDatabase(data, SQLiteFactory.Instance, connectionString, "Predictions");
                Assert.Equal(1, written);

                using (var connection = SQLiteFactory.Instance.CreateConnection())
                {
                    connection.ConnectionString = connectionString;
                    connection.Open();
                    using (var command = connection.CreateCommand())
                    {
                        command.CommandText = "SELECT Score, Name, Count FROM Predictions";
                        using (var reader = command.ExecuteReader())
                        {
                            Assert.True(reader.Read());
                            Assert.Equal(0.25, reader.GetDouble(0), 6);
                            Assert.Equal("only", reader.GetString(1));
                            Assert.Equal(7, reader.GetInt32(2));
                            Assert.False(reader.Read());
                        }
                    }
                }
            }
            finally
            {
                if (File.Exists(dbPath))
                    File.Delete(dbPath);
            }
        }

        [X86X64FactAttribute("The SQLite un-managed code, SQLite.interop, only supports x86/x64 architectures.")]
        public void SaveToDatabaseUnknownColumnThrows()
        {
            var mlContext = new MLContext(seed: 1);
            var data = mlContext.Data.LoadFromEnumerable(new[] { new PredictionRow { Score = 1f, Name = "a", Count = 1 } });

            using (var connection = new SQLiteConnection("Data Source=:memory:"))
            {
                connection.Open();
                using (var command = connection.CreateCommand())
                {
                    command.CommandText = "CREATE TABLE Predictions (Score REAL)";
                    command.ExecuteNonQuery();
                }

                Assert.ThrowsAny<Exception>(() =>
                    mlContext.Data.SaveToDatabase(data, connection, "Predictions", new[] { "NoSuchColumn" }));
                Assert.ThrowsAny<Exception>(() =>
                    mlContext.Data.SaveToDatabase(data, connection, "Predictions", new[] { "Score", "Score" }));
            }
        }

        public class PredictionRow
        {
            public float Score;
            public string Name;
            public int Count;
        }

        public class VectorRow
        {
            [VectorType(2)]
            public float[] Vector;
        }

        /// <summary>
        /// Non-Windows builds do not support SqlClientFactory/MSSQL databases. Hence, an equivalent
        /// SQLite database is used on Linux and MacOS builds.
        /// </summary>
        /// <returns>Return the appropiate Iris DatabaseSource according to build OS.</returns>
        private DatabaseSource GetIrisDatabaseSource(string command, int commandTimeoutInSeconds = 30)
        {
            if (RuntimeInformation.IsOSPlatform(OSPlatform.Windows))
#pragma warning disable CS0618 // 'SqlClientFactory' is obsolete: 'Use the Microsoft.Data.SqlClient package instead.'
                return new DatabaseSource(
                    SqlClientFactory.Instance,
                    GetMSSQLConnectionString(TestDatasets.irisDb.name),
                    String.Format(command, $@"""{TestDatasets.irisDb.trainFilename}"""),
                    commandTimeoutInSeconds);
            else
                return new DatabaseSource(
                    SQLiteFactory.Instance,
                    GetSQLiteConnectionString(TestDatasets.irisDbSQLite.name),
                    String.Format(command, TestDatasets.irisDbSQLite.trainFilename),
                    commandTimeoutInSeconds);
#pragma warning restore CS0618 // 'SqlClientFactory' is obsolete: 'Use the Microsoft.Data.SqlClient package instead.'
        }

        private string GetMSSQLConnectionString(string databaseName)
        {
            var sourceDirectory = Path.GetFullPath("TestDatabases");
            var databaseId = Guid.NewGuid().ToString("N");
            _temporaryDatabaseName = $"{databaseName}_{databaseId}";
            _temporaryDatabaseDirectory = Path.Combine(Path.GetTempPath(), "Microsoft.ML.Tests", databaseId);
            Directory.CreateDirectory(_temporaryDatabaseDirectory);

            // LocalDB may modify database files when attaching them, so use writable copies of the packaged test data.
            var databaseFile = Path.Combine(_temporaryDatabaseDirectory, $"{databaseName}.mdf");
            File.Copy(Path.Combine(sourceDirectory, $"{databaseName}.mdf"), databaseFile);
            File.SetAttributes(databaseFile, FileAttributes.Normal);

            var logFile = Path.Combine(_temporaryDatabaseDirectory, $"{databaseName}_log.ldf");
            File.Copy(Path.Combine(sourceDirectory, $"{databaseName}_log.ldf"), logFile);
            File.SetAttributes(logFile, FileAttributes.Normal);

            return $@"Data Source=(LocalDB)\MSSQLLocalDB;AttachDbFilename={databaseFile};Database={_temporaryDatabaseName};Integrated Security=True;Connect Timeout=120";
        }

        private string GetSQLiteConnectionString(string databaseName)
        {
            var databaseFile = Path.GetFullPath(Path.Combine("TestDatabases", $"{databaseName}.sqlite"));
            return $@"Data Source={databaseFile};Version=3;Read Only=True;Timeout=120;";
        }

        public class IrisData
        {
            public int Label;

            public float SepalLength;

            public float SepalWidth;

            public float PetalLength;

            public float PetalWidth;
        }

        public class IrisDataWithLoadColumnName
        {
            [LoadColumnName("My Label")]
            [ColumnName("Label")]
            public int Kind;

            public float SepalLength;

            public float SepalWidth;

            public float PetalLength;

            public float PetalWidth;
        }

        public class IrisVectorData
        {
            [LoadColumn(0)]
            public int Label;

            [LoadColumn(1, 2)]
            [VectorType(2)]
            public float[] SepalInfo;

            [LoadColumn(3, 4)]
            [VectorType(2)]
            public float[] PetalInfo;
        }

        public class IrisVectorDataWithLoadColumnName
        {
            [LoadColumnName("Label")]
            public int Label;

            [LoadColumnName("SepalLength", "SepalWidth")]
            [VectorType(2)]
            public float[] SepalInfo;

            [LoadColumnName("PetalLength", "PetalWidth")]
            [VectorType(2)]
            public float[] PetalInfo;
        }

        public class IrisPrediction
        {
            public int PredictedLabel;

            public float[] Score;
        }
    }
}
