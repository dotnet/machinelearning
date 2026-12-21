// Licensed to the .NET Foundation under one or more agreements.
// The .NET Foundation licenses this file to you under the MIT license.
// See the LICENSE file in the project root for more information.

using System;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Threading.Tasks;
using Microsoft.ML.TestFramework;
using Xunit;
using Xunit.Abstractions;

namespace Microsoft.ML.AutoML.Test
{
    public class DatasetUtilTests : BaseTestClass
    {
        private const string ImageSetName = "flower_photos_tiny_set_for_unit_tests";

        public DatasetUtilTests(ITestOutputHelper output) : base(output)
        {
        }

        [Fact]
        public async Task GetFlowersDatasetSharesCompleteManifestWithoutRewritingIt()
        {
            string folder = Path.Combine(OutDir, Path.GetRandomFileName());
            Directory.CreateDirectory(folder);
            try
            {
                CreateArchive(folder, "rose/b.jpg", "daisy/a.jpg", "README.txt");
                var start = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
                var callers = Enumerable.Range(0, 4).Select(index => Task.Run(async () =>
                {
                    await start.Task;
                    string path = DatasetUtil.GetFlowersDataset(folder);
                    return (Path: path, Lines: File.ReadAllLines(path));
                })).ToArray();

                start.SetResult(true);
                var results = await Task.WhenAll(callers);

                string manifest = Path.Combine(folder, "flowers.csv");
                string daisyImage = Path.Combine(folder, ImageSetName, "daisy", "a.jpg");
                string roseImage = Path.Combine(folder, ImageSetName, "rose", "b.jpg");
                Assert.All(results, result =>
                {
                    Assert.Equal(manifest, result.Path);
                    Assert.Equal(new[] { "Label,ImagePath", "daisy," + daisyImage, "rose," + roseImage }, result.Lines);
                });
                Assert.Equal("daisy/a.jpg", File.ReadAllText(daisyImage));
                Assert.Equal("rose/b.jpg", File.ReadAllText(roseImage));

                File.SetLastWriteTimeUtc(manifest, new DateTime(2000, 1, 1, 0, 0, 0, DateTimeKind.Utc));
                DateTime originalWriteTime = File.GetLastWriteTimeUtc(manifest);
                using (File.OpenRead(manifest))
                {
                    Assert.Equal(manifest, DatasetUtil.GetFlowersDataset(folder));
                    Assert.Equal(originalWriteTime, File.GetLastWriteTimeUtc(manifest));
                }
            }
            finally
            {
                Directory.Delete(folder, recursive: true);
            }
        }

        [Fact]
        public void GetFlowersDatasetDoesNotReusePartialExtraction()
        {
            string folder = Path.Combine(OutDir, Path.GetRandomFileName());
            Directory.CreateDirectory(folder);
            try
            {
                CreateArchive(folder, "daisy/a.jpg", "daisy/a.jpg");

                Assert.Throws<IOException>(() => DatasetUtil.GetFlowersDataset(folder));
                Assert.Equal(new[] { Path.Combine(folder, ImageSetName + ".zip") }, Directory.GetFileSystemEntries(folder));

                CreateArchive(folder, "daisy/a.jpg");
                string manifest = DatasetUtil.GetFlowersDataset(folder);
                Assert.Equal(new[] { "Label,ImagePath", "daisy," + Path.Combine(folder, ImageSetName, "daisy", "a.jpg") },
                    File.ReadAllLines(manifest));
            }
            finally
            {
                Directory.Delete(folder, recursive: true);
            }
        }

        private static void CreateArchive(string folder, params string[] entries)
        {
            using (var file = File.Create(Path.Combine(folder, ImageSetName + ".zip")))
            using (var archive = new ZipArchive(file, ZipArchiveMode.Create))
            {
                foreach (string entry in entries)
                {
                    using (var writer = new StreamWriter(archive.CreateEntry(ImageSetName + "/" + entry).Open()))
                        writer.Write(entry);
                }
            }
        }
    }
}
