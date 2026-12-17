// Licensed to the .NET Foundation under one or more agreements.
// The .NET Foundation licenses this file to you under the MIT license.
// See the LICENSE file in the project root for more information.

using System.IO;
using Microsoft.ML.Runtime;
using Microsoft.ML.TestFramework;
using Xunit;
using Xunit.Abstractions;

namespace Microsoft.ML.RunTests;

public class AssemblyLoadingUtilsTests : BaseTestClass
{
    public AssemblyLoadingUtilsTests(ITestOutputHelper output) : base(output)
    {
    }

    [Theory]
    [InlineData("Microsoft.ML.runtests.dll")]
    [InlineData("cosmosClientApi.dll")]
    public void ShouldSkipPathIgnoresFileNameCase(string fileName)
    {
#pragma warning disable CS0618 // AssemblyLoadingUtils is obsolete outside the command-line tools.
        Assert.True(AssemblyLoadingUtils.ShouldSkipPath(Path.Combine("plugins", fileName)));
#pragma warning restore CS0618
    }
}
