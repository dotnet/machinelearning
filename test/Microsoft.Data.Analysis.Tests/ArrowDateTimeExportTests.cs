// Licensed to the .NET Foundation under one or more agreements.
// The .NET Foundation licenses this file to you under the MIT license.
// See the LICENSE file in the project root for more information.

using System;
using System.Collections.Generic;
using System.Linq;
using Apache.Arrow;
using Microsoft.ML.TestFramework;
using Xunit;
using Xunit.Abstractions;

namespace Microsoft.Data.Analysis.Tests
{
    public sealed class ArrowDateTimeExportTests : BaseTestClass
    {
        public ArrowDateTimeExportTests(ITestOutputHelper output) : base(output, true)
        {
        }

        [Fact]
        public void ExportedDate64LengthMatchesRecordBatchLength()
        {
            var first = new DateTime(2026, 12, 17, 0, 0, 0, DateTimeKind.Utc);
            var column = new ChunkedDateTimeColumn(new DateTime?[] { first, null, first.AddDays(2) });

            using var batch = new DataFrame(column).ToArrowRecordBatches().First();
            var dates = Assert.IsType<Date64Array>(Assert.Single(batch.Arrays));

            Assert.Equal(2, batch.Length);
            Assert.Equal(batch.Length, dates.Length);
            Assert.Equal(first, dates.GetDateTime(0));
            Assert.Null(dates.GetDateTime(1));
        }

        [Fact]
        public void Date64SliceExportsRequestedValuesAndValidity()
        {
            var first = new DateTime(2026, 12, 17, 0, 0, 0, DateTimeKind.Utc);
            var column = new ChunkedDateTimeColumn(new DateTime?[] { first, null, first.AddDays(2) });

            using var dates = column.Slice(1, 2);

            Assert.Equal(2, dates.Length);
            Assert.Equal(1, dates.NullCount);
            Assert.Null(dates.GetDateTime(0));
            Assert.Equal(first.AddDays(2), dates.GetDateTime(1));
        }

        private sealed class ChunkedDateTimeColumn : DateTimeDataFrameColumn
        {
            public ChunkedDateTimeColumn(IEnumerable<DateTime?> values) : base("Dates", values)
            {
            }

            protected override int GetMaxRecordBatchLength(long startIndex) => Math.Min(2, base.GetMaxRecordBatchLength(startIndex));

            public Date64Array Slice(int start, int count) => (Date64Array)ToArrowArray(start, count);
        }
    }
}
