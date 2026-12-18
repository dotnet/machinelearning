// Licensed to the .NET Foundation under one or more agreements.
// The .NET Foundation licenses this file to you under the MIT license.
// See the LICENSE file in the project root for more information.

using System;
using System.Collections.Generic;
using System.Data;
using System.Data.Common;
using System.Linq;
using System.Text;
using Microsoft.ML.Data;
using Microsoft.ML.Internal.Utilities;
using Microsoft.ML.Runtime;

namespace Microsoft.ML.Data
{
    /// <summary>
    /// Streams rows from an <see cref="IDataView"/> into a database table using parameterized
    /// <c>INSERT</c> statements, one statement per batch. The destination table must already
    /// exist; creating it is provider-specific and left to the caller.
    /// </summary>
    [BestFriend]
    internal static class DatabaseSaver
    {
        internal const int DefaultBatchSize = 100;

        // Conservative cap on the number of parameters in a single INSERT statement.
        // SQL Server, the most restrictive common provider, allows 2100 parameters.
        private const int MaxParametersPerBatch = 1000;

        /// <summary>
        /// A single destination column: one scalar column, or one slot of an expanded vector column.
        /// </summary>
        private sealed class TargetColumn
        {
            public string Name;
            public DbType DbType;
            public DataViewSchema.Column Source;
            public int SlotIndex; // -1 for scalar columns.
            public PrimitiveDataViewType ItemType;
        }

        private abstract class ValueReader
        {
            public abstract object ReadBoxed();
        }

        private sealed class ScalarValueReader<T> : ValueReader
        {
            private readonly ValueGetter<T> _getter;
            private T _value;

            public ScalarValueReader(DataViewRowCursor cursor, DataViewSchema.Column column)
            {
                _getter = cursor.GetGetter<T>(column);
            }

            public override object ReadBoxed()
            {
                _getter(ref _value);
                return Convert(_value);
            }

            internal static object Convert(T value)
            {
                if (typeof(T) == typeof(ReadOnlyMemory<char>))
                    return ((ReadOnlyMemory<char>)(object)value).ToString();
                return (object)value;
            }
        }

        private sealed class VectorValueReader<T> : ValueReader
        {
            private readonly ValueGetter<VBuffer<T>> _getter;
            private VBuffer<T> _value;
            private readonly int _slotIndex;

            public VectorValueReader(DataViewRowCursor cursor, DataViewSchema.Column column, int slotIndex)
            {
                _getter = cursor.GetGetter<VBuffer<T>>(column);
                _slotIndex = slotIndex;
            }

            public override object ReadBoxed()
            {
                _getter(ref _value);
                if (_value.IsDense)
                {
                    var values = _value.GetValues();
                    return ScalarValueReader<T>.Convert(_slotIndex < values.Length ? values[_slotIndex] : default(T));
                }

                var indices = _value.GetIndices();
                var vals = _value.GetValues();
                for (int i = 0; i < indices.Length; i++)
                {
                    if (indices[i] == _slotIndex)
                        return ScalarValueReader<T>.Convert(vals[i]);
                }
                return ScalarValueReader<T>.Convert(default(T));
            }
        }

        /// <summary>
        /// Saves <paramref name="data"/> to <paramref name="tableName"/> on the already-created
        /// <paramref name="connection"/>. The connection is opened if it is not already open, but
        /// it is never closed or disposed; ownership (and any transaction) stays with the caller.
        /// </summary>
        /// <returns>The number of rows written.</returns>
        public static long Save(IChannel ch, IDataView data, DbConnection connection, string tableName,
            IEnumerable<string> columnNames, int batchSize)
        {
            Contracts.CheckValue(ch, nameof(ch));
            Contracts.CheckValue(data, nameof(data));
            Contracts.CheckValue(connection, nameof(connection));
            Contracts.CheckNonEmpty(tableName, nameof(tableName));
            Contracts.CheckUserArg(batchSize > 0, nameof(batchSize), "Batch size must be positive");

            var targets = ResolveTargets(ch, data, columnNames);
            Contracts.Check(targets.Count > 0, "No columns to save");

            string quotedTable = QuoteQualifiedName(tableName);
            string quotedColumns = string.Join(", ", targets.Select(t => QuoteIdentifier(t.Name)));

            int rowsPerBatch = Math.Max(1, Math.Min(batchSize, MaxParametersPerBatch / targets.Count));

            if (connection.State != ConnectionState.Open)
                connection.Open();

            long total = 0;
            using (var cursor = data.GetRowCursor(targets.Select(t => t.Source).Distinct().ToList()))
            {
                var readers = CreateReaders(cursor, targets);

                // Buffer at most one batch of rows, so arbitrarily large views stream
                // through the cursor without materializing the whole dataset.
                var batch = new List<object[]>(rowsPerBatch);
                while (cursor.MoveNext())
                {
                    var row = new object[targets.Count];
                    for (int i = 0; i < targets.Count; i++)
                        row[i] = readers[i].ReadBoxed() ?? DBNull.Value;
                    batch.Add(row);
                    total++;

                    if (batch.Count == rowsPerBatch)
                    {
                        ExecuteBatch(connection, quotedTable, quotedColumns, targets, batch);
                        batch.Clear();
                    }
                }

                if (batch.Count > 0)
                    ExecuteBatch(connection, quotedTable, quotedColumns, targets, batch);
            }

            if (total == 0)
                ch.Warning(MessageSensitivity.None, "Wrote zero rows of data!");
            else
                ch.Info(MessageSensitivity.None, "Wrote {0} rows to table '{1}'", total, tableName);

            return total;
        }

        private static void ExecuteBatch(DbConnection connection, string quotedTable, string quotedColumns,
            List<TargetColumn> targets, List<object[]> batch)
        {
            using (var command = connection.CreateCommand())
            {
                command.CommandText = BuildInsertCommand(quotedTable, quotedColumns, targets.Count, batch.Count);
                for (int row = 0; row < batch.Count; row++)
                {
                    for (int col = 0; col < targets.Count; col++)
                    {
                        var parameter = command.CreateParameter();
                        parameter.ParameterName = "@p" + (row * targets.Count + col);
                        parameter.DbType = targets[col].DbType;
                        parameter.Value = batch[row][col];
                        command.Parameters.Add(parameter);
                    }
                }
                command.ExecuteNonQuery();
            }
        }

        private static List<TargetColumn> ResolveTargets(IChannel ch, IDataView data, IEnumerable<string> columnNames)
        {
            var schema = data.Schema;
            bool explicitColumns = columnNames != null;
            var sources = new List<DataViewSchema.Column>();

            if (explicitColumns)
            {
                var names = columnNames.ToList();
                Contracts.CheckUserArg(names.Count > 0, nameof(columnNames), "At least one column name must be specified");
                var seenIndices = new HashSet<int>();
                foreach (var name in names)
                {
                    Contracts.CheckNonEmpty(name, nameof(columnNames));
                    var column = schema.GetColumnOrNull(name);
                    if (column == null)
                        throw Contracts.ExceptParam(nameof(columnNames), "Column '{0}' not found in the data view schema", name);
                    if (!seenIndices.Add(column.Value.Index))
                        throw Contracts.ExceptParam(nameof(columnNames), "Column '{0}' is specified more than once", name);
                    sources.Add(column.Value);
                }
            }
            else
            {
                for (int i = 0; i < schema.Count; i++)
                {
                    if (!schema[i].IsHidden)
                        sources.Add(schema[i]);
                }
            }

            var targets = new List<TargetColumn>();
            var targetNames = new HashSet<string>(StringComparer.Ordinal);
            foreach (var source in sources)
            {
                if (!TryAddTargets(source, targets, targetNames))
                {
                    if (explicitColumns)
                        throw Contracts.ExceptUserArg(nameof(columnNames),
                            "Column '{0}' of type '{1}' cannot be saved to a database table. Only scalar columns and known-size vector columns of a standard scalar or key type are supported; select its individual columns instead.", source.Name, source.Type);
                    ch.Info(MessageSensitivity.Schema, "The column '{0}' will not be written as it has an unsavable column type.", source.Name);
                }
            }
            return targets;
        }

        private static bool TryAddTargets(DataViewSchema.Column source,
            List<TargetColumn> targets, HashSet<string> targetNames)
        {
            var itemType = source.Type.GetItemType() as PrimitiveDataViewType;
            if (itemType == null || source.Type is RowIdDataViewType || itemType is RowIdDataViewType)
                return false;
            if (!itemType.IsStandardScalar() && !(itemType is KeyDataViewType))
                return false;

            var dbType = GetDbType(itemType);
            if (source.Type is VectorDataViewType vectorType)
            {
                if (!vectorType.IsKnownSize || vectorType.Size <= 0)
                    return false;
                var slotNames = GetSlotNames(source, vectorType.Size);
                for (int i = 0; i < vectorType.Size; i++)
                {
                    string name = slotNames != null && !string.IsNullOrEmpty(slotNames[i]) ? slotNames[i] : $"{source.Name}_{i}";
                    if (!targetNames.Add(name))
                        throw Contracts.Except("Duplicate destination column name '{0}' produced for column '{1}'", name, source.Name);
                    targets.Add(new TargetColumn { Name = name, DbType = dbType, Source = source, SlotIndex = i, ItemType = itemType });
                }
                return true;
            }

            if (!targetNames.Add(source.Name))
                throw Contracts.Except("Duplicate destination column name '{0}'", source.Name);
            targets.Add(new TargetColumn { Name = source.Name, DbType = dbType, Source = source, SlotIndex = -1, ItemType = itemType });
            return true;
        }

        private static string[] GetSlotNames(DataViewSchema.Column column, int size)
        {
            var slotNamesType = column.Annotations.Schema.GetColumnOrNull(AnnotationUtils.Kinds.SlotNames)?.Type as VectorDataViewType;
            if (slotNamesType == null || !slotNamesType.IsKnownSize || slotNamesType.Size != size || !(slotNamesType.ItemType is TextDataViewType))
                return null;

            VBuffer<ReadOnlyMemory<char>> slotNames = default;
            column.Annotations.GetValue(AnnotationUtils.Kinds.SlotNames, ref slotNames);
            if (slotNames.Length != size)
                return null;

            var names = new string[size];
            var values = slotNames.GetValues();
            if (slotNames.IsDense)
            {
                for (int i = 0; i < size; i++)
                    names[i] = values[i].ToString();
            }
            else
            {
                var indices = slotNames.GetIndices();
                for (int i = 0; i < values.Length; i++)
                    names[indices[i]] = values[i].ToString();
            }
            return names;
        }

        private static DbType GetDbType(PrimitiveDataViewType itemType)
        {
            if (itemType is TextDataViewType)
                return DbType.String;
            if (itemType is BooleanDataViewType)
                return DbType.Boolean;
            if (itemType is DateTimeDataViewType)
                return DbType.DateTime;
            if (itemType is DateTimeOffsetDataViewType)
                return DbType.DateTimeOffset;
            if (itemType is TimeSpanDataViewType)
                return DbType.Time;
            return itemType.GetRawKind().ToDbType();
        }

        private static ValueReader[] CreateReaders(DataViewRowCursor cursor, List<TargetColumn> targets)
        {
            var readers = new ValueReader[targets.Count];
            for (int i = 0; i < targets.Count; i++)
            {
                var target = targets[i];
                if (target.SlotIndex < 0)
                {
                    var type = typeof(ScalarValueReader<>).MakeGenericType(target.ItemType.RawType);
                    readers[i] = (ValueReader)Activator.CreateInstance(type, cursor, target.Source);
                }
                else
                {
                    var type = typeof(VectorValueReader<>).MakeGenericType(target.ItemType.RawType);
                    readers[i] = (ValueReader)Activator.CreateInstance(type, cursor, target.Source, target.SlotIndex);
                }
            }
            return readers;
        }

        private static string BuildInsertCommand(string quotedTable, string quotedColumns, int columnCount, int rowCount)
        {
            var sb = new StringBuilder();
            sb.Append("INSERT INTO ").Append(quotedTable).Append(" (").Append(quotedColumns).Append(") VALUES ");
            for (int row = 0; row < rowCount; row++)
            {
                if (row > 0)
                    sb.Append(", ");
                sb.Append('(');
                for (int col = 0; col < columnCount; col++)
                {
                    if (col > 0)
                        sb.Append(", ");
                    sb.Append("@p").Append(row * columnCount + col);
                }
                sb.Append(')');
            }
            return sb.ToString();
        }

        internal static string QuoteIdentifier(string identifier)
        {
            Contracts.CheckNonEmpty(identifier, nameof(identifier));
            return "\"" + identifier.Replace("\"", "\"\"") + "\"";
        }

        internal static string QuoteQualifiedName(string tableName)
        {
            var parts = tableName.Split('.');
            foreach (var part in parts)
                Contracts.CheckNonEmpty(part.Trim(), nameof(tableName));
            return string.Join(".", parts.Select(part => QuoteIdentifier(part.Trim())));
        }
    }
}
