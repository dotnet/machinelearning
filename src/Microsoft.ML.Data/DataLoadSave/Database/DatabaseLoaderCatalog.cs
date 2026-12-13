// Licensed to the .NET Foundation under one or more agreements.
// The .NET Foundation licenses this file to you under the MIT license.
// See the LICENSE file in the project root for more information.

using System.Collections.Generic;
using System.Data.Common;
using Microsoft.ML.Data;
using Microsoft.ML.Runtime;

namespace Microsoft.ML
{
    /// <summary>
    /// Collection of extension methods for the <see cref="DataOperationsCatalog"/> to read from databases.
    /// </summary>
    public static class DatabaseLoaderCatalog
    {
        /// <summary>Create a database loader <see cref="DatabaseLoader"/>.</summary>
        /// <param name="catalog">The <see cref="DataOperationsCatalog"/> catalog.</param>
        /// <param name="columns">Array of columns <see cref="DatabaseLoader.Column"/> defining the schema.</param>
        public static DatabaseLoader CreateDatabaseLoader(this DataOperationsCatalog catalog,
            params DatabaseLoader.Column[] columns)
        {
            var options = new DatabaseLoader.Options
            {
                Columns = columns,
            };
            return catalog.CreateDatabaseLoader(options);
        }

        /// <summary>Create a database loader <see cref="DatabaseLoader"/>.</summary>
        /// <param name="catalog">The <see cref="DataOperationsCatalog"/> catalog.</param>
        /// <param name="options">Defines the settings of the load operation.</param>
        public static DatabaseLoader CreateDatabaseLoader(this DataOperationsCatalog catalog,
            DatabaseLoader.Options options)
            => new DatabaseLoader(CatalogUtils.GetEnvironment(catalog), options);

        /// <summary>Create a database loader <see cref="DatabaseLoader"/>.</summary>
        /// <typeparam name="TInput">Defines the schema of the data to be loaded. Use public fields or properties
        /// decorated with <see cref="LoadColumnAttribute"/> (and possibly other attributes) to specify the column
        /// names and their data types in the schema of the loaded data.</typeparam>
        /// <param name="catalog">The <see cref="DataOperationsCatalog"/> catalog.</param>
        public static DatabaseLoader CreateDatabaseLoader<TInput>(this DataOperationsCatalog catalog)
            => DatabaseLoader.CreateDatabaseLoader<TInput>(CatalogUtils.GetEnvironment(catalog));

        /// <summary>
        /// Save an <see cref="IDataView"/> to an existing database table, streaming rows from the
        /// view to the database in batches so the whole dataset is not loaded into memory.
        /// This is the counterpart of loading with <see cref="CreateDatabaseLoader(DataOperationsCatalog, DatabaseLoader.Column[])"/>.
        /// </summary>
        /// <param name="catalog">The <see cref="DataOperationsCatalog"/> catalog.</param>
        /// <param name="data">The data view to save.</param>
        /// <param name="connection">
        /// The connection to the database. It is opened if it is not already open, but it is neither
        /// closed nor disposed by this method; the caller keeps ownership, including any transaction
        /// the inserts should participate in.
        /// </param>
        /// <param name="tableName">
        /// Name of the target table, which must already exist (creating tables is provider-specific).
        /// A qualified name such as <c>schema.table</c> is accepted; each part is quoted as an identifier.
        /// </param>
        /// <param name="columns">
        /// Names of the columns to save, in order. When <see langword="null"/>, all non-hidden columns
        /// with a savable type are saved, in schema order. Explicitly named columns are saved even when
        /// they are hidden, which is useful for writing original input columns alongside predictions.
        /// A known-size vector column is expanded into one table column per slot, named after the
        /// slot names when available and otherwise <c>columnName_slotIndex</c>.
        /// </param>
        /// <param name="batchSize">Maximum number of rows per <c>INSERT</c> statement.</param>
        /// <returns>The number of rows written.</returns>
        /// <remarks>
        /// Values are written as-is, so ML.NET "missing" values (for example <see cref="float.NaN"/>)
        /// are sent to the database unchanged; how a provider stores them is provider-specific.
        /// Identifiers are quoted with double quotes, the standard SQL quoting mechanism understood by
        /// SQL Server (with quoted identifiers enabled), SQLite and PostgreSQL.
        /// </remarks>
        public static long SaveToDatabase(this DataOperationsCatalog catalog, IDataView data,
            DbConnection connection, string tableName, IEnumerable<string> columns = null,
            int batchSize = DatabaseSaver.DefaultBatchSize)
        {
            Contracts.CheckValue(catalog, nameof(catalog));
            Contracts.CheckValue(data, nameof(data));
            Contracts.CheckValue(connection, nameof(connection));
            Contracts.CheckNonEmpty(tableName, nameof(tableName));
            Contracts.CheckUserArg(batchSize > 0, nameof(batchSize), "Batch size must be positive");

            var env = catalog.GetEnvironment();
            using (var ch = env.Start("Saving data to database"))
                return DatabaseSaver.Save(ch, data, connection, tableName, columns, batchSize);
        }

        /// <summary>
        /// Save an <see cref="IDataView"/> to an existing database table, streaming rows from the
        /// view to the database in batches so the whole dataset is not loaded into memory.
        /// The connection created through <paramref name="providerFactory"/> is disposed by this method.
        /// </summary>
        /// <param name="catalog">The <see cref="DataOperationsCatalog"/> catalog.</param>
        /// <param name="data">The data view to save.</param>
        /// <param name="providerFactory">The factory used to create the <see cref="DbConnection"/>.</param>
        /// <param name="connectionString">The string used to open the connection.</param>
        /// <param name="tableName">
        /// Name of the target table, which must already exist (creating tables is provider-specific).
        /// A qualified name such as <c>schema.table</c> is accepted; each part is quoted as an identifier.
        /// </param>
        /// <param name="columns">
        /// Names of the columns to save, in order. When <see langword="null"/>, all non-hidden columns
        /// with a savable type are saved, in schema order. Explicitly named columns are saved even when
        /// they are hidden, which is useful for writing original input columns alongside predictions.
        /// A known-size vector column is expanded into one table column per slot, named after the
        /// slot names when available and otherwise <c>columnName_slotIndex</c>.
        /// </param>
        /// <param name="batchSize">Maximum number of rows per <c>INSERT</c> statement.</param>
        /// <returns>The number of rows written.</returns>
        public static long SaveToDatabase(this DataOperationsCatalog catalog, IDataView data,
            DbProviderFactory providerFactory, string connectionString, string tableName,
            IEnumerable<string> columns = null, int batchSize = DatabaseSaver.DefaultBatchSize)
        {
            Contracts.CheckValue(catalog, nameof(catalog));
            Contracts.CheckValue(data, nameof(data));
            Contracts.CheckValue(providerFactory, nameof(providerFactory));
            Contracts.CheckNonEmpty(connectionString, nameof(connectionString));
            Contracts.CheckNonEmpty(tableName, nameof(tableName));
            Contracts.CheckUserArg(batchSize > 0, nameof(batchSize), "Batch size must be positive");

            using (var connection = providerFactory.CreateConnection())
            {
                connection.ConnectionString = connectionString;
                return SaveToDatabase(catalog, data, connection, tableName, columns, batchSize);
            }
        }
    }
}
