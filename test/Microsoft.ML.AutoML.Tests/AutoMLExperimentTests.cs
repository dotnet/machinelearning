// Licensed to the .NET Foundation under one or more agreements.
// The .NET Foundation licenses this file to you under the MIT license.
// See the LICENSE file in the project root for more information.

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Data.Analysis;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.ML.AutoML.CodeGen;
using Microsoft.ML.Fairlearn.AutoML;
using Microsoft.ML.Runtime;
using Microsoft.ML.SearchSpace;
using Microsoft.ML.TestFramework;
using Microsoft.ML.TestFramework.Attributes;
using Xunit;
using Xunit.Abstractions;

namespace Microsoft.ML.AutoML.Test
{
    public class AutoMLExperimentTests : BaseTestClass
    {
        public AutoMLExperimentTests(ITestOutputHelper output) : base(output)
        {
        }

        [Theory]
        [InlineData(MulticlassClassificationMetric.MacroAccuracy, true)]
        [InlineData(MulticlassClassificationMetric.MicroAccuracy, true)]
        [InlineData(MulticlassClassificationMetric.LogLoss, false)]
        [InlineData(MulticlassClassificationMetric.LogLossReduction, true)]
        [InlineData(MulticlassClassificationMetric.TopKAccuracy, true)]
        public void MulticlassClassificationMetric_optimization_direction(MulticlassClassificationMetric metric, bool isMaximize)
        {
            var context = new MLContext(1);
            var experiment = context.Auto().CreateExperiment()
                .SetMulticlassClassificationMetric(metric);
            using var serviceProvider = experiment.ServiceCollection.BuildServiceProvider();

            Assert.Equal(isMaximize, serviceProvider.GetRequiredService<IMetricManager>().IsMaximize);
        }

        [Theory]
        [InlineData(MulticlassClassificationMetric.LogLossReduction, 1, 0.9)]
        [InlineData(MulticlassClassificationMetric.LogLoss, 0, 0.2)]
        public async Task MulticlassClassificationMetric_selects_best_trial_Async(MulticlassClassificationMetric metric, int expectedTrialId, double expectedMetric)
        {
            var context = new MLContext(1);
            var experiment = context.Auto().CreateExperiment()
                .SetMulticlassClassificationMetric(metric)
                .SetMaxModelToExplore(3)
                .SetTuner<RandomSearchTuner>()
                .SetTrialRunner(serviceProvider => new FixedMetricTrialRunner(serviceProvider.GetRequiredService<IMetricManager>()));

            var result = await experiment.RunAsync();

            Assert.Equal(expectedTrialId, result.TrialSettings.TrialId);
            Assert.Equal(expectedMetric, result.Metric);
        }

        private sealed class FixedMetricTrialRunner : ITrialRunner
        {
            private readonly IMetricManager _metricManager;

            public FixedMetricTrialRunner(IMetricManager metricManager)
            {
                _metricManager = metricManager;
            }

            public Task<TrialResult> RunAsync(TrialSettings settings, CancellationToken ct)
            {
                var metrics = new[] { 0.2, 0.9, 0.5 };
                var metric = metrics[settings.TrialId];
                return Task.FromResult(new TrialResult
                {
                    TrialSettings = settings,
                    Metric = metric,
                    Loss = _metricManager.IsMaximize ? -metric : metric,
                });
            }

            public void Dispose()
            {
            }
        }

        [Fact]
        public async Task AutoMLExperiment_throw_timeout_exception_when_ct_is_canceled_and_no_trial_completed_Async()
        {
            var context = new MLContext(1);
            var experiment = context.Auto().CreateExperiment();

            experiment.SetTrainingTimeInSeconds(1)
                      .SetTrialRunner((serviceProvider) =>
                      {
                          var channel = serviceProvider.GetService<IChannel>();
                          var settings = serviceProvider.GetService<AutoMLExperiment.AutoMLExperimentSettings>();
                          return new DummyTrialRunner(settings, 5, channel);
                      })
                      .SetTuner<RandomSearchTuner>();

            var cts = new CancellationTokenSource();

            context.Log += (o, e) =>
            {
                if (e.RawMessage.Contains("Update Running Trial"))
                {
                    cts.Cancel();
                }
            };

            await Assert.ThrowsAsync<TimeoutException>(() => experiment.RunAsync(cts.Token));
        }

        [Fact]
        public async Task AutoMLExperiment_cancel_trial_when_exceeds_memory_limit_Async()
        {
            var context = new MLContext(1);
            var experiment = context.Auto().CreateExperiment();
            context.Log += (o, e) =>
            {
                if (e.Source.StartsWith("AutoMLExperiment"))
                {
                    this.Output.WriteLine(e.RawMessage);
                }
            };
            // the following experiment set memory usage limit to 0.01mb
            // so all trials should be canceled and there should be no successful trials.
            // therefore when experiment finishes, it should throw timeout exception with no model trained message.
            experiment.SetMaxModelToExplore(10)
                      .SetTrialRunner((serviceProvider) =>
                      {
                          var channel = serviceProvider.GetService<IChannel>();
                          var settings = serviceProvider.GetService<AutoMLExperiment.AutoMLExperimentSettings>();
                          return new DummyTrialRunner(settings, 5, channel);
                      })
                      .SetTuner<RandomSearchTuner>()
                      .SetMaximumMemoryUsageInMegaByte(0.01);

            await Assert.ThrowsAsync<TimeoutException>(() => experiment.RunAsync());
        }

        [Fact]
        public async Task AutoMLExperiment_continue_training_after_trial_is_canceled_for_memory_Async()
        {
            var context = new MLContext(1);
            var experiment = context.Auto().CreateExperiment()
                .SetMaxModelToExplore(2)
                .SetTrialRunner(provider => new DummyTrialRunner(
                    provider.GetRequiredService<AutoMLExperiment.AutoMLExperimentSettings>(), 0, provider.GetRequiredService<IChannel>()))
                .SetTuner<RandomSearchTuner>()
                .SetPerformanceMonitor(provider => new CancelFirstTrialPerformanceMonitor(
                    provider.GetRequiredService<AutoMLExperiment.AutoMLExperimentSettings>(), provider.GetRequiredService<IChannel>()));

            var result = await experiment.RunAsync();

            Assert.Equal(1, result.TrialSettings.TrialId);
        }

        /// <summary>
        /// Cancels the first trial the way <see cref="DefaultPerformanceMonitor"/> does when a trial exceeds the memory limit.
        /// </summary>
        private sealed class CancelFirstTrialPerformanceMonitor : DefaultPerformanceMonitor
        {
            public CancelFirstTrialPerformanceMonitor(AutoMLExperiment.AutoMLExperimentSettings settings, IChannel logger)
                : base(settings, logger, 2000)
            {
            }

            public override void OnPerformanceMetricsUpdatedHandler(TrialSettings settings, TrialPerformanceMetrics metrics, CancellationTokenSource trialCancellationTokenSource)
            {
                if (settings.TrialId == 0)
                {
                    trialCancellationTokenSource.Cancel();
                }
            }
        }

        [LightGBMFact]
        public async Task AutoMLExperiment_lgbm_cancel_trial_when_ct_is_canceled_during_training_Async()
        {
            // this test is to verify that lightGbm can be cancelled during training booster.
            var context = new MLContext(1);
            using var cts = new CancellationTokenSource();
            context.Log += (o, e) =>
            {
                // LightGBM logs its objective right before boosting, and the boosting loop checks for cancellation in every iteration.
                if (e.Message.Contains("LightGBM objective"))
                {
                    cts.Cancel();
                }
            };
            var data = DatasetUtil.GetUciAdultDataView();
            var experiment = context.Auto().CreateExperiment();
            // the sweepable trainer is created on the trial's MLContext, which the runner cancels when the trial is canceled.
            var pipeline = context.Auto().Featurizer(data, "_Features_", excludeColumns: new[] { DatasetUtil.UciAdultLabel })
                                .Append(context.Auto().BinaryClassification(DatasetUtil.UciAdultLabel, "_Features_", useFastForest: false, useFastTree: false, useLbfgsLogisticRegression: false, useSdcaLogisticRegression: false));

            experiment.SetDataset(context.Data.TrainTestSplit(data))
                    .SetBinaryClassificationMetric(BinaryClassificationMetric.AreaUnderRocCurve, DatasetUtil.UciAdultLabel)
                    .SetPipeline(pipeline)
                    .SetMaxModelToExplore(1);

            await Assert.ThrowsAsync<TimeoutException>(() => experiment.RunAsync(cts.Token));
            Assert.True(cts.IsCancellationRequested);
        }

        [Fact]
        public async Task AutoMLExperiment_return_current_best_trial_when_ct_is_canceled_with_trial_completed_Async()
        {
            var context = new MLContext(1);
            var runner = new WaitForCancellationTrialRunner();
            var experiment = context.Auto().CreateExperiment();
            // at most two trials, so a lost cancellation fails the test instead of starting more trials.
            experiment.SetMaxModelToExplore(2)
                      .SetTrialRunner(runner)
                      .SetTuner<RandomSearchTuner>();

            using var cts = new CancellationTokenSource();
            var runTask = experiment.RunAsync(cts.Token);

            // cancel once the first trial has completed and the second one is running.
            var completedTask = await Task.WhenAny(runner.LaterTrialStarted, runTask);
            cts.Cancel();
            var res = await runTask;

            Assert.Same(runner.LaterTrialStarted, completedTask);
            Assert.Equal(0, res.TrialSettings.TrialId);
            Assert.True(res.Metric > 0);
        }

        /// <summary>
        /// Completes the first trial immediately. A later trial throws as soon as it gets canceled; if it isn't canceled within a minute,
        /// it reports a better metric than the first trial, so the first trial only stays the best one when later trials are canceled.
        /// </summary>
        private sealed class WaitForCancellationTrialRunner : ITrialRunner
        {
            private readonly TaskCompletionSource<bool> _laterTrialStarted = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);

            public Task LaterTrialStarted => _laterTrialStarted.Task;

            public async Task<TrialResult> RunAsync(TrialSettings settings, CancellationToken ct)
            {
                var delay = TimeSpan.Zero;
                if (settings.TrialId > 0)
                {
                    _laterTrialStarted.TrySetResult(true);
                    delay = TimeSpan.FromMinutes(1);
                }

                await Task.Delay(delay, ct);

                var metric = 1.0 + settings.TrialId;
                return new TrialResult
                {
                    TrialSettings = settings,
                    Metric = metric,
                    Loss = -metric,
                };
            }

            public void Dispose()
            {
            }
        }

        [Theory]
        [InlineData(false)]
        [InlineData(true)]
        public async Task AutoMLExperiment_return_current_best_trial_when_ct_is_canceled_while_proposing_trial_Async(bool throwOnCancellation)
        {
            var context = new MLContext(1);
            using var cts = new CancellationTokenSource();
            var experiment = context.Auto().CreateExperiment();
            // FixedMetricTrialRunner ignores cancellation and scores trial 1 higher than trial 0,
            // so trial 0 only stays the best one if trial 1 isn't started at all.
            experiment.SetMaxModelToExplore(2)
                      .SetRegressionMetric(RegressionMetric.RSquared)
                      .SetTrialRunner(serviceProvider => new FixedMetricTrialRunner(serviceProvider.GetRequiredService<IMetricManager>()))
                      .SetTuner(new CancelWhileProposingTuner(cts, throwOnCancellation));

            var res = await experiment.RunAsync(cts.Token);

            Assert.True(cts.IsCancellationRequested);
            Assert.Equal(0, res.TrialSettings.TrialId);
            Assert.Equal(0.2, res.Metric);
        }

        /// <summary>
        /// Cancels the given <see cref="CancellationTokenSource"/> while proposing the second trial, i.e. after the experiment
        /// checked whether to stop training but before it starts running that trial. Optionally it then throws, like a tuner
        /// that observes the cancellation itself.
        /// </summary>
        private sealed class CancelWhileProposingTuner : ITuner
        {
            private readonly CancellationTokenSource _cts;
            private readonly bool _throwOnCancellation;

            public CancelWhileProposingTuner(CancellationTokenSource cts, bool throwOnCancellation)
            {
                _cts = cts;
                _throwOnCancellation = throwOnCancellation;
            }

            public Parameter Propose(TrialSettings settings)
            {
                if (settings.TrialId > 0)
                {
                    _cts.Cancel();
                    if (_throwOnCancellation)
                    {
                        throw new OperationCanceledException(_cts.Token);
                    }
                }

                return Parameter.CreateNestedParameter();
            }

            public void Update(TrialResult result)
            {
            }
        }

        [Fact]
        public async Task AutoMLExperiment_does_not_set_up_trial_when_ct_is_canceled_while_proposing_Async()
        {
            var context = new MLContext(1);
            using var cts = new CancellationTokenSource();
            var monitor = new TrialStartMonitor(((IChannelProvider)context).Start(nameof(TrialStartMonitor)));
            var stopRequestedWhenRunnerCreated = new List<bool>();
            var experiment = context.Auto().CreateExperiment()
                .SetMaxModelToExplore(2)
                .SetRegressionMetric(RegressionMetric.RSquared)
                .SetTuner(new CancelWhileProposingTuner(cts, throwOnCancellation: false))
                .SetMonitor(monitor)
                .SetTrialRunner(provider =>
                {
                    stopRequestedWhenRunnerCreated.Add(cts.IsCancellationRequested);
                    return new FixedMetricTrialRunner(provider.GetRequiredService<IMetricManager>());
                });

            var result = await experiment.RunAsync(cts.Token);

            Assert.True(cts.IsCancellationRequested);
            Assert.Equal(0, result.TrialSettings.TrialId);
            // trial 1 is proposed after the stop, so it must not be reported as running or get a runner.
            Assert.Equal(new[] { 0 }, monitor.RunningTrialIds);
            Assert.DoesNotContain(true, stopRequestedWhenRunnerCreated);
        }

        /// <summary>
        /// The default <see cref="MLContextMonitor"/>, which also records the IDs of the trials reported as running.
        /// </summary>
        private sealed class TrialStartMonitor : MLContextMonitor
        {
            public TrialStartMonitor(IChannel logger)
                : base(logger, new SweepablePipeline())
            {
            }

            public List<int> RunningTrialIds { get; } = new List<int>();

            public override void ReportRunningTrial(TrialSettings setting)
            {
                base.ReportRunningTrial(setting);
                RunningTrialIds.Add(setting.TrialId);
            }
        }

        [Fact]
        public async Task AutoMLExperiment_does_not_start_trial_when_ct_is_canceled_during_performance_monitor_start_Async()
        {
            var context = new MLContext(1);
            using var cts = new CancellationTokenSource();
            // FixedMetricTrialRunner ignores cancellation and scores trial 1 higher than trial 0,
            // so trial 0 only stays the best one if trial 1 isn't started at all.
            var experiment = context.Auto().CreateExperiment()
                .SetMaxModelToExplore(2)
                .SetRegressionMetric(RegressionMetric.RSquared)
                .SetTrialRunner(provider => new FixedMetricTrialRunner(provider.GetRequiredService<IMetricManager>()))
                .SetTuner<RandomSearchTuner>()
                .SetPerformanceMonitor(provider => new CancelDuringStartupPerformanceMonitor(
                    provider.GetRequiredService<AutoMLExperiment.AutoMLExperimentSettings>(),
                    provider.GetRequiredService<IChannel>(), cts));

            var result = await experiment.RunAsync(cts.Token);

            Assert.True(cts.IsCancellationRequested);
            Assert.Equal(0, result.TrialSettings.TrialId);
        }

        /// <summary>
        /// Cancels the given <see cref="CancellationTokenSource"/> from the first sample of the second trial, which
        /// <see cref="DefaultPerformanceMonitor.Start"/> takes before the trial runner starts.
        /// </summary>
        private sealed class CancelDuringStartupPerformanceMonitor : DefaultPerformanceMonitor
        {
            private readonly CancellationTokenSource _cts;

            public CancelDuringStartupPerformanceMonitor(AutoMLExperiment.AutoMLExperimentSettings settings, IChannel logger, CancellationTokenSource cts)
                : base(settings, logger, 2000)
            {
                _cts = cts;
            }

            public override void OnPerformanceMetricsUpdatedHandler(TrialSettings settings, TrialPerformanceMetrics metrics, CancellationTokenSource trialCancellationTokenSource)
            {
                if (settings.TrialId == 1)
                {
                    _cts.Cancel();
                }
            }
        }

        [Theory]
        [InlineData(false)]
        [InlineData(true)]
        public async Task AutoMLExperiment_return_current_best_trial_when_tuner_update_throws_on_cancellation_Async(bool cancelRunAsyncToken)
        {
            var context = new MLContext(1);
            using var cts = new CancellationTokenSource();
            var experiment = context.Auto().CreateExperiment()
                .SetMaxModelToExplore(2)
                .SetRegressionMetric(RegressionMetric.RSquared)
                .SetTrialRunner(provider => new FixedMetricTrialRunner(provider.GetRequiredService<IMetricManager>()))
                .SetTuner(new CancelWhileUpdatingTuner(cts));
            if (!cancelRunAsyncToken)
            {
                // a stop that doesn't come from RunAsync's token, standing in for the training time running out.
                experiment.ServiceCollection.AddScoped<IStopTrainingManager>(provider => new CancellationTokenStopTrainingManager(cts.Token, null));
            }

            var result = await experiment.RunAsync(cancelRunAsyncToken ? cts.Token : CancellationToken.None);

            Assert.True(cts.IsCancellationRequested);
            Assert.Equal(0, result.TrialSettings.TrialId);
            Assert.Equal(0.2, result.Metric);
        }

        /// <summary>
        /// Cancels the given <see cref="CancellationTokenSource"/> and throws when it's updated with a trial's result, like a tuner
        /// that observes the cancellation itself. The experiment stops after that, so this only happens for the first trial.
        /// </summary>
        private sealed class CancelWhileUpdatingTuner : ITuner
        {
            private readonly CancellationTokenSource _cts;

            public CancelWhileUpdatingTuner(CancellationTokenSource cts)
            {
                _cts = cts;
            }

            public Parameter Propose(TrialSettings settings)
            {
                return Parameter.CreateNestedParameter();
            }

            public void Update(TrialResult result)
            {
                _cts.Cancel();
                throw new OperationCanceledException(_cts.Token);
            }
        }

        [Theory]
        [InlineData(false)]
        [InlineData(true)]
        public async Task AutoMLExperiment_return_current_best_trial_when_tuner_throws_after_stop_while_proposing_Async(bool throwCancellation)
        {
            var context = new MLContext(1);
            using var stopCts = new CancellationTokenSource();
            var experiment = context.Auto().CreateExperiment()
                .SetMaxModelToExplore(2)
                .SetRegressionMetric(RegressionMetric.RSquared)
                .SetTrialRunner(provider => new FixedMetricTrialRunner(provider.GetRequiredService<IMetricManager>()))
                .SetTuner(new ThrowWhileProposingTuner(stopCts, CreateTunerException(throwCancellation)));
            // a stop that doesn't come from RunAsync's token, standing in for the training time running out.
            experiment.ServiceCollection.AddScoped<IStopTrainingManager>(provider => new CancellationTokenStopTrainingManager(stopCts.Token, null));

            var result = await experiment.RunAsync();

            Assert.True(stopCts.IsCancellationRequested);
            Assert.Equal(0, result.TrialSettings.TrialId);
            Assert.Equal(0.2, result.Metric);
        }

        [Theory]
        [InlineData(false)]
        [InlineData(true)]
        public async Task AutoMLExperiment_throws_tuner_exception_when_no_stop_was_requested_Async(bool throwCancellation)
        {
            var context = new MLContext(1);
            var exception = CreateTunerException(throwCancellation);
            var experiment = context.Auto().CreateExperiment()
                .SetMaxModelToExplore(2)
                .SetRegressionMetric(RegressionMetric.RSquared)
                .SetTrialRunner(provider => new FixedMetricTrialRunner(provider.GetRequiredService<IMetricManager>()))
                .SetTuner(new ThrowWhileProposingTuner(null, exception));

            var thrown = await Assert.ThrowsAnyAsync<Exception>(() => experiment.RunAsync());

            Assert.Same(exception, thrown);
        }

        /// <summary>
        /// Creates what a tuner throws: a cancellation of its own, which doesn't come from the token passed to RunAsync, or a failure.
        /// </summary>
        private static Exception CreateTunerException(bool throwCancellation)
        {
            return throwCancellation ? new OperationCanceledException(new CancellationToken(canceled: true)) : new InvalidOperationException("The tuner failed.");
        }

        /// <summary>
        /// While proposing the second trial, requests a stop through the given <see cref="CancellationTokenSource"/>, if there is one,
        /// and then throws the given exception.
        /// </summary>
        private sealed class ThrowWhileProposingTuner : ITuner
        {
            private readonly CancellationTokenSource _stopCts;
            private readonly Exception _exception;

            public ThrowWhileProposingTuner(CancellationTokenSource stopCts, Exception exception)
            {
                _stopCts = stopCts;
                _exception = exception;
            }

            public Parameter Propose(TrialSettings settings)
            {
                if (settings.TrialId == 1)
                {
                    _stopCts?.Cancel();
                    throw _exception;
                }

                return Parameter.CreateNestedParameter();
            }

            public void Update(TrialResult result)
            {
            }
        }

        [Fact]
        public async Task AutoMLExperiment_finish_training_when_time_is_up_Async()
        {
            var context = new MLContext(1);
            context.Log += (o, e) =>
            {
                if (e.Source.StartsWith("AutoMLExperiment"))
                {
                    this.Output.WriteLine(e.RawMessage);
                }
            };

            var experiment = context.Auto().CreateExperiment();
            experiment.SetTrainingTimeInSeconds(5)
                      .SetTrialRunner((serviceProvider) =>
                      {
                          var channel = serviceProvider.GetService<IChannel>();
                          var settings = serviceProvider.GetService<AutoMLExperiment.AutoMLExperimentSettings>();
                          return new DummyTrialRunner(settings, 1, channel);
                      })
                      .SetTuner<RandomSearchTuner>();

            var cts = new CancellationTokenSource();
            cts.CancelAfter(100 * 1000);

            var res = await experiment.RunAsync(cts.Token);
            Assert.True(res.Metric > 0);
            Assert.False(cts.IsCancellationRequested);
            cts.Dispose();
        }

        [Fact]
        public async Task AutoMLExperiment_finish_training_when_reach_to_max_model_async()
        {
            var context = new MLContext(1);
            var experiment = context.Auto().CreateExperiment();
            experiment.SetMaxModelToExplore(5)
                      .SetTrialRunner((serviceProvider) =>
                      {
                          var channel = serviceProvider.GetService<IChannel>();
                          var settings = serviceProvider.GetService<AutoMLExperiment.AutoMLExperimentSettings>();
                          return new DummyTrialRunner(settings, 1, channel);
                      })
                      .SetTuner<RandomSearchTuner>();

            var runModelCounts = 0;
            context.Log += (o, e) =>
            {
                if (e.RawMessage.Contains("Update Completed Trial"))
                {
                    runModelCounts++;
                }
            };
            await experiment.RunAsync();
            Assert.Equal(5, runModelCounts);
        }


        [Fact]
        public async Task AutoMLExperiment_UCI_Adult_Train_Test_Split_Test()
        {
            var context = new MLContext(1);
            context.Log += (o, e) =>
            {
                if (e.Source.StartsWith("AutoMLExperiment"))
                {
                    this.Output.WriteLine(e.RawMessage);
                }
            };
            var data = DatasetUtil.GetUciAdultDataView();
            var experiment = context.Auto().CreateExperiment();
            var pipeline = context.Auto().Featurizer(data, "_Features_", excludeColumns: new[] { DatasetUtil.UciAdultLabel })
                                .Append(context.Auto().BinaryClassification(DatasetUtil.UciAdultLabel, "_Features_", useLgbm: false, useSdcaLogisticRegression: false, useLbfgsLogisticRegression: false));

            experiment.SetDataset(context.Data.TrainTestSplit(data))
                    .SetBinaryClassificationMetric(BinaryClassificationMetric.AreaUnderRocCurve, DatasetUtil.UciAdultLabel)
                    .SetPipeline(pipeline)
                    .SetMaxModelToExplore(1);

            var result = await experiment.RunAsync();
            Assert.True(result.Metric > 0.8);
        }

        [Fact(Skip = "skip in CI build")]
        public async Task AutoMLExperiment_UCI_Adult_Fairlearn_Test()
        {
            var context = new MLContext(1);
            context.Log += (o, e) =>
            {
                if (e.Source.StartsWith("AutoMLExperiment"))
                {
                    this.Output.WriteLine(e.RawMessage);
                }
            };
            var data = DatasetUtil.GetUciAdultDataView();
            var experiment = context.Auto().CreateExperiment();
            var pipeline = context.Auto().Featurizer(data, "_Features_", excludeColumns: new[] { DatasetUtil.UciAdultLabel })
                                .Append(context.Auto().BinaryClassification(DatasetUtil.UciAdultLabel, "_Features_", exampleWeightColumnName: "signedWeight", useLgbm: false, useSdcaLogisticRegression: false, useLbfgsLogisticRegression: false));

            experiment.SetDataset(context.Data.TrainTestSplit(data))
                    .SetPipeline(pipeline)
                    .SetBinaryClassificationMetricWithFairLearn(DatasetUtil.UciAdultLabel, "PredictedLabel", "Workclass", "signedWeight")
                    .SetMaxModelToExplore(100);

            var result = await experiment.RunAsync();
            Assert.True(result.Metric > 0.8);
        }

        [Fact]
        public async Task AutoMLExperiment_UCI_Adult_CV_5_Test()
        {
            var context = new MLContext(1);
            context.Log += (o, e) =>
            {
                if (e.Source.StartsWith("AutoMLExperiment"))
                {
                    this.Output.WriteLine(e.RawMessage);
                }
            };
            var data = DatasetUtil.GetUciAdultDataView();
            var experiment = context.Auto().CreateExperiment();
            var pipeline = context.Auto().Featurizer(data, "_Features_", excludeColumns: new[] { DatasetUtil.UciAdultLabel })
                                .Append(context.Auto().BinaryClassification(DatasetUtil.UciAdultLabel, "_Features_", useLgbm: false, useSdcaLogisticRegression: false, useLbfgsLogisticRegression: false));

            experiment.SetDataset(data, 5)
                    .SetBinaryClassificationMetric(BinaryClassificationMetric.AreaUnderRocCurve, DatasetUtil.UciAdultLabel)
                    .SetPipeline(pipeline)
                    .SetMaxModelToExplore(1);

            var result = await experiment.RunAsync();
            Assert.True(result.Metric > 0.8);
        }

        [Fact]
        public async Task AutoMLExperiment_Iris_CV_5_Test()
        {
            var context = new MLContext(1);
            context.Log += (o, e) =>
            {
                if (e.RawMessage.Contains("Trial"))
                {
                    this.Output.WriteLine(e.RawMessage);
                }
            };
            var data = DatasetUtil.GetIrisDataView();
            var experiment = context.Auto().CreateExperiment();
            var label = "Label";
            var pipeline = context.Auto().Featurizer(data, excludeColumns: new[] { label })
                                .Append(context.Transforms.Conversion.MapValueToKey(label, label))
                                .Append(context.Auto().MultiClassification(label, useLgbm: false, useSdcaMaximumEntrophy: false, useLbfgsMaximumEntrophy: false));

            experiment.SetDataset(data, 5)
                    .SetMulticlassClassificationMetric(MulticlassClassificationMetric.MacroAccuracy, label)
                    .SetPipeline(pipeline)
                    .SetMaxModelToExplore(1);

            var result = await experiment.RunAsync();
            Assert.True(result.Metric > 0.8);
        }

        [Fact]
        public async Task AutoMLExperiment_Iris_Train_Test_Split_Test()
        {
            var context = new MLContext(1);
            context.Log += (o, e) =>
            {
                if (e.Source.StartsWith("AutoMLExperiment"))
                {
                    this.Output.WriteLine(e.RawMessage);
                }
            };
            var data = DatasetUtil.GetIrisDataView();
            var experiment = context.Auto().CreateExperiment();
            var label = "Label";
            var pipeline = context.Auto().Featurizer(data, excludeColumns: new[] { label })
                                .Append(context.Transforms.Conversion.MapValueToKey(label, label))
                                .Append(context.Auto().MultiClassification(label, useLgbm: false, useSdcaMaximumEntrophy: false, useLbfgsMaximumEntrophy: false));

            experiment.SetDataset(context.Data.TrainTestSplit(data))
                    .SetMulticlassClassificationMetric(MulticlassClassificationMetric.MacroAccuracy, label)
                    .SetPipeline(pipeline)
                    .SetMaxModelToExplore(1);

            var result = await experiment.RunAsync();
            Assert.True(result.Metric > 0.8);
        }

        [Fact]
        public async Task AutoMLExperiment_Taxi_Fare_Train_Test_Split_Test()
        {
            var context = new MLContext(1);
            context.Log += (o, e) =>
            {
                if (e.Source.StartsWith("AutoMLExperiment"))
                {
                    this.Output.WriteLine(e.RawMessage);
                }
            };
            var train = DatasetUtil.GetTaxiFareTrainDataView();
            var test = DatasetUtil.GetTaxiFareTestDataView();
            var experiment = context.Auto().CreateExperiment();
            var label = DatasetUtil.TaxiFareLabel;
            var pipeline = context.Auto().Featurizer(train, excludeColumns: new[] { label })
                                .Append(context.Auto().Regression(label, useLgbm: false, useSdca: false, useLbfgsPoissonRegression: false));

            experiment.SetDataset(train, test)
                    .SetRegressionMetric(RegressionMetric.RSquared, label)
                    .SetPipeline(pipeline)
                    .SetMaxModelToExplore(1);

            var result = await experiment.RunAsync();
            Assert.True(result.Metric > 0.5);

            // test subsamping
            experiment = context.Auto().CreateExperiment();
            experiment.SetDataset(train, test, true)
                    .SetRegressionMetric(RegressionMetric.RSquared, label)
                    .SetPipeline(pipeline)
                    .SetMaxModelToExplore(1);
            result = await experiment.RunAsync();
            Assert.True(result.Metric > 0.5);
            Assert.Equal(0.1f, result.TrialSettings.Parameter[nameof(TrainValidateDatasetManager)]["TrainValidateDatasetSubsamplingKey"]
                .AsType<float>());
        }

        [Fact]
        public async Task AutoMLExperiment_Taxi_Fare_CV_5_Test()
        {
            var context = new MLContext(1);
            var train = DatasetUtil.GetTaxiFareTrainDataView();
            var experiment = context.Auto().CreateExperiment();
            var label = DatasetUtil.TaxiFareLabel;
            var pipeline = context.Auto().Featurizer(train, excludeColumns: new[] { label })
                                .Append(context.Auto().Regression(label, useLgbm: false, useSdca: false, useLbfgsPoissonRegression: false));

            experiment.SetDataset(train, 5)
                    .SetRegressionMetric(RegressionMetric.RSquared, label)
                    .SetPipeline(pipeline)
                    .SetMaxModelToExplore(1);

            var result = await experiment.RunAsync();
            Assert.True(result.Metric > 0.5);
        }

        [Fact]
        public async Task AutoMLExperiment_Taxi_Fare_CV_5_SamplingKey_Test()
        {
            var context = new MLContext(1);
            var train = DatasetUtil.GetTaxiFareTrainDataView();
            var experiment = context.Auto().CreateExperiment();
            var label = DatasetUtil.TaxiFareLabel;
            var pipeline = context.Auto().Featurizer(train, excludeColumns: new[] { label })
                                .Append(context.Auto().Regression(label, useLgbm: false, useSdca: false, useLbfgsPoissonRegression: false));

            experiment.SetDataset(train, 5, "vendor_id")
                    .SetRegressionMetric(RegressionMetric.RSquared, label)
                    .SetPipeline(pipeline)
                    .SetMaxModelToExplore(1);

            var result = await experiment.RunAsync();
            Assert.True(result.Metric > 0.2);
            Assert.True(result.Metric < 0.5);
        }

        [Fact]
        public void AutoMLExperiment_should_use_seed_from_context_if_provided()
        {
            var context = new MLContext();
            var experiment = context.Auto().CreateExperiment();
            var settings = experiment.ServiceCollection.BuildServiceProvider().GetRequiredService<AutoMLExperiment.AutoMLExperimentSettings>();
            Assert.Null(settings.Seed);

            context = new MLContext(1);
            experiment = context.Auto().CreateExperiment();
            settings = experiment.ServiceCollection.BuildServiceProvider().GetRequiredService<AutoMLExperiment.AutoMLExperimentSettings>();
            Assert.Equal(1, settings.Seed);
        }
    }

    class DummyTrialRunner : ITrialRunner
    {
        private readonly int _finishAfterNSeconds;
        private readonly IChannel _logger;

        public DummyTrialRunner(AutoMLExperiment.AutoMLExperimentSettings automlSettings, int finishAfterNSeconds, IChannel logger)
        {
            _finishAfterNSeconds = finishAfterNSeconds;
            _logger = logger;
        }

        public void Dispose()
        {
        }

        public async Task<TrialResult> RunAsync(TrialSettings settings, CancellationToken ct)
        {
            _logger.Info("Update Running Trial");
            ct.ThrowIfCancellationRequested();
            await Task.Delay(_finishAfterNSeconds * 1000, ct);
            ct.ThrowIfCancellationRequested();
            _logger.Info("Update Completed Trial");
            var metric = 1.000 + 0.01 * settings.TrialId;
            return new TrialResult
            {
                TrialSettings = settings,
                DurationInMilliseconds = _finishAfterNSeconds * 1000,
                Metric = metric,
                Loss = - -metric,
            };
        }
    }

    class DummyPeformanceMonitor : IPerformanceMonitor
    {
        private readonly int _checkIntervalInMilliseconds;
        private System.Timers.Timer _timer;

        public DummyPeformanceMonitor()
        {
            _checkIntervalInMilliseconds = 1000;
        }

        public event EventHandler<TrialPerformanceMetrics> PerformanceMetricsUpdated;

        public void Dispose()
        {
        }

        public double? GetPeakCpuUsage()
        {
            return 100;
        }

        public double? GetPeakMemoryUsageInMegaByte()
        {
            return 1000;
        }

        public void OnPerformanceMetricsUpdatedHandler(TrialSettings trialSettings, TrialPerformanceMetrics metrics, CancellationTokenSource trialCancellationTokenSource)
        {
        }

        public void Start()
        {
            if (_timer == null)
            {
                _timer = new System.Timers.Timer(_checkIntervalInMilliseconds);
                _timer.Elapsed += (o, e) =>
                {
                    PerformanceMetricsUpdated?.Invoke(this, new TrialPerformanceMetrics() { PeakCpuUsage = 100, PeakMemoryUsage = 1000 });
                };

                _timer.AutoReset = true;
            }
            _timer.Enabled = true;
        }

        public void Pause()
        {
            _timer.Enabled = false;
        }

        public void Stop()
        {
            _timer?.Stop();
            _timer?.Dispose();
            _timer = null;
        }
    }
}
