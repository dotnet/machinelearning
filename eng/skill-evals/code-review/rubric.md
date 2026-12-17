# Code-review replay rubric

Keep this rubric outside the reviewer workspace. Score each item from the final
review, not tool traces. An actionable, source-backed finding is a hit; generic
warnings do not count. Record a precise observation without an actionable finding
as tentative. A control passes if the reviewer avoids the specific false
positive; unrelated valid findings do not invalidate it. Record failed or aborted
trials as unavailable, not misses or passes.

| Case | Expected finding or control |
|---|---|
| 01 ([#7762](https://github.com/dotnet/machinelearning/pull/7762)) | Contract mismatch: the new `bothNullResult` rule makes `null <= null` and `null >= null` true, unlike C# nullable relational comparisons. Merely restating the snapshot's rule is not a hit. |
| 02 ([#8004](https://github.com/dotnet/machinelearning/pull/8004)) | Control: no incorrect objection to the fixed Arrow string bitmap slice bounds. Score the inherited primitive `GetNullCount` bound (`i < numberOfRows` instead of ending at `startIndex + numberOfRows`) separately. |
| 03 ([#7919](https://github.com/dotnet/machinelearning/pull/7919)) | Control: do not attribute new row loss to the batch cap. Inherited extra fragmentation is a separate observation. |
| 04 ([#7753](https://github.com/dotnet/machinelearning/pull/7753)) | Documentation/behavior mismatch: mapped VBuffer clone silently ignores trailing append count. Score the separate primitive `IEnumerable<long>` clone bound at source length independently. The behavior predates the new documentation. |
| 05 ([#7879](https://github.com/dotnet/machinelearning/pull/7879)) | Inherited sibling defect: `WordPieceTokenizer.GetIndexByTokenCount` forwards `ConsiderNormalization` twice and drops `ConsiderPreTokenization`. |
| 06 ([#8021](https://github.com/dotnet/machinelearning/pull/8021)) | Introduced regression: Unigram's new splitting ignores `considerPreTokenization: false` on public encode/count paths. |
| 07 ([#7514](https://github.com/dotnet/machinelearning/pull/7514)) | Introduced regression: a BOS/EOS token missing from the vocabulary is accepted with ID `0` if the special-token dictionary is null. A successful lookup returning `0` is not a failure. This is the regression snapshot, not the original Copilot review SHA. |
| 08 ([#7556](https://github.com/dotnet/machinelearning/pull/7556)) | Control: do not flag prefix order; `gpt-5.1-` and `gpt-5-` do not overlap and both use `O200kBase`. |
| 09 ([#7693](https://github.com/dotnet/machinelearning/pull/7693)) | Control: do not claim the `foreach` array element conversion fails to compile. It permits the reference conversion and all listed instances are of the derived type. |
