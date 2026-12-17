// Licensed to the .NET Foundation under one or more agreements.
// The .NET Foundation licenses this file to you under the MIT license.
// See the LICENSE file in the project root for more information.

using System;
using System.Buffers;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection.Metadata;
using System.Text;
using System.Text.Json;
using Microsoft.DotNet.RemoteExecutor;
using Microsoft.ML.Tokenizers;
using Xunit;

namespace Microsoft.ML.Tokenizers.Tests
{
    public class UnigramTests
    {
        private static SentencePieceTokenizer _unigramTokenizer = CreateUnigramTokenizer();
        private static SentencePieceTokenizer _unigramTokenizerWithSpecialTokens = CreateUnigramTokenizerWithSpecialTokens();

        private static SentencePieceTokenizer CreateUnigramTokenizer()
        {
            // @"https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/resolve/main/sentencepiece.bpe.model?download=true";
            using Stream remoteStream = File.OpenRead(Path.Combine(@"Paraphrase-multilingual-MiniLM-L12-v2", "sentencepiece.bpe.model"));
            return SentencePieceTokenizer.Create(remoteStream);
        }

        private static IEnumerable<(string Token, float Score)> GetVocabulary(JsonElement root)
        {
            if (root.TryGetProperty("model", out JsonElement modelElement) &&
                modelElement.TryGetProperty("vocab", out JsonElement vocabElement) &&
                vocabElement.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement token in vocabElement.EnumerateArray())
                {
                    if (token.ValueKind == JsonValueKind.Array && token.GetArrayLength() == 2)
                    {
                        string? tokenString = token[0].GetString();
                        if (tokenString is null)
                        {
                            throw new InvalidOperationException("Invalid model vocabulary format");
                        }
                        yield return (tokenString, token[1].GetSingle());
                    }
                }
            }
            else
            {
                throw new InvalidOperationException("Invalid model vocabulary format");
            }
        }

        private static SentencePieceTokenizer CreateUnigramTokenizerWithSpecialTokens()
        {
            // @"https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/resolve/main/sentencepiece.bpe.model?download=true";
            using Stream remoteStream = File.OpenRead(Path.Combine(@"Paraphrase-multilingual-MiniLM-L12-v2", "sentencepiece.bpe.model"));
            return SentencePieceTokenizer.Create(remoteStream, specialTokens:
                                                                new Dictionary<string, int>
                                                                {
                                                                    { "<unk>",                 0 },
                                                                    { "<s>",                   1 },
                                                                    { "</s>",                  2 },
                                                                    { "<pad>",                 7 },
                                                                    { "<mask>",                8 },
                                                                });
        }

        public static IEnumerable<object[]> UnigramTestData()
        {
            // tokenizer, input text, normalized text, decoded text, ids, tokens, offsets
            yield return new object[]
            {
                "Hello, world!",
                "▁Hello,▁world!",
                "Hello, world!",
                new int[] { 35377, 3, 8998, 37 },
                new string[] { "▁Hello", ",", "▁world", "!" },
                new Range[] { new Range(0, 6), new Range(6, 7), new Range(7, 13), new Range(13, 14) }
            };

            yield return new object[]
            {
                "Hello, ①ｶﾀｶﾅﬀ⁰⅓Ⅳ \U00010200 world! \uD800\uDE00", // include normalization and unknown characters
                "▁Hello,▁1カタカナff01⁄3IV▁\U00010200▁world!▁\U00010200",
                "Hello, 1カタカナff01⁄3IV  world! ",
                new int[] { 35377, 3, 105, 10044, 10792, 10044, 17455, 4901, 6745, 244258, 362, 15582, 5, 0, 8998, 37, 5, 0 }, // Unknown Id is 0
                new string[] { "▁Hello", ",", "▁1", "カ", "タ", "カ", "ナ", "ff", "01", "⁄", "3", "IV", "▁", "\U00010200", "▁world", "!", "▁", "\U00010200" },
                new Range[]
                {
                    new Range(0, 6), new Range(6, 7), new Range(7, 9), new Range(9, 10), new Range(10, 11), new Range(11, 12),
                    new Range(12, 13), new Range(13, 15), new Range(15, 17), new Range(17, 18), new Range(18, 19), new Range(19, 21),
                    new Range(21, 22), new Range(22, 24), new Range(24, 30), new Range(30, 31), new Range(31, 32), new Range(32, 34)
                }
            };

            yield return new object[]
            {
                "",
                "",
                "",
                new int[0],
                new string[0],
                new Range[0]
            };

            yield return new object[]
            {
                "\u001f",  // string start with control character
                "▁\u001f",
                "",
                new int[] { 5, 0 },
                new string[] { "▁", "\u001f"},
                new Range[] { new Range(0, 1), new Range(1, 2) }
            };

            yield return new object[]
            {
                "\ufe7b",  // Decompose to two letters
                "▁\u0640\u0650",
                "\u0640\u0650",
                new int[] { 17637, 487 },
                new string[] { "▁\u0640", "\u0650" },
                new Range[] { new Range(0, 2), new Range(2, 3) }
            };

            yield return new object[]
            {
                @"The sun dipped below the horizon, casting a warm golden hue across the tranquil meadow. Birds fluttered from " +
                "tree to tree, their melodic songs filling the air. A gentle breeze rustled the leaves, carrying with it the scent of " +
                "blooming flowers. In the distance, the silhouette of a lone figure stood atop a hill, gazing out at the vast expanse " +
                "before them. It was a moment frozen in time, where nature and solitude merged into something magical.",

                "▁The▁sun▁dipped▁below▁the▁horizon,▁casting▁a▁warm▁golden▁hue▁across▁the▁tranquil▁meadow.▁Birds▁fluttered▁from▁tree▁to▁tree,▁their" +
                "▁melodic▁songs▁filling▁the▁air.▁A▁gentle▁breeze▁rustled▁the▁leaves,▁carrying▁with▁it▁the▁scent▁of▁blooming▁flowers.▁In▁the▁distance" +
                ",▁the▁silhouette▁of▁a▁lone▁figure▁stood▁atop▁a▁hill,▁gazing▁out▁at▁the▁vast▁expanse▁before▁them.▁It▁was▁a▁moment▁frozen▁in▁time,▁" +
                "where▁nature▁and▁solitude▁merged▁into▁something▁magical.",

                @"The sun dipped below the horizon, casting a warm golden hue across the tranquil meadow. Birds fluttered from " +
                "tree to tree, their melodic songs filling the air. A gentle breeze rustled the leaves, carrying with it the scent of " +
                "blooming flowers. In the distance, the silhouette of a lone figure stood atop a hill, gazing out at the vast expanse " +
                "before them. It was a moment frozen in time, where nature and solitude merged into something magical.",

                new int[]
                {
                    580, 4261, 44, 48397, 35063, 69, 5, 156633, 3, 176049, 9, 24813, 158043, 78023, 36879, 69, 46193, 10547, 24292, 4,
                    72606, 6, 139099, 55, 296, 1294, 53200, 46, 53200, 3, 2362, 43670, 237, 52335, 26291, 213, 69, 1830, 4, 61, 21506,
                    132, 12561, 6658, 52647, 6258, 69, 31357, 6, 3, 85357, 213, 677, 441, 69, 25453, 17, 110, 29694, 305, 213, 189066,
                    4, 359, 69, 62487, 3, 69, 5794, 13884, 8675, 110, 9, 458, 85, 26365, 192941, 9, 13783, 9, 130472, 3, 13958, 213,
                    1809, 98, 69, 18409, 14699, 20539, 8107, 2855, 4, 1649, 508, 9, 3094, 1237, 70462, 22, 1732, 3, 7439, 31424, 135,
                    3114, 21752, 12, 42563, 70, 3933, 9843, 49845, 288, 4
                },

                new string[]
                {
                    "▁The", "▁sun", "▁di", "pped", "▁below", "▁the", "▁", "horizon", ",", "▁casting", "▁a", "▁warm", "▁golden", "▁hue",
                    "▁across", "▁the", "▁tranquil", "▁mea", "dow", ".", "▁Bird", "s", "▁flutt", "er", "ed", "▁from", "▁tree", "▁to", "▁tree",
                    ",", "▁their", "▁melodi", "c", "▁songs", "▁fill", "ing", "▁the", "▁air", ".", "▁A", "▁gent", "le", "▁bre", "eze", "▁rust",
                    "led", "▁the", "▁leave", "s", ",", "▁carry", "ing", "▁with", "▁it", "▁the", "▁scen", "t", "▁of", "▁blo", "om", "ing",
                    "▁flowers", ".", "▁In", "▁the", "▁distance", ",", "▁the", "▁sil", "hou", "ette", "▁of", "▁a", "▁lo", "ne", "▁figure",
                    "▁stood", "▁a", "top", "▁a", "▁hill", ",", "▁gaz", "ing", "▁out", "▁at", "▁the", "▁vast", "▁exp", "anse", "▁before",
                    "▁them", ".", "▁It", "▁was", "▁a", "▁moment", "▁f", "rozen", "▁in", "▁time", ",", "▁where", "▁nature", "▁and", "▁sol",
                    "itud", "e", "▁merge", "d", "▁into", "▁something", "▁magic", "al", "."
                },

                new Range[]
                {
                    new Range(0, 4), new Range(4, 8), new Range(8, 11), new Range(11, 15), new Range(15, 21), new Range(21, 25),
                    new Range(25, 26), new Range(26, 33), new Range(33, 34), new Range(34, 42), new Range(42, 44), new Range(44, 49), new Range(49, 56),
                    new Range(56, 60), new Range(60, 67), new Range(67, 71), new Range(71, 80), new Range(80, 84), new Range(84, 87), new Range(87, 88),
                    new Range(88, 93), new Range(93, 94), new Range(94, 100), new Range(100, 102), new Range(102, 104), new Range(104, 109), new Range(109, 114),
                    new Range(114, 117), new Range(117, 122), new Range(122, 123), new Range(123, 129), new Range(129, 136), new Range(136, 137),
                    new Range(137, 143), new Range(143, 148), new Range(148, 151), new Range(151, 155), new Range(155, 159), new Range(159, 160),
                    new Range(160, 162), new Range(162, 167), new Range(167, 169), new Range(169, 173), new Range(173, 176), new Range(176, 181),
                    new Range(181, 184), new Range(184, 188), new Range(188, 194), new Range(194, 195), new Range(195, 196), new Range(196, 202),
                    new Range(202, 205), new Range(205, 210), new Range(210, 213), new Range(213, 217), new Range(217, 222), new Range(222, 223),
                    new Range(223, 226), new Range(226, 230), new Range(230, 232), new Range(232, 235), new Range(235, 243), new Range(243, 244),
                    new Range(244, 247), new Range(247, 251), new Range(251, 260), new Range(260, 261), new Range(261, 265), new Range(265, 269),
                    new Range(269, 272), new Range(272, 276), new Range(276, 279), new Range(279, 281), new Range(281, 284), new Range(284, 286),
                    new Range(286, 293), new Range(293, 299), new Range(299, 301), new Range(301, 304), new Range(304, 306), new Range(306, 311),
                    new Range(311, 312), new Range(312, 316), new Range(316, 319), new Range(319, 323), new Range(323, 326), new Range(326, 330),
                    new Range(330, 335), new Range(335, 339), new Range(339, 343), new Range(343, 350), new Range(350, 355), new Range(355, 356),
                    new Range(356, 359), new Range(359, 363), new Range(363, 365), new Range(365, 372), new Range(372, 374), new Range(374, 379),
                    new Range(379, 382), new Range(382, 387), new Range(387, 388), new Range(388, 394), new Range(394, 401), new Range(401, 405),
                    new Range(405, 409), new Range(409, 413), new Range(413, 414), new Range(414, 420), new Range(420, 421), new Range(421, 426),
                    new Range(426, 436), new Range(436, 442), new Range(442, 444), new Range(444, 445)
                }
            };

            yield return new object[]
            {
                "This is 👍, an emoji.",
                "▁This▁is▁👍,▁an▁emoji.",
                "This is 👍, an emoji.",
                new int[] { 3292, 82, 5, 118279, 3, 141, 27, 121504, 4 },
                new string[] { "▁This", "▁is", "▁", "👍", ",", "▁an", "▁e", "moji", "." },
                new Range[] { new Range(0, 5), new Range(5, 8), new Range(8, 9), new Range(9, 11), new Range(11, 12), new Range(12, 15), new Range(15, 17), new Range(17, 21), new Range(21, 22) }
            };

            yield return new object[]
            {
                "清水寺は京都にある。", // Japanese
                "▁清水寺は京都にある。",
                "清水寺は京都にある。",
                new int[] { 5, 177585, 32566, 341, 60423, 24432, 29 },
                new string[] { "▁", "清水", "寺", "は", "京都", "にある", "。" },
                new Range[] { new Range(0, 1), new Range(1, 3), new Range(3, 4), new Range(4, 5), new Range(5, 7), new Range(7, 10), new Range(10, 11) }
            };

            yield return new object[]
            {
                "xyz東京", // Latin-Japanese
                "▁xyz東京",
                "xyz東京",
                new int[] { 1021, 32188, 22887 },
                new string[] { "▁x", "yz", "東京" },
                new Range[] { new Range(0, 2), new Range(2, 4), new Range(4, 6) }
            };

            yield return new object[]
            {
                "㍻",        // Japanese with normalization
                "▁平成",
                "平成",
                new int[] { 5, 44405 },
                new string[] { "▁", "平成" },
                new Range[] { new Range(0, 1), new Range(1, 3) }
            };

            yield return new object[]
            {
                "ＫＡＤＯＫＡＷＡABC", // Full-width Latin to normalize to normal width
                "▁KADOKAWAABC",
                "KADOKAWAABC",
                new int[] { 340, 41387, 218268, 186943 },
                new string[] { "▁K", "ADO", "KAWA", "ABC" },
                new Range[] { new Range(0, 2), new Range(2, 5), new Range(5, 9), new Range(9, 12) }
            };

            yield return new object[]
            {
                "ℌ𝔢𝔩𝔩𝔬 𝔚𝔬𝔯𝔩𝔡!", // Gothic script
                "▁Hello▁World!",
                "Hello World!",
                new int[] { 35377, 6660, 37 },
                new string[] { "▁Hello", "▁World", "!" },
                new Range[] { new Range(0, 6), new Range(6, 12), new Range(12, 13) }
            };

            yield return new object[]
            {
                "𝛢𝛷𝛢𝛪𝛯𝛪", // Greek script
                "▁ΑΦΑΙΞΙ",
                "ΑΦΑΙΞΙ",
                new int[] { 3866, 203768, 15470, 72125, 15470 },
                new string[] { "▁Α", "ΦΑ", "Ι", "Ξ", "Ι" },
                new Range[] { new Range(0, 2), new Range(2, 4), new Range(4, 5), new Range(5, 6), new Range(6, 7) }
            };

            yield return new object[]
            {
                "𝖘𝖙𝖗𝖆𝖓𝖎𝖈𝖆", // Russian script
                "▁stranica",
                "stranica",
                new int[] { 60133 },
                new string[] { "▁stranica" },
                new Range[] { new Range(0, 9) }
            };

            yield return new object[]
            {
                "老師", // Chinese
                "▁老師",
                "老師",
                new int[] { 5, 25924 },
                new string[] { "▁", "老師" },
                new Range[] { new Range(0, 1), new Range(1, 3) }
            };
        }

        private (IEnumerable<int> Ids, IEnumerable<string> Tokens, IEnumerable<Range> Offsets) ExtractedIds(
                                                                                                SentencePieceTokenizer tokenizer,
                                                                                                IReadOnlyList<EncodedToken> tokens,
                                                                                                string? normalized,
                                                                                                bool addBeginningOfSentence,
                                                                                                bool addEndOfSentence)
        {
            List<EncodedToken> writableTokens = tokens.ToList();
            if (addBeginningOfSentence && writableTokens.Count > 0)
            {
                Assert.True(writableTokens[0].Id == tokenizer.BeginningOfSentenceId);
                Assert.True(writableTokens[0].Value == tokenizer.BeginningOfSentenceToken);
                Assert.True(writableTokens[0].Offset.Equals(new Range(0, 0)));
                writableTokens.RemoveAt(0);
            }

            if (addEndOfSentence && writableTokens.Count > 0)
            {
                Assert.True(writableTokens[writableTokens.Count - 1].Id == tokenizer.EndOfSentenceId);
                Assert.True(writableTokens[writableTokens.Count - 1].Value == tokenizer.EndOfSentenceToken);

                if (normalized is not null)
                {
                    Assert.True(writableTokens[writableTokens.Count - 1].Offset.Equals(new Range(normalized.Length, normalized.Length)));
                }
                writableTokens.RemoveAt(writableTokens.Count - 1);
            }

            return (
                writableTokens.Select(t => t.Id),
                writableTokens.Select(t => t.Value),
                writableTokens.Select(t => t.Offset)
            );
        }

        private void Validate((IEnumerable<int> Ids, IEnumerable<string> Tokens, IEnumerable<Range> Offsets) extracted, int[] ids, string[] tokens, Range[] offsets)
        {
            Assert.Equal(ids, extracted.Ids);
            Assert.Equal(tokens, extracted.Tokens);
            Assert.Equal(offsets, extracted.Offsets);
        }

        [Theory]
        [MemberData(nameof(UnigramTestData))]
        public void EncodeToTokensTest(string inputText, string normalizedText, string decodedString, int[] ids, string[] tokens, Range[] offsets)
        {
            Assert.True(decodedString is not null);  // to make the compiler happy
            IReadOnlyList<EncodedToken> result = _unigramTokenizer.EncodeToTokens(inputText, out string? normalized);
            (IEnumerable<int> Ids, IEnumerable<string> Tokens, IEnumerable<Range> Offsets) extracted = ExtractedIds(_unigramTokenizer, result, normalizedText, _unigramTokenizer.AddBeginningOfSentence, _unigramTokenizer.AddEndOfSentence);
            Validate(extracted, ids, tokens, offsets);

            result = _unigramTokenizer.EncodeToTokens(inputText.AsSpan(), out normalized);
            extracted = ExtractedIds(_unigramTokenizer, result, normalizedText, _unigramTokenizer.AddBeginningOfSentence, _unigramTokenizer.AddEndOfSentence);
            Validate(extracted, ids, tokens, offsets);

            result = _unigramTokenizer.EncodeToTokens(inputText, out normalized, addBeginningOfSentence: true, addEndOfSentence: false);
            extracted = ExtractedIds(_unigramTokenizer, result, normalizedText, true, false);
            Validate(extracted, ids, tokens, offsets);

            result = _unigramTokenizer.EncodeToTokens(inputText.AsSpan(), out normalized, addBeginningOfSentence: true, addEndOfSentence: false);
            extracted = ExtractedIds(_unigramTokenizer, result, normalizedText, true, false);
            Validate(extracted, ids, tokens, offsets);

            result = _unigramTokenizer.EncodeToTokens(inputText, out normalized, addBeginningOfSentence: true, addEndOfSentence: true);
            extracted = ExtractedIds(_unigramTokenizer, result, normalizedText, true, true);
            Validate(extracted, ids, tokens, offsets);

            result = _unigramTokenizer.EncodeToTokens(inputText.AsSpan(), out normalized, addBeginningOfSentence: true, addEndOfSentence: true);
            extracted = ExtractedIds(_unigramTokenizer, result, normalizedText, true, true);
            Validate(extracted, ids, tokens, offsets);

            string newString = $"{_unigramTokenizer.BeginningOfSentenceToken}{inputText}<pad>{inputText}{_unigramTokenizer.EndOfSentenceToken}";
            result = _unigramTokenizerWithSpecialTokens.EncodeToTokens(newString, out normalized, addBeginningOfSentence: false, addEndOfSentence: false);
            extracted = ExtractedIds(_unigramTokenizerWithSpecialTokens, result, normalizedText, false, false);

            int[] expectedIds = new int[ids.Length * 2 + 3];
            expectedIds[0] = _unigramTokenizerWithSpecialTokens.BeginningOfSentenceId;
            Array.Copy(ids, 0, expectedIds, 1, ids.Length);
            expectedIds[ids.Length + 1] = _unigramTokenizerWithSpecialTokens.SpecialTokens!["<pad>"];
            Array.Copy(ids, 0, expectedIds, ids.Length + 2, ids.Length);
            expectedIds[ids.Length * 2 + 2] = _unigramTokenizerWithSpecialTokens.EndOfSentenceId;
            Assert.Equal(expectedIds, extracted.Ids);

            string[] expectedTokens = new string[tokens.Length * 2 + 3];
            expectedTokens[0] = _unigramTokenizerWithSpecialTokens.BeginningOfSentenceToken;
            Array.Copy(tokens, 0, expectedTokens, 1, tokens.Length);
            expectedTokens[tokens.Length + 1] = "<pad>";
            Array.Copy(tokens, 0, expectedTokens, tokens.Length + 2, tokens.Length);
            expectedTokens[tokens.Length * 2 + 2] = _unigramTokenizerWithSpecialTokens.EndOfSentenceToken;
            Assert.Equal(expectedTokens, extracted.Tokens);
        }

        [Theory]
        [MemberData(nameof(UnigramTestData))]
        public void EncodeToIdsTest(string inputText, string normalizedText, string decodedString, int[] ids, string[] tokens, Range[] offsets)
        {
            Assert.True(decodedString is not null);  // to make the compiler happy
            Assert.True(tokens is not null);  // to make the compiler happy
            Assert.True(offsets is not null); // to make the compiler happy

            IReadOnlyList<int> result = _unigramTokenizer.EncodeToIds(inputText, addBeginningOfSentence: false, addEndOfSentence: false);
            Assert.Equal(ids, result);
            result = _unigramTokenizer.EncodeToIds(inputText.AsSpan(), addBeginningOfSentence: false, addEndOfSentence: false);
            Assert.Equal(ids, result);

            result = _unigramTokenizer.EncodeToIds(inputText, addBeginningOfSentence: true, addEndOfSentence: false);
            List<int> ints = result is List<int> list ? list : result.ToList();
            if (ints.Count > 0)
            {
                ints.RemoveAt(0);
            }
            Assert.Equal(ids, ints);

            result = _unigramTokenizer.EncodeToIds(inputText.AsSpan(), addBeginningOfSentence: true, addEndOfSentence: false);
            ints = result is List<int> ? (List<int>)result : result.ToList();
            if (ints.Count > 0)
            {
                ints.RemoveAt(0);
            }
            Assert.Equal(ids, ints);

            result = _unigramTokenizer.EncodeToIds(inputText, addBeginningOfSentence: true, addEndOfSentence: true);
            ints = result is List<int> ? (List<int>)result : result.ToList();
            if (ints.Count > 0)
            {
                ints.RemoveAt(0);
                ints.RemoveAt(ints.Count - 1);
            }
            Assert.Equal(ids, ints);

            result = _unigramTokenizer.EncodeToIds(inputText.AsSpan(), addBeginningOfSentence: true, addEndOfSentence: true);
            ints = result is List<int> ? (List<int>)result : result.ToList();
            if (ints.Count > 0)
            {
                ints.RemoveAt(0);
                ints.RemoveAt(ints.Count - 1);
            }
            Assert.Equal(ids, ints);

            for (int i = 1; i <= ids.Length; i++)
            {
                result = _unigramTokenizer.EncodeToIds(inputText, addBeginningOfSentence: false, addEndOfSentence: false, maxTokenCount: i, out string? normalized, out int charConsumed);
                Assert.Equal(ids.Take(i), result);
                Assert.Equal(normalizedText, normalized);

                result = _unigramTokenizer.EncodeToIds(inputText.AsSpan(), addBeginningOfSentence: false, addEndOfSentence: false, maxTokenCount: i, out normalized, out charConsumed);
                Assert.Equal(ids.Take(i), result);
                Assert.Equal(normalizedText, normalized);

                result = _unigramTokenizer.EncodeToIds(inputText, addBeginningOfSentence: true, addEndOfSentence: true, maxTokenCount: i, out normalized, out charConsumed);
                ints = result is List<int> ? (List<int>)result : result.ToList();
                if (ints.Count > 0)
                {
                    ints.RemoveAt(0);
                }
                if (ints.Count > ids.Length)
                {
                    ints.RemoveAt(ints.Count - 1);
                }
                Assert.Equal(ids.Take(i - 1), ints); // Exclude the counted BoS token
                if (normalized is not null)
                {
                    Assert.Equal(normalizedText, normalized);
                }

                result = _unigramTokenizer.EncodeToIds(inputText.AsSpan(), addBeginningOfSentence: true, addEndOfSentence: true, maxTokenCount: i, out normalized, out charConsumed);
                ints = result is List<int> ? (List<int>)result : result.ToList();
                if (ints.Count > 0)
                {
                    ints.RemoveAt(0);
                }
                if (ints.Count > ids.Length)
                {
                    ints.RemoveAt(ints.Count - 1);
                }
                Assert.Equal(ids.Take(i - 1), ints); // Exclude the counted BoS token
                if (normalized is not null)
                {
                    Assert.Equal(normalizedText, normalized);
                }
            }

            inputText = $"{_unigramTokenizerWithSpecialTokens.BeginningOfSentenceToken}{inputText}<pad>{inputText}{_unigramTokenizerWithSpecialTokens.EndOfSentenceToken}";
            int[] expectedIds = new int[ids.Length * 2 + 3];
            expectedIds[0] = _unigramTokenizerWithSpecialTokens.BeginningOfSentenceId;
            Array.Copy(ids, 0, expectedIds, 1, ids.Length);
            expectedIds[ids.Length + 1] = _unigramTokenizerWithSpecialTokens.SpecialTokens!["<pad>"];
            Array.Copy(ids, 0, expectedIds, ids.Length + 2, ids.Length);
            expectedIds[ids.Length * 2 + 2] = _unigramTokenizerWithSpecialTokens.EndOfSentenceId;
            string expectedNormalized = $"{_unigramTokenizerWithSpecialTokens.BeginningOfSentenceToken}{normalizedText}<pad>{normalizedText}{_unigramTokenizerWithSpecialTokens.EndOfSentenceToken}";

            for (int i = 1; i <= expectedIds.Length; i++)
            {
                result = _unigramTokenizerWithSpecialTokens.EncodeToIds(inputText, addBeginningOfSentence: false, addEndOfSentence: false, maxTokenCount: i, out string? normalized, out int charConsumed);
                Assert.Equal(expectedIds.Take(i), result);
                Assert.Equal(expectedNormalized, normalized);

                result = _unigramTokenizerWithSpecialTokens.EncodeToIds(inputText.AsSpan(), addBeginningOfSentence: false, addEndOfSentence: false, maxTokenCount: i, out normalized, out charConsumed);
                Assert.Equal(expectedIds.Take(i), result);
                Assert.Equal(expectedNormalized, normalized);
            }
        }

        [Theory]
        [MemberData(nameof(UnigramTestData))]
        public void GetIndexByTokenCountTest(string inputText, string normalizedText, string decodedString, int[] ids, string[] tokens, Range[] offsets)
        {
            Assert.True(decodedString is not null);  // to make the compiler happy
            Assert.True(tokens is not null);  // to make the compiler happy
            Assert.True(offsets is not null); // to make the compiler happy

            int totalTokens = ids.Length;

            for (int i = 1; i <= totalTokens; i++)
            {
                int index = _unigramTokenizer.GetIndexByTokenCount(inputText, addBeginningOfSentence: false, addEndOfSentence: false, maxTokenCount: 1, out string? normalized, out int charConsumed);
                Assert.Equal(normalizedText, normalized);
                IReadOnlyList<int> ids1 = _unigramTokenizer.EncodeToIds(normalized!.Substring(0, index), addBeginningOfSentence: false, addEndOfSentence: false, considerNormalization: false);
                IReadOnlyList<int> ids2 = index < normalized.Length ? _unigramTokenizer.EncodeToIds(normalized!.Substring(index), addBeginningOfSentence: false, addEndOfSentence: false, considerNormalization: false) : new List<int>();
                Assert.Equal(ids, ids1.Concat(ids2).ToList());

                index = _unigramTokenizer.GetIndexByTokenCount(inputText.AsSpan(), addBeginningOfSentence: false, addEndOfSentence: false, maxTokenCount: 1, out normalized, out charConsumed);
                Assert.Equal(normalizedText, normalized);
                ids1 = _unigramTokenizer.EncodeToIds(normalized!.Substring(0, index).AsSpan(), addBeginningOfSentence: false, addEndOfSentence: false, considerNormalization: false);
                ids2 = index < normalized.Length ? _unigramTokenizer.EncodeToIds(normalized!.Substring(index).AsSpan(), addBeginningOfSentence: false, addEndOfSentence: false, considerNormalization: false) : new List<int>();
                Assert.Equal(ids, ids1.Concat(ids2).ToList());

                index = _unigramTokenizer.GetIndexByTokenCountFromEnd(inputText, addBeginningOfSentence: false, addEndOfSentence: false, maxTokenCount: 1, considerNormalization: true, out normalized, out charConsumed);
                Assert.Equal(normalizedText, normalized);
                ids1 = _unigramTokenizer.EncodeToIds(normalized!.Substring(0, index), addBeginningOfSentence: false, addEndOfSentence: false, considerNormalization: false);
                ids2 = index < normalized.Length ? _unigramTokenizer.EncodeToIds(normalized!.Substring(index), addBeginningOfSentence: false, addEndOfSentence: false, considerNormalization: false) : new List<int>();
                Assert.Equal(ids, ids1.Concat(ids2).ToList());

                index = _unigramTokenizer.GetIndexByTokenCountFromEnd(inputText.AsSpan(), addBeginningOfSentence: false, addEndOfSentence: false, maxTokenCount: 1, considerNormalization: true, out normalized, out charConsumed);
                Assert.Equal(normalizedText, normalized);
                ids1 = _unigramTokenizer.EncodeToIds(normalized!.Substring(0, index).AsSpan(), addBeginningOfSentence: false, addEndOfSentence: false, considerNormalization: false);
                ids2 = index < normalized.Length ? _unigramTokenizer.EncodeToIds(normalized!.Substring(index).AsSpan(), addBeginningOfSentence: false, addEndOfSentence: false, considerNormalization: false) : new List<int>();
                Assert.Equal(ids, ids1.Concat(ids2).ToList());
            }
        }

        [Theory]
        [MemberData(nameof(UnigramTestData))]
        public void DecodeTest(string inputText, string normalizedText, string decodedString, int[] ids, string[] tokens, Range[] offsets)
        {
            Assert.True(tokens is not null);  // to make the compiler happy
            Assert.True(offsets is not null); // to make the compiler happy
            Assert.True(inputText is not null);  // to make the compiler happy
            Assert.True(normalizedText is not null);  // to make the compiler happy

            DecodeWithTokenizerTest(_unigramTokenizer, decodedString, ids);
        }

        private static void DecodeWithTokenizerTest(SentencePieceTokenizer tokenizer, string decodedString, int[] ids)
        {
            string result = tokenizer.Decode(ids, considerSpecialTokens: false);
            Assert.Equal(decodedString, result);

            char[] buffer = new char[decodedString.Length];

            OperationStatus status = tokenizer.Decode(ids, buffer, considerSpecialTokens: false, out int idsConsumed, out int charsWritten);
            Assert.Equal(OperationStatus.Done, status);
            Assert.Equal(ids.Length, idsConsumed);
            Assert.Equal(decodedString, buffer.AsSpan().Slice(0, charsWritten).ToString());

            for (int i = 0; i < decodedString.Length - 1; i++)
            {
                status = tokenizer.Decode(ids, buffer.AsSpan().Slice(0, i), considerSpecialTokens: false, out idsConsumed, out charsWritten);
                Assert.Equal(OperationStatus.DestinationTooSmall, status);
                Assert.Equal(decodedString.AsSpan().Slice(0, charsWritten).ToString(), buffer.AsSpan().Slice(0, charsWritten).ToString());
            }
        }

        [Fact]
        public void SpecialTokensTest()
        {
            Assert.Equal("<unk>", _unigramTokenizer.UnknownToken);
            Assert.Equal(0, _unigramTokenizer.UnknownId);
            Assert.Equal("<s>", _unigramTokenizer.BeginningOfSentenceToken);
            Assert.Equal(1, _unigramTokenizer.BeginningOfSentenceId);
            Assert.Equal("</s>", _unigramTokenizer.EndOfSentenceToken);
            Assert.Equal(2, _unigramTokenizer.EndOfSentenceId);
        }

        [Fact]
        public void CreateFromVocabTest()
        {
            // Build a minimal synthetic Unigram vocab: <unk>=0, <s>=1, </s>=2, then normal tokens
            var vocab = new List<(string Piece, float Score)>
            {
                ("<unk>", 0f),
                ("<s>",   0f),
                ("</s>",  0f),
                ("▁Hello", -1f),
                (",",      -2f),
                ("▁world", -3f),
                ("!",      -4f),
            };

            SentencePieceTokenizer tokenizer = SentencePieceTokenizer.Create(
                vocab, unkId: 0, addBeginningOfSentence: false, addEndOfSentence: false);

            Assert.Equal("<unk>", tokenizer.UnknownToken);
            Assert.Equal(0, tokenizer.UnknownId);
            Assert.Equal("<s>", tokenizer.BeginningOfSentenceToken);
            Assert.Equal(1, tokenizer.BeginningOfSentenceId);
            Assert.Equal("</s>", tokenizer.EndOfSentenceToken);
            Assert.Equal(2, tokenizer.EndOfSentenceId);

            IReadOnlyList<int> ids = tokenizer.EncodeToIds("Hello, world!", addBeginningOfSentence: false, addEndOfSentence: false);
            Assert.Equal(new[] { 3, 4, 5, 6 }, ids);

            string decoded = tokenizer.Decode(ids, considerSpecialTokens: false);
            Assert.Equal("Hello, world!", decoded);
        }

        [Fact]
        public void CreateFromVocabNullTest()
        {
            Assert.Throws<ArgumentNullException>(() =>
                SentencePieceTokenizer.Create((IEnumerable<(string Piece, float Score)>)null!, unkId: 0));
        }

        [Fact]
        public void CreateFromVocabInvalidUnkIdTest()
        {
            var vocab = new List<(string Piece, float Score)> { ("a", 0f) };
            Assert.Throws<ArgumentOutOfRangeException>(() =>
                SentencePieceTokenizer.Create(vocab, unkId: 5));
        }

        [Fact]
        public void CreateFromTokenizerJsonTest()
        {
            using Stream jsonStream = File.OpenRead(Path.Combine("Paraphrase-multilingual-MiniLM-L12-v2", "tokenizer.json"));
            SentencePieceTokenizer jsonTokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(
                jsonStream, addBeginningOfSentence: false, addEndOfSentence: false);

            // The tokenizer.json vocab has <s>=0, <pad>=1, </s>=2, <unk>=3, then normal tokens
            // (shifted +1 relative to .model which has <unk>=0, <s>=1, </s>=2)
            Assert.Equal("<unk>", jsonTokenizer.UnknownToken);
            Assert.Equal(3, jsonTokenizer.UnknownId);
            Assert.Equal("<s>", jsonTokenizer.BeginningOfSentenceToken);
            Assert.Equal(0, jsonTokenizer.BeginningOfSentenceId);
            Assert.Equal("</s>", jsonTokenizer.EndOfSentenceToken);
            Assert.Equal(2, jsonTokenizer.EndOfSentenceId);

            // Pieces produced should match the .model tokenizer; IDs are shifted by +1
            IReadOnlyList<EncodedToken> jsonTokens = jsonTokenizer.EncodeToTokens("Hello, world!", out _, addBeginningOfSentence: false, addEndOfSentence: false);
            IReadOnlyList<EncodedToken> modelTokens = _unigramTokenizer.EncodeToTokens("Hello, world!", out _, addBeginningOfSentence: false, addEndOfSentence: false);

            Assert.Equal(modelTokens.Count, jsonTokens.Count);
            for (int i = 0; i < modelTokens.Count; i++)
            {
                Assert.Equal(modelTokens[i].Value, jsonTokens[i].Value);
                // JSON IDs are offset by 1 from the .model IDs for normal tokens
                Assert.Equal(modelTokens[i].Id + 1, jsonTokens[i].Id);
            }
        }

        [Fact]
        public void CreateFromTokenizerJsonNullStreamTest()
        {
            Assert.Throws<ArgumentNullException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(null!));
        }

        [Fact]
        public void CreateFromTokenizerJsonNormalizationTest()
        {
            // Verify that the JSON tokenizer applies the precompiled charsmap normalization
            // (same normalization as the .model tokenizer)
            using Stream jsonStream = File.OpenRead(Path.Combine("Paraphrase-multilingual-MiniLM-L12-v2", "tokenizer.json"));
            SentencePieceTokenizer jsonTokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(
                jsonStream, addBeginningOfSentence: false, addEndOfSentence: false);

            // "㍻" normalizes to "平成" via the precompiled charsmap (NFKC normalization)
            IReadOnlyList<int> jsonIds = jsonTokenizer.EncodeToIds("㍻", addBeginningOfSentence: false, addEndOfSentence: false);
            IReadOnlyList<int> modelIds = _unigramTokenizer.EncodeToIds("㍻", addBeginningOfSentence: false, addEndOfSentence: false);

            Assert.Equal(modelIds.Count, jsonIds.Count);
            for (int i = 0; i < modelIds.Count; i++)
            {
                Assert.Equal(modelIds[i] + 1, jsonIds[i]);
            }
        }

        public static IEnumerable<object[]> ScoreTieTestData()
        {
            // repeated character, repeat count, Hugging Face tokenizers ids (tokenizer.json), SentencePiece ids (.model)
            yield return new object[] { 'a', 12, new int[] { 10, 11, 83151, 83151 }, new int[] { 9, 83150, 83150, 10 } };
            yield return new object[] { '\u0430', 8, new int[] { 252, 59, 11430, 11430, 11430 }, new int[] { 251, 11429, 11429, 11429, 58 } };
            yield return new object[] { '\u2500', 11, new int[] { 6, 86834, 78744, 78744, 78744, 78744, 78744 }, new int[] { 5, 78743, 78743, 78743, 78743, 78743, 86833 } };
            yield return new object[] { '0', 26, new int[] { 2445, 181155, 197094, 197094, 197094 }, new int[] { 2444, 197093, 197093, 197093, 181154 } };
            yield return new object[] { '=', 39, new int[] { 182906, 69112, 69112, 241859, 241859 }, new int[] { 182905, 69111, 241858, 241858, 69111 } };
        }

        [Theory]
        [MemberData(nameof(ScoreTieTestData))]
        public void CreateFromTokenizerJsonResolvesScoreTiesLikeHuggingFace(char repeatedChar, int count, int[] expectedJsonIds, int[] expectedModelIds)
        {
            // These inputs have several segmentations with the same total score (the same pieces in a different order).
            // Hugging Face tokenizers scores in double precision and SentencePiece in single precision, so they resolve
            // such ties differently. The tokenizer.json tokenizer should match the former and the .model tokenizer the latter.
            string text = new string(repeatedChar, count);

            Assert.Equal(expectedModelIds, _unigramTokenizer.EncodeToIds(text, addBeginningOfSentence: false, addEndOfSentence: false));

            using Stream jsonStream = File.OpenRead(Path.Combine("Paraphrase-multilingual-MiniLM-L12-v2", "tokenizer.json"));
            SentencePieceTokenizer jsonTokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(
                jsonStream, addBeginningOfSentence: false, addEndOfSentence: false);

            Assert.Equal(expectedJsonIds, jsonTokenizer.EncodeToIds(text, addBeginningOfSentence: false, addEndOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonReadsScoresInDoublePrecision()
        {
            // Many tokenizer.json scores are not exact float values. Reading them as float changes how this input is split;
            // Hugging Face tokenizers reads them as double and gives ▁test, 99, 999, 99.
            using Stream jsonStream = File.OpenRead(Path.Combine("Paraphrase-multilingual-MiniLM-L12-v2", "tokenizer.json"));
            SentencePieceTokenizer jsonTokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(
                jsonStream, addBeginningOfSentence: false, addEndOfSentence: false);

            Assert.Equal(new int[] { 3034, 5046, 65040, 5046 }, jsonTokenizer.EncodeToIds("test9999999", addBeginningOfSentence: false, addEndOfSentence: false));
        }

        public static IEnumerable<object[]> WordScoringTestData()
        {
            // text, Hugging Face tokenizers ids (tokenizer.json), SentencePiece ids (.model)
            yield return new object[] { "a test9999999", new int[] { 10, 3034, 5046, 65040, 5046 }, new int[] { 9, 3033, 65039, 5045, 5045 } };
            yield return new object[] { "test test9999999999", new int[] { 3034, 3034, 5046, 65040, 5046, 65040 }, new int[] { 3033, 3033, 5045, 5045, 65039, 65039 } };
            yield return new object[] { "\u043F\u0440\u0438\u0432\u0435\u0442 test9999999Welt", new int[] { 146038, 3034, 5046, 65040, 5046, 1456, 6704 }, new int[] { 146037, 3033, 5045, 5045, 65039, 1455, 6703 } };
        }

        [Theory]
        [MemberData(nameof(WordScoringTestData))]
        public void CreateFromTokenizerJsonScoresEachWordSeparately(string text, int[] expectedJsonIds, int[] expectedModelIds)
        {
            // Hugging Face tokenizers runs the model on each pre-tokenized word on its own, so the words before "test999..."
            // don't change how its score ties are resolved. SentencePiece scores the whole text at once.
            Assert.Equal(expectedModelIds, _unigramTokenizer.EncodeToIds(text, addBeginningOfSentence: false, addEndOfSentence: false));

            using Stream jsonStream = File.OpenRead(Path.Combine("Paraphrase-multilingual-MiniLM-L12-v2", "tokenizer.json"));
            SentencePieceTokenizer jsonTokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(
                jsonStream, addBeginningOfSentence: false, addEndOfSentence: false);

            Assert.Equal(expectedJsonIds, jsonTokenizer.EncodeToIds(text, addBeginningOfSentence: false, addEndOfSentence: false));
            Assert.Equal(expectedJsonIds, jsonTokenizer.EncodeToTokens(text, out _, addBeginningOfSentence: false, addEndOfSentence: false).Select(t => t.Id));
        }

        // Vocab for the pre-tokenizer split tests. "▁a▁b", "▁▁b" and "a▁b" cross a word boundary and score higher than the
        // pieces they replace, so they are chosen only when the whole text is scored as one word.
        private const string WordScoringVocab =
            "\"vocab\": [[\"<unk>\", 0.0], [\"\u2581\", -2.0], [\"a\", -2.0], [\"b\", -2.0], [\"\u2581a\", -1.0], [\"\u2581b\", -1.0], " +
            "[\"\u2581a\u2581b\", -0.5], [\"\u2581\u2581b\", -0.5], [\"a\u2581b\", -0.5]]";

        [Theory]
        // Metaspace splits the text into words at each "▁" unless "split" is false. A missing or null "split" means true.
        [InlineData("""{ "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true }""", "a b", new[] { "\u2581a", "\u2581b" })]
        [InlineData("""{ "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true, "split": null }""", "a b", new[] { "\u2581a", "\u2581b" })]
        // Each "▁" in a run starts its own word.
        [InlineData("""{ "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true, "split": true }""", "a  b", new[] { "\u2581a", "\u2581", "\u2581b" })]
        // Without a prefix space, the first word has no "▁".
        [InlineData("""{ "type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "never" }""", "a b", new[] { "a", "\u2581b" })]
        [InlineData("""{ "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true, "split": false }""", "a b", new[] { "\u2581a\u2581b" })]
        // WhitespaceSplit and Whitespace split the text into words even when Metaspace doesn't.
        [InlineData("""{ "type": "Sequence", "pretokenizers": [{ "type": "WhitespaceSplit" }, { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true, "split": false }] }""", "a b", new[] { "\u2581a", "\u2581b" })]
        [InlineData("""{ "type": "Sequence", "pretokenizers": [{ "type": "Whitespace" }, { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true, "split": false }] }""", "a b", new[] { "\u2581a", "\u2581b" })]
        // After Metaspace, the spaces are already replaced by "▁", so WhitespaceSplit has nothing to split at.
        [InlineData("""{ "type": "Sequence", "pretokenizers": [{ "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true, "split": false }, { "type": "WhitespaceSplit" }] }""", "a b", new[] { "\u2581a\u2581b" })]
        [InlineData("""{ "type": "Sequence", "pretokenizers": [{ "type": "Sequence", "pretokenizers": [{ "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true, "split": false }] }, { "type": "WhitespaceSplit" }] }""", "a b", new[] { "\u2581a\u2581b" })]
        // WhitespaceSplit splits the text only at whitespace, so a "▁" that was in the text doesn't start a word. Metaspace splits at it.
        [InlineData("""{ "type": "Sequence", "pretokenizers": [{ "type": "WhitespaceSplit" }, { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true, "split": false }] }""", "a\u2581b", new[] { "\u2581a\u2581b" })]
        [InlineData("""{ "type": "Sequence", "pretokenizers": [{ "type": "WhitespaceSplit" }, { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true, "split": false }] }""", "a\u2581b  b ", new[] { "\u2581a\u2581b", "\u2581b" })]
        [InlineData("""{ "type": "Sequence", "pretokenizers": [{ "type": "Sequence", "pretokenizers": [{ "type": "WhitespaceSplit" }] }, { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true, "split": false }] }""", "a\u2581b", new[] { "\u2581a\u2581b" })]
        [InlineData("""{ "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true }""", "a\u2581b", new[] { "\u2581a", "\u2581b" })]
        [InlineData("""{ "type": "Sequence", "pretokenizers": [{ "type": "WhitespaceSplit" }, { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true }] }""", "a\u2581b", new[] { "\u2581a", "\u2581b" })]
        public void CreateFromTokenizerJsonScoresEachPreTokenizedWordSeparately(string preTokenizer, string text, string[] expectedTokens)
        {
            // The expected tokens are what Hugging Face tokenizers gives for the same tokenizer.json.
            string json = $$"""
                {
                  "pre_tokenizer": {{preTokenizer}},
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    {{WordScoringVocab}}
                  }
                }
                """;

            Assert.Equal(expectedTokens, JsonUnigramTokens(json, text));
        }

        [Fact]
        public void CreateFromTokenizerJsonWhitespaceAfterMetaspaceSplitsWords()
        {
            // Unlike WhitespaceSplit, Whitespace still splits the text after Metaspace: Hugging Face splits "▁" from the letters next
            // to it. Without "▁a" or "▁b" pieces, splitting the text at each "▁" gives the same tokens, and "▁a▁b" isn't used.
            string json = """
                {
                  "pre_tokenizer": { "type": "Sequence", "pretokenizers": [{ "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true, "split": false }, { "type": "Whitespace" }] },
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["\u2581", -2.0], ["a", -2.0], ["b", -2.0], ["\u2581a\u2581b", -0.5]]
                  }
                }
                """;

            // The expected tokens are what Hugging Face tokenizers gives for the same tokenizer.json.
            Assert.Equal(new[] { "\u2581", "a", "\u2581", "b" }, JsonUnigramTokens(json, "a b"));
        }

        [Fact]
        public void CreateFromTokenizerJsonWhitespaceSplitKeepsTextMarkerInWord()
        {
            // WhitespaceSplit splits the text only at whitespace, so "a▁b" stays one word while the space after it starts a new
            // one. Hugging Face tokenizers gives "▁a▁b" (6) and "▁b" (5).
            string json = $$"""
                {
                  "pre_tokenizer": { "type": "Sequence", "pretokenizers": [{ "type": "WhitespaceSplit" }, { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true, "split": false }] },
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    {{WordScoringVocab}}
                  }
                }
                """;

            using Stream stream = new MemoryStream(Encoding.UTF8.GetBytes(json));
            SentencePieceTokenizer tokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false, addEndOfSentence: false);
            const string text = "a\u2581b b";

            Assert.Equal(new[] { 6, 5 }, tokenizer.EncodeToIds(text, addBeginningOfSentence: false, addEndOfSentence: false));
            Assert.Equal(new[] { 6, 5 }, tokenizer.EncodeToTokens(text, out _, addBeginningOfSentence: false, addEndOfSentence: false).Select(t => t.Id));
            Assert.Equal(2, tokenizer.CountTokens(text, addBeginningOfSentence: false, addEndOfSentence: false));
            Assert.Equal(0, tokenizer.GetIndexByTokenCountFromEnd(text, addBeginningOfSentence: false, addEndOfSentence: false, maxTokenCount: 2, considerNormalization: true, out string? normalizedText, out int tokenCount));
            Assert.Equal(("\u2581a\u2581b\u2581b", 2), (normalizedText, tokenCount));

            // Text that is already normalized has no whitespace left, so each "▁" in it starts a word.
            Assert.Equal(3, tokenizer.CountTokens("\u2581a\u2581b\u2581b", addBeginningOfSentence: false, addEndOfSentence: false, considerPreTokenization: true, considerNormalization: false, out _, out _));
        }

        [Theory]
        // A normalizer that changes the text runs first, as in Hugging Face tokenizers, and WhitespaceSplit then splits only where
        // whitespace is left: a "▁" from the text or from the normalizer stays in its word.
        [InlineData("""{ "type": "Lowercase" }""", "A\u2581B b", new[] { "\u2581a\u2581b", "\u2581b" })]
        [InlineData("""{ "type": "Replace", "pattern": { "String": " " }, "content": "\u2581" }""", "a b", new[] { "\u2581a\u2581b" })]
        [InlineData("""{ "type": "Lowercase" }""", "A B", new[] { "\u2581a", "\u2581b" })]
        public void CreateFromTokenizerJsonWhitespaceSplitAfterNormalizer(string normalizer, string text, string[] expectedTokens)
        {
            // The expected tokens are what Hugging Face tokenizers gives for the same tokenizer.json.
            string json = $$"""
                {
                  "normalizer": {{normalizer}},
                  "pre_tokenizer": { "type": "Sequence", "pretokenizers": [{ "type": "WhitespaceSplit" }, { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true, "split": false }] },
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    {{WordScoringVocab}}
                  }
                }
                """;

            Assert.Equal(expectedTokens, JsonUnigramTokens(json, text));
        }

        [Fact]
        public void CreateFromTokenizerJsonNonBooleanSplitThrows()
        {
            // Hugging Face tokenizers only accepts a boolean or null Metaspace 'split'.
            string json = """
                {
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["a", -1.0]]
                  },
                  "pre_tokenizer": { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true, "split": "true" }
                }
                """;

            using Stream stream = new MemoryStream(Encoding.UTF8.GetBytes(json));
            Assert.Throws<InvalidDataException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false));
        }

        [Theory]
        [InlineData(true)]
        [InlineData(false)]
        public void CreateFromTokenizerJsonScoresWholeTextWithoutPreTokenization(bool considerPreTokenization)
        {
            // Without pre-tokenization, the model scores the whole text as one word, as the Hugging Face tokenizers model does
            // when it runs on the text directly. "▁a▁b" then wins over "▁a" "▁b".
            string json = $$"""
                {
                  "pre_tokenizer": { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true },
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    {{WordScoringVocab}}
                  }
                }
                """;

            using Stream stream = new MemoryStream(Encoding.UTF8.GetBytes(json));
            SentencePieceTokenizer tokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false, addEndOfSentence: false);
            Tokenizer baseTokenizer = tokenizer;
            const string text = "a b";
            const string expectedNormalizedText = "\u2581a\u2581b";
            int[] expectedIds = considerPreTokenization ? new[] { 4, 5 } : new[] { 6 };

            Assert.Equal(expectedIds, tokenizer.EncodeToIds(text, addBeginningOfSentence: false, addEndOfSentence: false, considerPreTokenization));
            Assert.Equal(expectedIds, tokenizer.EncodeToIds(text.AsSpan(), addBeginningOfSentence: false, addEndOfSentence: false, considerPreTokenization));
            Assert.Equal(expectedIds, tokenizer.EncodeToIds(text, addBeginningOfSentence: false, addEndOfSentence: false, maxTokenCount: 10, out _, out _, considerPreTokenization));
            Assert.Equal(expectedIds, tokenizer.EncodeToIds(text.AsSpan(), addBeginningOfSentence: false, addEndOfSentence: false, maxTokenCount: 10, out _, out _, considerPreTokenization));
            Assert.Equal(expectedIds, baseTokenizer.EncodeToIds(text, considerPreTokenization));
            Assert.Equal(expectedIds, tokenizer.EncodeToTokens(text, out _, addBeginningOfSentence: false, addEndOfSentence: false, considerPreTokenization).Select(t => t.Id));
            Assert.Equal(expectedIds, tokenizer.EncodeToTokens(text.AsSpan(), out _, addBeginningOfSentence: false, addEndOfSentence: false, considerPreTokenization).Select(t => t.Id));
            Assert.Equal(expectedIds, baseTokenizer.EncodeToTokens(text, out _, considerPreTokenization).Select(t => t.Id));

            Assert.Equal(expectedIds.Length, tokenizer.CountTokens(text, addBeginningOfSentence: false, addEndOfSentence: false, considerPreTokenization));
            Assert.Equal(expectedIds.Length, tokenizer.CountTokens(text.AsSpan(), addBeginningOfSentence: false, addEndOfSentence: false, considerPreTokenization));
            Assert.Equal(expectedIds.Length, tokenizer.CountTokens(text, addBeginningOfSentence: false, addEndOfSentence: false, considerPreTokenization, considerNormalization: true, out _, out _));
            Assert.Equal(expectedIds.Length, tokenizer.CountTokens(text.AsSpan(), addBeginningOfSentence: false, addEndOfSentence: false, considerPreTokenization, considerNormalization: true, out _, out _));
            Assert.Equal(expectedIds.Length, baseTokenizer.CountTokens(text, considerPreTokenization));

            // With room for one token: "▁a" from the start and "▁b" from the end, or the whole text either way.
            int expectedIndex = considerPreTokenization ? 2 : expectedNormalizedText.Length;
            int expectedIndexFromEnd = considerPreTokenization ? 2 : 0;
            string? normalizedText;
            int tokenCount;

            Assert.Equal(expectedIndex, tokenizer.GetIndexByTokenCount(text, addBeginningOfSentence: false, addEndOfSentence: false, maxTokenCount: 1, out normalizedText, out tokenCount, considerPreTokenization));
            Assert.Equal((expectedNormalizedText, 1), (normalizedText, tokenCount));
            Assert.Equal(expectedIndex, tokenizer.GetIndexByTokenCount(text.AsSpan(), addBeginningOfSentence: false, addEndOfSentence: false, maxTokenCount: 1, out normalizedText, out tokenCount, considerPreTokenization));
            Assert.Equal((expectedNormalizedText, 1), (normalizedText, tokenCount));
            Assert.Equal(expectedIndex, baseTokenizer.GetIndexByTokenCount(text, maxTokenCount: 1, out normalizedText, out tokenCount, considerPreTokenization));
            Assert.Equal((expectedNormalizedText, 1), (normalizedText, tokenCount));
            Assert.Equal(expectedIndexFromEnd, baseTokenizer.GetIndexByTokenCountFromEnd(text, maxTokenCount: 1, out normalizedText, out tokenCount, considerPreTokenization));
            Assert.Equal((expectedNormalizedText, 1), (normalizedText, tokenCount));

            // These overloads have no considerPreTokenization parameter, so they always score each word separately.
            Assert.Equal(2, tokenizer.GetIndexByTokenCountFromEnd(text, addBeginningOfSentence: false, addEndOfSentence: false, maxTokenCount: 1, considerNormalization: true, out normalizedText, out tokenCount));
            Assert.Equal((expectedNormalizedText, 1), (normalizedText, tokenCount));
            Assert.Equal(2, tokenizer.GetIndexByTokenCountFromEnd(text.AsSpan(), addBeginningOfSentence: false, addEndOfSentence: false, maxTokenCount: 1, considerNormalization: true, out normalizedText, out tokenCount));
            Assert.Equal((expectedNormalizedText, 1), (normalizedText, tokenCount));
        }

        [Theory]
        [InlineData(true, 5)]
        [InlineData(false, 3)]
        public void CreateFromTokenizerJsonWithSpecialTokenScoresWholeTextWithoutPreTokenization(bool considerPreTokenization, int expectedCount)
        {
            // The text on each side of a special token is encoded on its own, and is split into words only with
            // pre-tokenization: "a b" gives two pieces with it, and one ("▁a▁b" or "a▁b") without it.
            string json = """
                {
                  "added_tokens": [ { "id": 8, "content": "<sep>", "special": true } ],
                  "pre_tokenizer": { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true },
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["\u2581", -2.0], ["a", -2.0], ["b", -2.0], ["\u2581a", -1.0], ["\u2581b", -1.0],
                              ["\u2581a\u2581b", -0.5], ["a\u2581b", -0.5], ["<sep>", 0.0]]
                  }
                }
                """;

            using Stream stream = new MemoryStream(Encoding.UTF8.GetBytes(json));
            SentencePieceTokenizer tokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false, addEndOfSentence: false);
            Tokenizer baseTokenizer = tokenizer;

            Assert.Equal(expectedCount, tokenizer.EncodeToIds("a b<sep>a b", addBeginningOfSentence: false, addEndOfSentence: false, considerPreTokenization).Count);
            Assert.Equal(expectedCount, tokenizer.EncodeToTokens("a b<sep>a b", out _, addBeginningOfSentence: false, addEndOfSentence: false, considerPreTokenization).Count);
            Assert.Equal(expectedCount, tokenizer.CountTokens("a b<sep>a b", addBeginningOfSentence: false, addEndOfSentence: false, considerPreTokenization));
            Assert.Equal(0, baseTokenizer.GetIndexByTokenCountFromEnd("a b<sep>a b", maxTokenCount: 10, out _, out int tokenCount, considerPreTokenization));
            Assert.Equal(expectedCount, tokenCount);
            Assert.Equal(0, baseTokenizer.GetIndexByTokenCountFromEnd("a b", maxTokenCount: 10, out _, out tokenCount, considerPreTokenization));
            Assert.Equal(considerPreTokenization ? 2 : 1, tokenCount);
        }

        [Fact]
        public void CreateFromVocabNoSpecialTokensTest()
        {
            // Vocab without <s>/<pad>/</s> — resembles bge-m3/potion layout.
            // Verify that real pieces (e.g. ",") are not marked Control and remain encodable.
            var vocab = new List<(string Piece, float Score)>
            {
                ("[PAD]", 0f),   // 0
                ("[UNK]", 0f),   // 1
                (",",     -1f),  // 2
                ("▁Hello", -2f), // 3
                ("▁world", -3f), // 4
                ("!",     -4f),  // 5
            };

            SentencePieceTokenizer tokenizer = SentencePieceTokenizer.Create(
                vocab, unkId: 1, addBeginningOfSentence: false, addEndOfSentence: false);

            // "," must be in the vocabulary and encodable (not silently dropped as Control)
            IReadOnlyList<int> ids = tokenizer.EncodeToIds("Hello, world!", addBeginningOfSentence: false, addEndOfSentence: false);
            Assert.Contains(2, ids); // id 2 is ","
        }

        [Fact]
        public void CreateFromVocabBosRequiredButAbsentTest()
        {
            // Vocab without <s>: addBeginningOfSentence:true should throw rather than emit index 0.
            var vocab = new List<(string Piece, float Score)>
            {
                ("[UNK]", 0f),
                ("▁Hello", -1f),
            };

            Assert.Throws<ArgumentException>(() =>
                SentencePieceTokenizer.Create(vocab, unkId: 0, addBeginningOfSentence: true));
        }

        [Fact]
        public void CreateFromTokenizerJsonSequenceNormalizerWithExtraStepsTest()
        {
            // A Sequence normalizer that interleaves the precompiled map with Nmt and a collapsing Replace builds the
            // managed normalizer chain (Nmt is content-modifying) and loads rather than failing.
            string json = """
                {
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["a", -1.0]]
                  },
                  "normalizer": {
                    "type": "Sequence",
                    "normalizers": [
                      { "type": "Nmt" },
                      { "type": "Precompiled", "precompiled_charsmap": "" },
                      { "type": "Replace", "pattern": { "Regex": " {2,}" }, "content": "\u2581" }
                    ]
                  }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            SentencePieceTokenizer tokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false);
            Assert.NotNull(tokenizer);
        }

        [Fact]
        public void CreateFromTokenizerJsonAppliesStandaloneNmtNormalizer()
        {
            // A normalizer that is only Nmt must still be applied: U+200B (zero-width space) maps to a regular space.
            string json = """
                {
                  "normalizer": { "type": "Nmt" },
                  "pre_tokenizer": { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true },
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["\u2581a", -1.0], ["\u2581b", -1.0]]
                  }
                }
                """;

            Assert.Equal(new[] { "\u2581a", "\u2581b" }, JsonUnigramTokens(json, "a\u200Bb"));
        }

        // Vocab shared by the remove_extra_whitespaces deduction tests; "▁" is its own piece so a preserved
        // extra space surfaces as an extra token.
        private const string WhitespaceDeductionVocab =
            "\"vocab\": [[\"<unk>\", 0.0], [\"\u2581a\", -1.0], [\"\u2581b\", -1.0], [\"\u2581\", -3.0], [\"a\", -10.0], [\"b\", -10.0]]";

        [Fact]
        public void CreateFromTokenizerJsonDeducesRemoveExtraWhitespacesFromReplaceStep()
        {
            // HF encodes remove_extra_whitespaces as a Strip + Replace(" {2,}" -> "▁"); the collapsing Replace
            // ALONE (no sibling Strip) must enable whitespace collapsing so "a  b" collapses to two pieces.
            string json = $$"""
                {
                  "normalizer": {
                    "type": "Sequence",
                    "normalizers": [
                      { "type": "Replace", "pattern": { "Regex": " {2,}" }, "content": "\u2581" }
                    ]
                  },
                  "pre_tokenizer": { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true },
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    {{WhitespaceDeductionVocab}}
                  }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            SentencePieceTokenizer tokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false, addEndOfSentence: false);

            Assert.Equal(2, tokenizer.CountTokens("a  b", addBeginningOfSentence: false, addEndOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonDeducesRemoveExtraWhitespacesFromStripStep()
        {
            // A right-Strip alone (no Replace) also marks the behavior.
            string json = $$"""
                {
                  "normalizer": {
                    "type": "Sequence",
                    "normalizers": [
                      { "type": "Strip", "strip_left": false, "strip_right": true }
                    ]
                  },
                  "pre_tokenizer": { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true },
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    {{WhitespaceDeductionVocab}}
                  }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            SentencePieceTokenizer tokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false, addEndOfSentence: false);

            Assert.Equal(2, tokenizer.CountTokens("a  b", addBeginningOfSentence: false, addEndOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonNoCollapseStepPreservesExtraWhitespace()
        {
            // Without a Strip/Replace collapsing step (e.g. older bare-Precompiled files), remove_extra_whitespaces
            // is deduced false to match the HF fast-tokenizer runtime, so the extra space is preserved as a token.
            string json = $$"""
                {
                  "normalizer": { "type": "Precompiled", "precompiled_charsmap": "" },
                  "pre_tokenizer": { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true },
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    {{WhitespaceDeductionVocab}}
                  }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            SentencePieceTokenizer tokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false, addEndOfSentence: false);

            Assert.Equal(3, tokenizer.CountTokens("a  b", addBeginningOfSentence: false, addEndOfSentence: false));
        }

        private static string[] JsonUnigramTokens(string json, string text)
        {
            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            SentencePieceTokenizer tokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false, addEndOfSentence: false);
            return tokenizer.EncodeToTokens(text, out _, addBeginningOfSentence: false, addEndOfSentence: false).Select(t => t.Value).ToArray();
        }

        private static string? JsonUnigramNormalizedText(string json, string text)
        {
            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            SentencePieceTokenizer tokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false, addEndOfSentence: false);
            tokenizer.EncodeToTokens(text, out string? normalizedText, addBeginningOfSentence: false, addEndOfSentence: false);
            return normalizedText;
        }

        [Fact]
        public void CreateFromTokenizerJsonAppliesAnchoredRegexReplaceNormalizer()
        {
            // Regression: a zero-width/anchored regex match at offset 0 (e.g. "^") must still insert the content.
            string json = """
                {
                  "normalizer": { "type": "Replace", "pattern": { "Regex": "^" }, "content": "X" },
                  "pre_tokenizer": { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true },
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["\u2581Xab", -1.0]]
                  }
                }
                """;

            Assert.Equal(new[] { "\u2581Xab" }, JsonUnigramTokens(json, "ab"));
        }

        [Fact]
        public void CreateFromTokenizerJsonRegexReplaceContentIsLiteral()
        {
            // Regression: a '$' in the Replace content is substituted literally (Hugging Face semantics), not as a
            // regex replacement reference such as "$0". Exercises both the net8 span path and the net48 string path.
            string json = """
                {
                  "normalizer": { "type": "Replace", "pattern": { "Regex": "a" }, "content": "$0X" },
                  "pre_tokenizer": { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true },
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["\u2581$0X", -1.0]]
                  }
                }
                """;

            Assert.Equal(new[] { "\u2581$0X" }, JsonUnigramTokens(json, "a"));
        }

        [Fact]
        public void CreateFromTokenizerJsonAppliesPunctuationReplaceNormalizer()
        {
            // A content-modifying Replace (punctuation splitting, as model2vec/potion uses) must be applied before
            // Metaspace, so "a,b" is split into separate pieces rather than tokenized as one run.
            string json = """
                {
                  "normalizer": { "type": "Replace", "pattern": { "String": "," }, "content": " , " },
                  "pre_tokenizer": { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true },
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["\u2581a", -1.0], ["\u2581,", -1.0], ["\u2581b", -1.0]]
                  }
                }
                """;

            Assert.Equal(new[] { "\u2581a", "\u2581,", "\u2581b" }, JsonUnigramTokens(json, "a,b"));
        }

        [Fact]
        public void CreateFromTokenizerJsonAppliesLowercaseNormalizer()
        {
            // A Lowercase normalizer step must run before encoding so upper-case input maps to the lower-case piece.
            string json = """
                {
                  "normalizer": { "type": "Lowercase" },
                  "pre_tokenizer": { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true },
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["\u2581hello", -1.0]]
                  }
                }
                """;

            Assert.Equal(new[] { "\u2581hello" }, JsonUnigramTokens(json, "HELLO"));
        }

        [Fact]
        public void CreateFromTokenizerJsonAppliesNmtNormalizer()
        {
            // Nmt maps format characters (e.g. U+200B zero-width space) to a regular space; combined with a rich
            // step it runs in the chain, so "A\u200BB" normalizes to two space-separated pieces.
            string json = """
                {
                  "normalizer": { "type": "Sequence", "normalizers": [ { "type": "Nmt" }, { "type": "Lowercase" } ] },
                  "pre_tokenizer": { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true },
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["\u2581a", -1.0], ["\u2581b", -1.0]]
                  }
                }
                """;

            Assert.Equal(new[] { "\u2581a", "\u2581b" }, JsonUnigramTokens(json, "A\u200BB"));
        }

        [Fact]
        public void CreateFromTokenizerJsonAppliesNfkcNormalizer()
        {
            // An NFKC normalizer step must run before encoding so the circled digit U+2460 maps to "1".
            string json = """
                {
                  "normalizer": { "type": "NFKC" },
                  "pre_tokenizer": { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true },
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["\u25811", -1.0]]
                  }
                }
                """;

            Assert.Equal(new[] { "\u25811" }, JsonUnigramTokens(json, "\u2460"));
        }

        // A tokenizer.json with the given normalizer and a vocabulary that tells "cafe" and the precomposed "café" apart.
        private static string TokenizerJson(string normalizer) => $$"""
            {
              "normalizer": {{normalizer}},
              "pre_tokenizer": { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true },
              "model": {
                "type": "Unigram",
                "unk_id": 0,
                "vocab": [["<unk>", 0.0], ["\u2581cafe", -1.0], ["\u2581caf\u00e9", -1.0]]
              }
            }
            """;

        [Fact]
        public void CreateFromTokenizerJsonAppliesStripAccentsNormalizer()
        {
            // Like the Hugging Face one, a StripAccents normalizer step removes the combining marks without decomposing the text: it removes
            // the separate accent of "cafe\u0301" but keeps the precomposed "café", unless an NFD step decomposes it first.
            string stripAccents = TokenizerJson("""{ "type": "StripAccents" }""");
            Assert.Equal(new[] { "\u2581cafe" }, JsonUnigramTokens(stripAccents, "cafe\u0301"));
            Assert.Equal(new[] { "\u2581caf\u00e9" }, JsonUnigramTokens(stripAccents, "caf\u00e9"));
            Assert.Equal(new[] { "\u2581cafe" }, JsonUnigramTokens(TokenizerJson("""{ "type": "Sequence", "normalizers": [ { "type": "NFD" }, { "type": "StripAccents" } ] }"""), "caf\u00e9"));
        }

        // StripAccents removes all the combining marks (the Mark category), as Hugging Face does, not only the non-spacing ones: a spacing
        // mark (U+093E DEVANAGARI VOWEL SIGN AA), an enclosing mark (U+20DD COMBINING ENCLOSING CIRCLE), and the variation selector (U+FE0F)
        // and enclosing mark (U+20E3) of a keycap.
        [Theory]
        [InlineData("\u0915\u093E", "\u2581\u0915")]
        [InlineData("a\u20DD", "\u2581a")]
        [InlineData("1\uFE0F\u20E3", "\u25811")]
        public void CreateFromTokenizerJsonStripAccentsDropsSpacingAndEnclosingMarks(string text, string expectedNormalizedText)
        {
            Assert.Equal(expectedNormalizedText, JsonUnigramNormalizedText(TokenizerJson("""{ "type": "StripAccents" }"""), text));
        }

        [Fact]
        public void CreateFromTokenizerJsonStripAccentsKeepsUFFFE()
        {
            // U+FFFE isn't a combining mark, so StripAccents keeps it, as Hugging Face does, rather than throwing like string.Normalize.
            Assert.Equal("\u2581a\uFFFEb", JsonUnigramNormalizedText(TokenizerJson("""{ "type": "StripAccents" }"""), "a\uFFFEb"));
        }

        // Lone surrogates become U+FFFD before the normalizer steps run, whatever they are, so Normalizer.Normalize gives the same text as
        // EncodeToTokens, which converts the text to UTF-8 first, and Unicode normalization doesn't throw on them. The cases are a high
        // surrogate followed by a letter, a high surrogate at the end, a lone low surrogate, a text cut in the middle of a surrogate pair at
        // both ends, and a complete surrogate pair, which is kept.
        [Theory]
        [InlineData("""{ "type": "StripAccents" }""")]
        [InlineData("""{ "type": "Lowercase" }""")]
        [InlineData("""{ "type": "NFKC" }""")]
        public void CreateFromTokenizerJsonChainReplacesLoneSurrogates(string normalizer)
        {
            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(TokenizerJson(normalizer)));
            SentencePieceTokenizer tokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false, addEndOfSentence: false);

            (string Text, string Expected)[] cases =
            [
                ("a\uD800b", "\u2581a\uFFFDb"),
                ("a\uD800", "\u2581a\uFFFD"),
                ("a\uDC00b", "\u2581a\uFFFDb"),
                ("\uDC00a\uD800", "\u2581\uFFFDa\uFFFD"),
                ("a\U0001F600b", "\u2581a\U0001F600b"),
            ];

            foreach ((string text, string expected) in cases)
            {
                Assert.Equal(expected, tokenizer.Normalizer!.Normalize(text));
                tokenizer.EncodeToTokens(text, out string? normalizedText, addBeginningOfSentence: false, addEndOfSentence: false);
                Assert.Equal(expected, normalizedText);
            }
        }

        // .NET regex matches UTF-16 code units, so "^." removes only the first half of the emoji. The other half becomes U+FFFD, whatever
        // steps follow, so Unicode normalization doesn't throw on it and Normalizer.Normalize gives the same text as EncodeToTokens. Hugging
        // Face matches whole characters, so it removes the whole emoji.
        [Theory]
        [InlineData(null)]
        [InlineData("""{ "type": "NFKC" }""")]
        [InlineData("""{ "type": "Lowercase" }""")]
        [InlineData("""{ "type": "StripAccents" }""")]
        public void CreateFromTokenizerJsonRegexReplaceLeavesNoLoneSurrogate(string? nextStep)
        {
            string replace = """{ "type": "Replace", "pattern": { "Regex": "^." }, "content": "" }""";
            string normalizer = nextStep is null ? replace : $$"""{ "type": "Sequence", "normalizers": [ {{replace}}, {{nextStep}} ] }""";
            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(TokenizerJson(normalizer)));
            SentencePieceTokenizer tokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false, addEndOfSentence: false);

            Assert.Equal("\u2581\uFFFDa", tokenizer.Normalizer!.Normalize("\U0001F600a"));
            tokenizer.EncodeToTokens("\U0001F600a", out string? normalizedText, addBeginningOfSentence: false, addEndOfSentence: false);
            Assert.Equal("\u2581\uFFFDa", normalizedText);
        }

        [Fact]
        public void CreateFromTokenizerJsonStripAccentsDropsAstralCombiningMark()
        {
            // Regression: a combining mark encoded as a surrogate pair (astral plane, e.g. U+1D167) must also be
            // stripped, which requires classifying by code point rather than per UTF-16 code unit.
            string json = """
                {
                  "normalizer": { "type": "StripAccents" },
                  "pre_tokenizer": { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true },
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["\u2581ab", -1.0]]
                  }
                }
                """;

            // "a" + U+1D167 (MUSICAL SYMBOL COMBINING TREMOLO-1, a NonSpacingMark) + "b" -> "ab".
            Assert.Equal(new[] { "\u2581ab" }, JsonUnigramTokens(json, "a\uD834\uDD67b"));
        }

        [Fact]
        public void CreateFromTokenizerJsonByteFallbackRoundTrips()
        {
            // A Unigram model with byte_fallback and the 256 <0x00>..<0xFF> byte pieces must encode out-of-vocabulary
            // characters to byte-fallback ids and decode them back to the original text (requires MaxByteId to be set).
            StringBuilder vocab = new StringBuilder("[[\"<unk>\", 0.0], [\"<s>\", 0.0], [\"</s>\", 0.0]");
            for (int b = 0; b <= 0xFF; b++)
            {
                vocab.Append($", [\"<0x{b:X2}>\", -10.0]");
            }
            vocab.Append(", [\"\\u2581a\", -1.0]]");

            string json = $$"""
                {
                  "model": { "type": "Unigram", "unk_id": 0, "byte_fallback": true, "vocab": {{vocab}} },
                  "pre_tokenizer": { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": false }
                }
                """;

            using Stream stream = new MemoryStream(Encoding.UTF8.GetBytes(json));
            SentencePieceTokenizer tokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false, addEndOfSentence: false);

            foreach (string text in new[] { "x", "\u20AC", "Ab9" })
            {
                IReadOnlyList<int> ids = tokenizer.EncodeToIds(text, addBeginningOfSentence: false, addEndOfSentence: false);
                Assert.DoesNotContain(0, ids); // byte fallback, not the <unk> id
                Assert.Equal(text, tokenizer.Decode(ids));
            }
        }

        [Fact]
        public void CreateFromTokenizerJsonNullUnkIdWithByteFallbackRoundTrips()
        {
            // HF permits a null unk_id (no unknown token). With byte_fallback, out-of-vocabulary characters must still
            // round-trip via byte pieces, and no <unk> id is emitted (there is none).
            StringBuilder vocab = new StringBuilder("[[\"<s>\", 0.0], [\"</s>\", 0.0]");
            for (int b = 0; b <= 0xFF; b++)
            {
                vocab.Append($", [\"<0x{b:X2}>\", -10.0]");
            }
            vocab.Append(", [\"\\u2581a\", -1.0]]");

            string json = $$"""
                {
                  "model": { "type": "Unigram", "unk_id": null, "byte_fallback": true, "vocab": {{vocab}} },
                  "pre_tokenizer": { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": false }
                }
                """;

            using Stream stream = new MemoryStream(Encoding.UTF8.GetBytes(json));
            SentencePieceTokenizer tokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false, addEndOfSentence: false);

            foreach (string text in new[] { "x", "\u20AC", "Ab9" })
            {
                IReadOnlyList<int> ids = tokenizer.EncodeToIds(text, addBeginningOfSentence: false, addEndOfSentence: false);
                Assert.DoesNotContain(-1, ids); // no unknown token id leaks into the output
                Assert.Equal(text, tokenizer.Decode(ids));
            }
        }

        [Fact]
        public void CreateFromTokenizerJsonNullUnkIdWithoutByteFallbackThrows()
        {
            // A null unk_id with no byte_fallback cannot represent out-of-vocabulary input, so it is rejected loudly.
            string json = """
                {
                  "model": { "type": "Unigram", "unk_id": null, "vocab": [["<s>", 0.0], ["\u2581a", -1.0]] },
                  "pre_tokenizer": { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true }
                }
                """;

            using Stream stream = new MemoryStream(Encoding.UTF8.GetBytes(json));
            Assert.Throws<NotSupportedException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false, addEndOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonUnsupportedPreTokenizerThrows()
        {
            // A pre-tokenizer type we do not model must be rejected rather than silently ignored.
            string json = """
                {
                  "model": { "type": "Unigram", "unk_id": 0, "vocab": [["<unk>", 0.0], ["a", -1.0]] },
                  "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false }
                }
                """;

            using Stream stream = new MemoryStream(Encoding.UTF8.GetBytes(json));
            Assert.Throws<NotSupportedException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonUnsupportedPreTokenizerInSequenceThrows()
        {
            // An unsupported pre-tokenizer nested inside a Sequence must also be rejected.
            string json = """
                {
                  "model": { "type": "Unigram", "unk_id": 0, "vocab": [["<unk>", 0.0], ["a", -1.0]] },
                  "pre_tokenizer": { "type": "Sequence", "pretokenizers": [
                    { "type": "WhitespaceSplit" },
                    { "type": "Punctuation" },
                    { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true }
                  ] }
                }
                """;

            using Stream stream = new MemoryStream(Encoding.UTF8.GetBytes(json));
            Assert.Throws<NotSupportedException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonNegativeNumericUnkIdThrows()
        {
            // A numeric out-of-range unk_id (e.g. -1) is distinct from the null sentinel and must be rejected as
            // malformed data rather than treated as "no unknown token".
            string json = """
                {
                  "model": { "type": "Unigram", "unk_id": -1, "vocab": [["<unk>", 0.0], ["a", -1.0]] }
                }
                """;

            using Stream stream = new MemoryStream(Encoding.UTF8.GetBytes(json));
            Assert.Throws<InvalidDataException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonByteFallbackWithoutBytePiecesThrows()
        {
            // byte_fallback enabled but the <0x00>..<0xFF> pieces are absent must fail loudly rather than mis-encode.
            string json = """
                {
                  "model": { "type": "Unigram", "unk_id": 0, "byte_fallback": true, "vocab": [["<unk>", 0.0], ["\u2581a", -1.0]] },
                  "pre_tokenizer": { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true }
                }
                """;

            using Stream stream = new MemoryStream(Encoding.UTF8.GetBytes(json));
            Assert.Throws<InvalidDataException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false, addEndOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonNonMetaspaceReplacementThrows()
        {
            // HF Metaspace 'replacement' other than U+2581 cannot be represented by the model; reject it.
            string json = """
                {
                  "model": { "type": "Unigram", "unk_id": 0, "vocab": [["<unk>", 0.0], ["_a", -1.0]] },
                  "pre_tokenizer": { "type": "Metaspace", "replacement": "_", "add_prefix_space": true }
                }
                """;

            using Stream stream = new MemoryStream(Encoding.UTF8.GetBytes(json));
            Assert.Throws<NotSupportedException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false, addEndOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonWhitespaceSplitPreTokenizerCollapsesWhitespace()
        {
            // A WhitespaceSplit pre-tokenizer collapses runs of whitespace (and strips ends), matching
            // remove_extra_whitespaces, even though the normalizer carries no collapse step.
            string json = """
                {
                  "pre_tokenizer": {
                    "type": "Sequence",
                    "pretokenizers": [
                      { "type": "WhitespaceSplit" },
                      { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true }
                    ]
                  },
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["\u2581a", -1.0], ["\u2581b", -1.0]]
                  }
                }
                """;

            Assert.Equal(new[] { "\u2581a", "\u2581b" }, JsonUnigramTokens(json, "  a   b  "));
        }

        [Fact]
        public void CreateFromTokenizerJsonAppliesPrecompiledCharsMapInChainMode()
        {
            // Regression: a Precompiled charsmap nested in a content-modifying (chain-mode) normalizer must still be
            // applied. Wrap the bundled model's real charsmap with a Lowercase step to force chain-mode and verify
            // the charsmap still folds a full-width digit while Lowercase also runs.
            using JsonDocument bundled = JsonDocument.Parse(File.ReadAllText(Path.Combine("Paraphrase-multilingual-MiniLM-L12-v2", "tokenizer.json")));
            string charsMap = bundled.RootElement.GetProperty("normalizer").GetProperty("precompiled_charsmap").GetString()!;

            string json = $$"""
                {
                  "normalizer": {
                    "type": "Sequence",
                    "normalizers": [
                      { "type": "Precompiled", "precompiled_charsmap": "{{charsMap}}" },
                      { "type": "Lowercase" }
                    ]
                  },
                  "pre_tokenizer": { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true },
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["\u25811", -1.0], ["\u2581a", -1.0]]
                  }
                }
                """;

            // Full-width "１" (U+FF11) folds to "1" via the charsmap; uppercase "A" lower-cases to "a".
            Assert.Equal(new[] { "\u25811" }, JsonUnigramTokens(json, "\uFF11"));
            Assert.Equal(new[] { "\u2581a" }, JsonUnigramTokens(json, "A"));
        }

        [Fact]
        public void CreateFromTokenizerJsonChainHandlesLoneSurrogate()
        {
            // A content-modifying normalizer that runs Unicode normalization must not throw on a lone surrogate.
            string json = """
                {
                  "normalizer": { "type": "NFKC" },
                  "pre_tokenizer": { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true },
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["\u2581a", -1.0], ["\u2581b", -1.0]]
                  }
                }
                """;

            string[] tokens = JsonUnigramTokens(json, "a\uD800b");
            Assert.NotEmpty(tokens);
        }

        [Fact]
        public void CreateFromTokenizerJsonUnsupportedNormalizerStepThrows()
        {
            // When a content-modifying chain references a normalizer type we do not model, fail loudly rather than
            // silently mis-tokenizing.
            string json = """
                {
                  "normalizer": { "type": "Sequence", "normalizers": [ { "type": "Lowercase" }, { "type": "BertNormalizer" } ] },
                  "pre_tokenizer": { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true },
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["\u2581a", -1.0]]
                  }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            Assert.Throws<NotSupportedException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false, addEndOfSentence: false));
        }

#if NETCOREAPP
        [ConditionalFact(typeof(RemoteExecutor), nameof(RemoteExecutor.IsSupported))]
        public void CreateFromTokenizerJsonUnicodeNormalizationStepsThrowInInvariantGlobalizationMode()
        {
            RemoteExecutor.Invoke(static () =>
            {
                InvariantGlobalization.AssertEnabled();

                // These steps can't do anything without Unicode normalization, so creating the tokenizer fails rather than silently skipping them.
                (string, NormalizationForm)[] steps =
                [
                    ("NFC", NormalizationForm.FormC),
                    ("NFD", NormalizationForm.FormD),
                    ("NFKC", NormalizationForm.FormKC),
                    ("NFKD", NormalizationForm.FormKD),
                ];

                foreach ((string step, NormalizationForm form) in steps)
                {
                    string[] normalizers =
                    [
                        $$"""{ "type": "{{step}}" }""",
                        $$"""{ "type": "Sequence", "normalizers": [ { "type": "Lowercase" }, { "type": "{{step}}" } ] }""",
                    ];

                    foreach (string normalizer in normalizers)
                    {
                        PlatformNotSupportedException exception = Assert.Throws<PlatformNotSupportedException>(() => JsonUnigramTokens(CreateJson(normalizer), "a"));
                        Assert.Contains(form.ToString(), exception.Message);
                        Assert.Contains("https://aka.ms/GlobalizationInvariantMode", exception.Message);
                    }
                }

                // StripAccents doesn't decompose the text, so it works as it does with Unicode normalization: it removes the separate accent
                // of "cafe\u0301" and keeps the precomposed "café".
                string stripAccents = TokenizerJson("""{ "type": "StripAccents" }""");
                Assert.Equal(new[] { "\u2581cafe" }, JsonUnigramTokens(stripAccents, "cafe\u0301"));
                Assert.Equal(new[] { "\u2581caf\u00e9" }, JsonUnigramTokens(stripAccents, "caf\u00e9"));

                // The precompiled charsmap has its own normalization data and Lowercase doesn't need any, so they keep working.
                using JsonDocument bundled = JsonDocument.Parse(File.ReadAllText(Path.Combine("Paraphrase-multilingual-MiniLM-L12-v2", "tokenizer.json")));
                string charsMap = bundled.RootElement.GetProperty("normalizer").GetProperty("precompiled_charsmap").GetString()!;
                string json = CreateJson($$"""{ "type": "Sequence", "normalizers": [ { "type": "Precompiled", "precompiled_charsmap": "{{charsMap}}" }, { "type": "Lowercase" } ] }""");

                // Full-width "１" (U+FF11) folds to "1" via the charsmap; uppercase "A" lower-cases to "a".
                Assert.Equal(new[] { "\u25811", "\u2581a" }, JsonUnigramTokens(json, "\uFF11 A"));

                static string CreateJson(string normalizer) => $$"""
                    {
                      "normalizer": {{normalizer}},
                      "pre_tokenizer": { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true },
                      "model": {
                        "type": "Unigram",
                        "unk_id": 0,
                        "vocab": [["<unk>", 0.0], ["\u25811", -1.0], ["\u2581a", -1.0]]
                      }
                    }
                    """;
            }, InvariantGlobalization.CreateRemoteInvokeOptions()).Dispose();
        }
#endif

        [Fact]
        public void CreateFromTokenizerJsonNullNormalizerTest()
        {
            // A null normalizer value in JSON should not throw.
            string json = """
                {
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["a", -1.0]]
                  },
                  "normalizer": null
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            SentencePieceTokenizer tokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(
                stream, addBeginningOfSentence: false);
            Assert.NotNull(tokenizer);
        }

        [Fact]
        public void CreateFromVocabAbsentBosNotDecodedAsIdZeroTest()
        {
            // Vocab without <s>/</s>. With the add flags off, BOS/EOS must stay absent (-1)
            // rather than being clamped to 0, so id 0 decodes as its real piece.
            var vocab = new List<(string Piece, float Score)>
            {
                ("<unk>", 0f),   // 0
                ("▁Hello", -1f), // 1
                ("▁world", -2f), // 2
            };

            SentencePieceTokenizer tokenizer = SentencePieceTokenizer.Create(
                vocab, unkId: 0, addBeginningOfSentence: false, addEndOfSentence: false);

            Assert.Equal(-1, tokenizer.BeginningOfSentenceId);
            Assert.Equal(-1, tokenizer.EndOfSentenceId);

            // id 0 is <unk>, not BOS; decoding it with considerSpecialTokens must yield the unk piece.
            string decoded = tokenizer.Decode(new[] { 0 }, considerSpecialTokens: true);
            Assert.Equal("<unk>", decoded);
        }

        [Fact]
        public void CreateFromTokenizerJsonMissingModelTypeInfersUnigram()
        {
            // Older tokenizer.json files (xlm-roberta-base, albert) omit model.type; a model with a [piece, score]
            // vocab and no BPE merges is inferred as Unigram and loads.
            string json = """
                {
                  "model": {
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["\u2581a", -1.0]]
                  },
                  "pre_tokenizer": { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": true }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            SentencePieceTokenizer tokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false, addEndOfSentence: false);
            Assert.Equal(new[] { "\u2581a" }, tokenizer.EncodeToTokens("a", out _, addBeginningOfSentence: false, addEndOfSentence: false).Select(t => t.Value).ToArray());
        }

        [Fact]
        public void CreateFromTokenizerJsonMissingTypeWithMergesThrows()
        {
            // A model with no type but BPE "merges" is not a Unigram model and must be rejected.
            string json = """
                {
                  "model": {
                    "unk_id": 0,
                    "vocab": { "<unk>": 0, "a": 1, "b": 2 },
                    "merges": ["a b"]
                  }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            Assert.Throws<InvalidDataException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonNonNumericUnkIdThrows()
        {
            // A non-numeric unk_id is a malformed file and must fail with InvalidDataException, not a cast error.
            string json = """
                {
                  "model": {
                    "type": "Unigram",
                    "unk_id": "zero",
                    "vocab": [["<unk>", 0.0], ["a", -1.0]]
                  }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            Assert.Throws<InvalidDataException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonNonNumericVocabScoreThrows()
        {
            // A vocab entry whose score is not a number is malformed and must fail with InvalidDataException.
            string json = """
                {
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["a", "not-a-score"]]
                  }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            Assert.Throws<InvalidDataException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonNonNumericAddedTokenIdThrows()
        {
            // A special added_token with a non-numeric id is malformed and must fail with InvalidDataException.
            string json = """
                {
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["a", -1.0]]
                  },
                  "added_tokens": [ { "id": "one", "content": "<extra>", "special": true } ]
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            Assert.Throws<InvalidDataException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonNonStringTemplateSpecialTokenIdThrows()
        {
            // A post_processor template SpecialToken whose id is not a string must fail with InvalidDataException.
            string json = """
                {
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["a", -1.0]]
                  },
                  "post_processor": {
                    "type": "TemplateProcessing",
                    "single": [
                      { "Sequence": { "id": "A", "type_id": 0 } },
                      { "SpecialToken": { "id": 5, "type_id": 0 } }
                    ]
                  }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            Assert.Throws<InvalidDataException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonNonStringPrependNormalizerThrows()
        {
            // A Prepend normalizer with a non-string 'prepend' must fail with InvalidDataException.
            string json = """
                {
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["a", -1.0]]
                  },
                  "normalizer": { "type": "Prepend", "prepend": 5 }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            Assert.Throws<InvalidDataException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonNonObjectNormalizerSequenceEntryThrows()
        {
            // A rich normalizer Sequence containing a non-object entry must fail with InvalidDataException.
            string json = """
                {
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["a", -1.0]]
                  },
                  "normalizer": { "type": "Sequence", "normalizers": [ { "type": "Lowercase" }, 123 ] }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            Assert.Throws<InvalidDataException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonNonStringPrecompiledCharsMapInChainThrows()
        {
            // A non-string precompiled_charsmap inside a rich chain must fail with InvalidDataException.
            string json = """
                {
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["a", -1.0]]
                  },
                  "normalizer": { "type": "Sequence", "normalizers": [ { "type": "Lowercase" }, { "type": "Precompiled", "precompiled_charsmap": 5 } ] }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            Assert.Throws<InvalidDataException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonInconsistentTemplateSpecialTokenIdThrows()
        {
            // A template special_tokens id that does not map back to the referenced token must fail loudly.
            string json = """
                {
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["<sep>", 0.0], ["a", -1.0]]
                  },
                  "post_processor": {
                    "type": "TemplateProcessing",
                    "single": [
                      { "Sequence": { "id": "A", "type_id": 0 } },
                      { "SpecialToken": { "id": "<sep>", "type_id": 0 } }
                    ],
                    "special_tokens": {
                      "<sep>": { "id": "<sep>", "ids": [2], "tokens": ["<sep>"] }
                    }
                  }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            Assert.Throws<InvalidDataException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonNonNumericTemplateSpecialTokenIdsThrows()
        {
            // A post_processor special_tokens entry whose ids[0] is not numeric must fail with InvalidDataException.
            string json = """
                {
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["<sep>", 0.0], ["a", -1.0]]
                  },
                  "post_processor": {
                    "type": "TemplateProcessing",
                    "single": [
                      { "Sequence": { "id": "A", "type_id": 0 } },
                      { "SpecialToken": { "id": "<sep>", "type_id": 0 } }
                    ],
                    "special_tokens": {
                      "<sep>": { "id": "<sep>", "ids": ["one"], "tokens": ["<sep>"] }
                    }
                  }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            Assert.Throws<InvalidDataException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonNonBooleanAddPrefixSpaceThrows()
        {
            // A pre_tokenizer add_prefix_space that is not a boolean must fail with InvalidDataException.
            string json = """
                {
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["a", -1.0]]
                  },
                  "pre_tokenizer": { "type": "Metaspace", "replacement": "\u2581", "add_prefix_space": "true" }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            Assert.Throws<InvalidDataException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonNonStringMetaspaceReplacementThrows()
        {
            // A pre_tokenizer replacement that is not a string must fail with InvalidDataException.
            string json = """
                {
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["a", -1.0]]
                  },
                  "pre_tokenizer": { "type": "Metaspace", "replacement": 5, "add_prefix_space": true }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            Assert.Throws<InvalidDataException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonInvalidReplaceRegexThrows()
        {
            // An invalid Regex in a Replace normalizer must surface as InvalidDataException, not ArgumentException.
            string json = """
                {
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["a", -1.0]]
                  },
                  "normalizer": { "type": "Replace", "pattern": { "Regex": "[" }, "content": "x" }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            Assert.Throws<InvalidDataException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonNonStringNormalizerTypeIsIgnored()
        {
            // A normalizer whose 'type' is not a string is handled in a controlled way (treated as no-op), not thrown.
            string json = """
                {
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["a", -1.0]]
                  },
                  "normalizer": { "type": 123 }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            SentencePieceTokenizer tokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false);
            Assert.NotNull(tokenizer);
        }

        [Fact]
        public void CreateFromTokenizerJsonOutOfRangeUnkIdThrows()
        {
            // unk_id must index into the parsed vocab; an out-of-range value is a malformed file.
            string json = """
                {
                  "model": {
                    "type": "Unigram",
                    "unk_id": 5,
                    "vocab": [["<unk>", 0.0], ["a", -1.0]]
                  }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            Assert.Throws<InvalidDataException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonMalformedPrecompiledCharsMapThrows()
        {
            // A non-base64 precompiled_charsmap must surface as InvalidDataException, not a raw FormatException.
            string json = """
                {
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["a", -1.0]]
                  },
                  "normalizer": { "type": "Precompiled", "precompiled_charsmap": "not valid base64!!" }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            Assert.Throws<InvalidDataException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonByteFallbackDisabledKeepsByteLikePieces()
        {
            // When byte_fallback is false, <0xNN> pieces in the vocab are ordinary tokens and must decode as
            // themselves rather than being treated as byte-fallback pieces (which would drop low ids on decode).
            string json = """
                {
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "byte_fallback": false,
                    "vocab": [["<unk>", 0.0], ["<0x00>", -1.0], ["a", -2.0]]
                  }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            SentencePieceTokenizer tokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false);

            // Decoding the byte-like piece id round-trips to its literal piece, and the following normal id is not dropped.
            Assert.Equal("<0x00>a", tokenizer.Decode(new[] { 1, 2 }));
        }

        [Fact]
        public void CreateFromTokenizerJsonNonUnigramModelTypeTest()
        {
            string json = """
                {
                  "model": {
                    "type": "BPE",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["a", -1.0]]
                  }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            Assert.Throws<InvalidDataException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonNullModelTest()
        {
            string json = """
                {
                  "model": null
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            Assert.Throws<InvalidDataException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonNullPreTokenizerTest()
        {
            // A null pre_tokenizer value in JSON should not throw.
            string json = """
                {
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["a", -1.0]]
                  },
                  "pre_tokenizer": null
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            SentencePieceTokenizer tokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(
                stream, addBeginningOfSentence: false);
            Assert.NotNull(tokenizer);
        }

        [Fact]
        public void CreateFromTokenizerJsonTemplateMultiTokenSuffixTest()
        {
            // XLNet-style template: the sequence is followed by two special tokens (<sep> then <cls>).
            string json = """
                {
                  "model": {
                    "type": "Unigram",
                    "unk_id": 1,
                    "vocab": [["<sep>", 0.0], ["<unk>", 0.0], ["<cls>", 0.0], ["a", -1.0], ["b", -2.0]]
                  },
                  "added_tokens": [
                    { "id": 0, "content": "<sep>", "special": true },
                    { "id": 1, "content": "<unk>", "special": true },
                    { "id": 2, "content": "<cls>", "special": true }
                  ],
                  "pre_tokenizer": { "type": "Metaspace", "add_prefix_space": false, "replacement": "\u2581" },
                  "post_processor": {
                    "type": "TemplateProcessing",
                    "single": [
                      { "Sequence": { "id": "A", "type_id": 0 } },
                      { "SpecialToken": { "id": "<sep>", "type_id": 0 } },
                      { "SpecialToken": { "id": "<cls>", "type_id": 0 } }
                    ],
                    "special_tokens": {
                      "<sep>": { "id": "<sep>", "ids": [0], "tokens": ["<sep>"] },
                      "<cls>": { "id": "<cls>", "ids": [2], "tokens": ["<cls>"] }
                    }
                  }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            SentencePieceTokenizer tokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false, addEndOfSentence: false);

            Assert.Equal(0, tokenizer.EndOfSentenceId);
            Assert.Equal("<sep>", tokenizer.EndOfSentenceToken);

            IReadOnlyList<int> withSuffix = tokenizer.EncodeToIds("a", addBeginningOfSentence: false, addEndOfSentence: true);
            Assert.Equal(new[] { 3, 0, 2 }, withSuffix);

            IReadOnlyList<int> withoutSuffix = tokenizer.EncodeToIds("a", addBeginningOfSentence: false, addEndOfSentence: false);
            Assert.Equal(new[] { 3 }, withoutSuffix);

            Assert.Equal("a", tokenizer.Decode(withSuffix, considerSpecialTokens: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonRobertaProcessingTest()
        {
            // RobertaProcessing wraps the sequence with cls (<s>) at the front and sep (</s>) at the end.
            string json = """
                {
                  "model": {
                    "type": "Unigram",
                    "unk_id": 1,
                    "vocab": [["<s>", 0.0], ["<unk>", 0.0], ["</s>", 0.0], ["a", -1.0]]
                  },
                  "added_tokens": [
                    { "id": 0, "content": "<s>", "special": true },
                    { "id": 2, "content": "</s>", "special": true }
                  ],
                  "pre_tokenizer": { "type": "Metaspace", "add_prefix_space": false, "replacement": "\u2581" },
                  "post_processor": { "type": "RobertaProcessing", "sep": ["</s>", 2], "cls": ["<s>", 0] }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            SentencePieceTokenizer tokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false, addEndOfSentence: false);

            Assert.Equal(0, tokenizer.BeginningOfSentenceId);
            Assert.Equal("<s>", tokenizer.BeginningOfSentenceToken);
            Assert.Equal(2, tokenizer.EndOfSentenceId);
            Assert.Equal("</s>", tokenizer.EndOfSentenceToken);

            IReadOnlyList<int> ids = tokenizer.EncodeToIds("a", addBeginningOfSentence: true, addEndOfSentence: true);
            Assert.Equal(new[] { 0, 3, 2 }, ids);
        }

        [Fact]
        public void CreateFromTokenizerJsonInconsistentProcessorAffixThrows()
        {
            // RobertaProcessing cls/sep [token, id] pair whose id does not map to the token must be rejected.
            string json = """
                {
                  "model": {
                    "type": "Unigram",
                    "unk_id": 1,
                    "vocab": [["<s>", 0.0], ["<unk>", 0.0], ["</s>", 0.0], ["a", -1.0]]
                  },
                  "pre_tokenizer": { "type": "Metaspace", "add_prefix_space": false, "replacement": "\u2581" },
                  "post_processor": { "type": "RobertaProcessing", "sep": ["</s>", 3], "cls": ["<s>", 0] }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            Assert.Throws<InvalidDataException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false, addEndOfSentence: false));
        }

        [Fact]
        public void CreateFromTokenizerJsonAddedTokenRecognizedTest()
        {
            // A special token from added_tokens that is not <s>/</s>/<pad> must still be recognized as atomic.
            string json = """
                {
                  "model": {
                    "type": "Unigram",
                    "unk_id": 1,
                    "vocab": [["<s>", 0.0], ["<unk>", 0.0], ["</s>", 0.0], ["a", -1.0], ["<extra>", -5.0]]
                  },
                  "added_tokens": [
                    { "id": 4, "content": "<extra>", "special": true }
                  ],
                  "pre_tokenizer": { "type": "Metaspace", "add_prefix_space": false, "replacement": "\u2581" }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            SentencePieceTokenizer tokenizer = SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false, addEndOfSentence: false);

            IReadOnlyList<int> ids = tokenizer.EncodeToIds("a<extra>a", addBeginningOfSentence: false, addEndOfSentence: false);
            Assert.Equal(new[] { 3, 4, 3 }, ids);
        }

        [Fact]
        public void CreateFromTokenizerJsonTemplateMultiSequenceThrowsTest()
        {
            // A template with more than one sequence placeholder cannot be represented and must be rejected.
            string json = """
                {
                  "model": {
                    "type": "Unigram",
                    "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["a", -1.0]]
                  },
                  "post_processor": {
                    "type": "TemplateProcessing",
                    "single": [
                      { "Sequence": { "id": "A", "type_id": 0 } },
                      { "Sequence": { "id": "B", "type_id": 0 } }
                    ],
                    "special_tokens": {}
                  }
                }
                """;

            using Stream stream = new System.IO.MemoryStream(System.Text.Encoding.UTF8.GetBytes(json));
            Assert.Throws<NotSupportedException>(() =>
                SentencePieceTokenizer.CreateFromTokenizerJson(stream, addBeginningOfSentence: false, addEndOfSentence: false));
        }
    }
}
