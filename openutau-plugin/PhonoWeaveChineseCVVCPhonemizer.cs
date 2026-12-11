using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using OpenUtau.Api;
using OpenUtau.Classic;
using OpenUtau.Core;
using OpenUtau.Core.Ustx;
using OpenUtau.Plugin.Builtin;
using Serilog;

namespace PhonoWeave.OpenUtauPlugin {
    [Phonemizer("PhonoWeave Chinese CVVC Phonemizer", "ZH CVVC PW", "PhonoWeave", language: "ZH")]
    public class PhonoWeaveChineseCVVCPhonemizer : Phonemizer {
        class Scheme {
            public readonly Dictionary<string, string> vowels = new Dictionary<string, string>();
            public readonly Dictionary<string, string> consonants = new Dictionary<string, string>();
            public string Vowel(string lyric) => vowels.TryGetValue(lyric, out var vowel) ? vowel : null;
            public string Consonant(string lyric) => consonants.TryGetValue(lyric, out var consonant) ? consonant : lyric;
        }

        private Scheme fallback = new Scheme();
        private readonly Dictionary<string, Scheme> schemes = new Dictionary<string, Scheme>();
        private USinger singer;

        Scheme SchemeAt(int tone, string color) {
            if (singer?.Subbanks == null) {
                return fallback;
            }
            color = color ?? string.Empty;
            var subbank = singer.Subbanks.FirstOrDefault(s => (s.Color ?? string.Empty) == color && s.toneSet.Contains(tone))
                ?? singer.Subbanks.FirstOrDefault(s => string.IsNullOrEmpty(s.Color) && s.toneSet.Contains(tone));
            if (subbank != null && schemes.TryGetValue($"{subbank.Prefix}{subbank.Suffix}", out var scheme)) {
                return scheme;
            }
            return fallback;
        }

        public override Result Process(Note[] notes, Note? prev, Note? next, Note? prevNeighbour, Note? nextNeighbour, Note[] prevNeighbours) {
            var lyric = notes[0].lyric;
            var attr0 = notes[0].phonemeAttributes?.FirstOrDefault(attr => attr.index == 0) ?? default;
            var attr1 = notes[0].phonemeAttributes?.FirstOrDefault(attr => attr.index == 1) ?? default;
            var attr2 = notes[0].phonemeAttributes?.FirstOrDefault(attr => attr.index == 2) ?? default;
            var current = SchemeAt(notes[0].tone + attr0.toneShift, attr0.voiceColor);
            var previous = prevNeighbour != null
                ? SchemeAt(prevNeighbour.Value.tone + attr0.toneShift, attr0.voiceColor)
                : current;
            string consonant = previous.Consonant(lyric);
            string prevVowel = "-";
            string vcVowel = "-";
            if (prevNeighbour != null) {
                var prevLyric = prevNeighbour.Value.lyric;
                prevVowel = current.Vowel(prevLyric) ?? "-";
                vcVowel = previous.Vowel(prevLyric) ?? "-";
            }
            if (lyric == "-" || lyric.ToLowerInvariant() == "r") {
                if (singer.TryGetMappedOto($"{prevVowel} R", notes[0].tone + attr0.toneShift, attr0.voiceColor, out var oto1)) {
                    return MakeSimpleResult(oto1.Alias);
                }
                return MakeSimpleResult($"{prevVowel} R");
            }
            string currVowel = current.Vowel(lyric) ?? lyric;
            int totalDuration = notes.Sum(n => n.duration); // totalDuration of current note

            if (singer.TryGetMappedOto($"{prevVowel} {lyric}", notes[0].tone + attr0.toneShift, attr0.voiceColor, out var oto)) {
                if (nextNeighbour == null && singer.TryGetMappedOto($"{currVowel} R", notes[0].tone + attr1.toneShift, attr1.voiceColor, out var oto1)) {
                    // automatically add ending if present
                    return new Result {
                        phonemes = new Phoneme[] {
                                new Phoneme() {
                                    phoneme = oto.Alias,
                                },
                                new Phoneme() {
                                    phoneme = oto1.Alias,
                                    position = totalDuration - Math.Min(totalDuration / 6, 60),
                                },
                            },
                    };
                }
                return MakeSimpleResult(oto.Alias);
            }
            int vcLen = 120;
            int endTick = notes[^1].position + notes[^1].duration;
            if (singer.TryGetMappedOto(lyric, notes[0].tone + attr1.toneShift, attr1.voiceColor, out var cvOto)) {
                vcLen = -timeAxis.MsToTickAt(-cvOto.Preutter, endTick);
                if (cvOto.Overlap == 0 && vcLen < 120) {
                    vcLen = Math.Min(120, vcLen * 2); // explosive consonant with short preutter.
                }
                if (cvOto.Overlap < 0) {
                    vcLen = -timeAxis.MsToTickAt(-(cvOto.Preutter - cvOto.Overlap), endTick);
                }
            }

            if (singer.TryGetMappedOto(lyric, notes[0].tone + attr0.toneShift, attr0.voiceColor, out var cvOtoSimple)) {
                lyric = cvOtoSimple.Alias;
            }

            var vcPhoneme = $"{vcVowel} {consonant}";
            if (prevNeighbour != null) {
                if (singer.TryGetMappedOto(vcPhoneme, prevNeighbour.Value.tone + attr0.toneShift, attr0.voiceColor, out oto)) {
                    vcPhoneme = oto.Alias;
                }
                // prevDuration calculated on basis of previous note length
                int prevDuration = prevNeighbour.Value.duration;
                // vcLength depends on the Vel of the current base note
                vcLen = Convert.ToInt32(Math.Min(prevDuration / 1.5, Math.Max(30, vcLen * (attr1.consonantStretchRatio ?? 1))));
            } else {
                if (singer.TryGetMappedOto(vcPhoneme, notes[0].tone + attr0.toneShift, attr0.voiceColor, out oto)) {
                    vcPhoneme = oto.Alias;
                }
                // no previous note, so length can be minimum velocity regardless of oto
                vcLen = Convert.ToInt32(Math.Min(vcLen * 2, Math.Max(30, vcLen * (attr1.consonantStretchRatio ?? 1))));
            }

            if (nextNeighbour == null) { // automatically add ending if present
                if (singer.TryGetMappedOto($"{prevVowel} {lyric}", notes[0].tone + attr0.toneShift, attr0.voiceColor, out var oto0)) {
                    if (singer.TryGetMappedOto($"{currVowel} R", notes[0].tone + attr1.toneShift, attr1.voiceColor, out var otoEnd)) {
                        // automatically add ending if present
                        return new Result {
                            phonemes = new Phoneme[] {
                                new Phoneme() {
                                    phoneme = oto0.Alias,
                                },
                                new Phoneme() {
                                    phoneme = otoEnd.Alias,
                                    position = totalDuration - Math.Min(totalDuration / 6, 60),
                                },
                            },
                        };
                    }
                } else {
                    // use vc if present
                    if (prevNeighbour == null && singer.TryGetMappedOto(vcPhoneme, notes[0].tone + attr0.toneShift, attr0.voiceColor, out var vcOto1)) {
                        vcPhoneme = vcOto1.Alias;
                        // automatically add ending if present
                        if (singer.TryGetMappedOto($"{currVowel} R", notes[0].tone + attr2.toneShift, attr2.voiceColor, out var otoEnd)) {
                            return new Result {
                                phonemes = new Phoneme[] {
                                    new Phoneme() {
                                        phoneme = vcPhoneme,
                                        position = -vcLen,
                                },
                                    new Phoneme() {
                                        phoneme = cvOto?.Alias ?? lyric,
                                },
                                    new Phoneme() {
                                        phoneme = otoEnd.Alias,
                                        position = totalDuration - Math.Min(totalDuration / 6, 60),
                                },
                            },
                            };
                        }
                    } else if (prevNeighbour != null && singer.TryGetMappedOto(vcPhoneme, prevNeighbour.Value.tone + attr0.toneShift, attr0.voiceColor, out var vcOto2)) {
                        vcPhoneme = vcOto2.Alias;
                        // automatically add ending if present
                        if (singer.TryGetMappedOto($"{currVowel} R", notes[0].tone + attr2.toneShift, attr2.voiceColor, out var otoEnd)) {
                            return new Result {
                                phonemes = new Phoneme[] {
                                    new Phoneme() {
                                        phoneme = vcPhoneme,
                                        position = -vcLen,
                                },
                                    new Phoneme() {
                                        phoneme = cvOto?.Alias ?? lyric,
                                },
                                    new Phoneme() {
                                        phoneme = otoEnd.Alias,
                                        position = totalDuration - Math.Min(totalDuration / 6, 60),
                                },
                            },
                            };
                        }
                    } // just base note and ending
                    if (singer.TryGetMappedOto($"{currVowel} R", notes[0].tone + attr1.toneShift, attr1.voiceColor, out var otoEnd1)) {
                        return new Result {
                            phonemes = new Phoneme[] {
                                new Phoneme() {
                                    phoneme = cvOtoSimple?.Alias ?? lyric,
                                },
                                new Phoneme() {
                                    phoneme = otoEnd1.Alias,
                                    position = totalDuration - Math.Min(totalDuration / 6, 60),
                                },
                            },
                        };
                    }
                }
            }

            if (singer.TryGetMappedOto(vcPhoneme, notes[0].tone + attr0.toneShift, attr0.voiceColor, out oto)) {
                return new Result {
                    phonemes = new Phoneme[] {
                        new Phoneme() {
                            phoneme = vcPhoneme,
                            position = -vcLen,
                        },
                        new Phoneme() {
                            phoneme = cvOto?.Alias ?? lyric,
                        },
                    },
                };
            }
            return MakeSimpleResult(cvOtoSimple?.Alias ?? lyric);
        }

        public override void SetSinger(USinger singer) {
            if (this.singer == singer) {
                return;
            }
            this.singer = singer;
            fallback = new Scheme();
            schemes.Clear();
            if (this.singer == null) {
                return;
            }
            fallback = Load(Path.Combine(singer.Location, "presamp.ini")) ?? new Scheme();
            foreach (var subbank in singer.Subbanks ?? new List<USubbank>()) {
                var key = $"{subbank.Prefix}{subbank.Suffix}";
                if (!schemes.ContainsKey(key)) {
                    schemes[key] = Load(Path.Combine(singer.Location, $"presamp{key}.ini")) ?? fallback;
                }
            }
        }

        Scheme Load(string file) {
            if (!File.Exists(file)) {
                return null;
            }
            var scheme = new Scheme();
            try {
                using (var reader = new StreamReader(file, singer.TextFileEncoding)) {
                    var blocks = Ini.ReadBlocks(reader, file, @"\[\w+\]");
                    var vowelBlock = blocks.Find(block => block.header == "[VOWEL]");
                    foreach (var iniLine in vowelBlock?.lines ?? new List<IniLine>()) {
                        var parts = iniLine.line.Split('=');
                        if (parts.Length >= 3) {
                            foreach (var sound in parts[2].Split(',')) {
                                scheme.vowels[sound] = parts[0];
                            }
                        }
                    }
                    var consonantBlock = blocks.Find(block => block.header == "[CONSONANT]");
                    foreach (var iniLine in consonantBlock?.lines ?? new List<IniLine>()) {
                        var parts = iniLine.line.Split('=');
                        if (parts.Length >= 2) {
                            foreach (var sound in parts[1].Split(',')) {
                                scheme.consonants[sound] = parts[0];
                            }
                        }
                    }
                }
            } catch (Exception e) {
                Log.Error(e, $"failed to load {file}");
                return null;
            }
            return scheme;
        }

        public static Note[] ChangeLyric(Note[] group, string lyric) {
            var oldNote = group[0];
            group[0] = new Note {
                lyric = lyric,
                phoneticHint = oldNote.phoneticHint,
                tone = oldNote.tone,
                position = oldNote.position,
                duration = oldNote.duration,
                phonemeAttributes = oldNote.phonemeAttributes,
            };
            return group;
        }

        protected virtual string[] Romanize(IEnumerable<string> lyrics) {
            return BaseChinesePhonemizer.Romanize(lyrics);
        }

        protected void RomanizeNotes(Note[][] groups) {
            var ResultLyrics = Romanize(groups.Select(group => group[0].lyric));
            Enumerable.Zip(groups, ResultLyrics, ChangeLyric).Last();
        }

        public override void SetUp(Note[][] groups, UProject project, UTrack track) {
            RomanizeNotes(groups);
        }
    }
}
