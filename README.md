# PhonoWeave

[![tests](https://github.com/SenAkiShimo/PhonoWeave/actions/workflows/tests.yml/badge.svg)](https://github.com/SenAkiShimo/PhonoWeave/actions/workflows/tests.yml)

Speaker-adaptive phonetic realization analysis and recording-scheme generation for concatenative singing synthesis.

PhonoWeave analyzes how a specific speaker realizes context-dependent sounds, tests whether those differences are useful enough to justify separate synthesis units, and compiles the result into a speaker-specific synthesis inventory.

The core is intended to remain language-independent. Mandarin is the first supported language module.

## Current pipeline

```text
voicebank / recordings
        |
        v
voicebank inspection and context analysis
        |
        v
speaker realization decisions
        |
        v
speaker_profile.yaml
        |
        v
synthesis_inventory.yaml
```

The analysis layer and the synthesis inventory are deliberately separate. Internal realization IDs such as `sh_rounded` or `x_front_unrounded` are neutral analysis/compiler identifiers; UTAU/OpenUtau alias spelling is a later compilation step.

## Install

PhonoWeave currently targets Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

## Main commands

Inspect an existing voicebank:

```bash
phonoweave inspect /path/to/voicebank
```

Run the current speaker-adaptive inventory analysis:

```bash
phonoweave analyze-voicebank /path/to/voicebank
```

Build a neutral speaker realization profile:

```bash
phonoweave build-profile /path/to/voicebank -o speaker_profile.yaml
```

Compile the profile into synthesis units:

```bash
phonoweave build-synthesis-inventory /path/to/voicebank -o synthesis_inventory.yaml
```

Without a voicebank, generate a starter recording list from general Mandarin rules (396 toneless syllables, the 23 VC final classes used by common CVVC banks, y/w context units for m, n, l, h, s, sh, j, q, x, and shared stop VC connections):

```bash
phonoweave starter-reclist -o starter_reclist.txt
```

The scheme is a prior and has not been tested on any speaker. After recording, run `phonoweave plan` on the result to check it against the speaker's own acoustics.

Run the whole chain in one pass. The speaker analysis is computed once and the command writes the synthesis inventory, the main reclist and an audit of the voicebank's own entries into one directory. Unresolved decisions are treated as one unit per onset and need no recording. The optional supplementary diagnostic reclist and evidence-gap report are written only with `--with-supplement`:

```bash
phonoweave plan /path/to/voicebank -o plan_output
phonoweave plan /path/to/voicebank -o plan_output --with-supplement
```

Audit the entries an existing voicebank already has (plain CV, initial CV, VC, end) and list what is missing in some pitch layers but present in others:

```bash
phonoweave audit-bank /path/to/voicebank
```

Compare the onset units chosen from the acoustic analysis with the context variants the voicebank's own VC labels already distinguish (plain, `y` before i-series finals, `w` before u-series finals):

```bash
phonoweave compare-bank /path/to/voicebank
```

`plan` writes the same comparison to `bank_concordance.txt`.

`--tolerance` (strict, balanced, loose) on `plan` and `build-reclist` sets how readily splits are merged: strict keeps every recommended split, balanced also merges splits that are not high-confidence, loose merges every split without strong acoustic evidence. At balanced and loose the comparison also lists the voicebank's own splits that could be merged and the VC entries that would save. A tolerance is a choice, not evidence that two contexts are equivalent.

Generate a continuous recording list from the speaker's synthesis units:

```bash
phonoweave build-reclist /path/to/voicebank -o reclist.txt
phonoweave build-reclist /path/to/voicebank --inventory synthesis_inventory.yaml -o reclist.txt
```

`--finals-from-bank` makes the VC requirements follow the final classes the voicebank itself uses (the WAV file grouping of its CV entries) instead of one VC final per syllable final; the mapping is written to the report as `final_classes`. Without `--inventory` the speaker analysis is run first. The command writes the recording list and a `reclist.report.json` file with requirement counts, the line-count lower bound and a one-unit-per-onset baseline for comparison. See `docs/reclist-compiler.md`.

List the onsets whose decision is still unresolved, what evidence is missing, and a short supplementary diagnostic reclist for them:

```bash
phonoweave evidence-gaps /path/to/voicebank --write-reclist supplement_reclist.txt
```

Each supplementary line is meant to be recorded once at every pitch layer already present in the voicebank. After recording, re-run the analysis once; unresolved decisions stay frozen after that round.

Transition consistency between vowel contexts can be inspected without listening:

```bash
phonoweave transition-report /path/to/voicebank --base m n l r --json transition.json
```

For each onset, the report extracts a pitch-independent spectral envelope around the consonant-vowel boundary, removes the vowel by projecting each sample onto the line between its own consonant and vowel states, and compares the remaining path at 25%, 50% and 75% progress between context families, within each pitch layer. It is exploratory and does not change any inventory decision.

`plan` also writes `bank_supplement.txt`: the lines to record for splits that the inventory recommends and the voicebank does not have. Each line chains syllables so that every final that can precede the new onset variant is followed by a syllable of that variant (for example every final before `zu`), once per pitch layer. Only onsets the comparison reports as "we split, voicebank does not" are included; onsets whose axis disagrees with the voicebank's, stop onsets (their connections are shared) and onsets without evidence are not. With nothing to add the file is not written.

`plan` also writes `summary.txt`, a one-page reading of the result: what to record grouped by strength of evidence, what was recommended but held back and why, what is unresolved, and which options were used.

`--supplement-control s z` adds onsets to `bank_supplement.txt` even though no split is recommended for them. Recording such controls next to the recommended ones lets the decision rule be tested against recordings made in the same session; the summary lists them separately.

`--supplement-onsets sh x m n` limits `bank_supplement.txt` to the named onsets, for example the ones whose evidence agrees across voicebanks.

By default the transition report only informs; `plan --transition-evidence` lets it set the units of m, n and l. For each of those onsets that shows a consistent difference between context families (the same criterion as the report's verdict), the units follow the supported axes, `*_front` for i-series finals and, where supported, `*_rounded` for u-series ones. Onsets without a consistent difference, or whose current units already separate those families, keep their decision.

A voicebank with a single usable layer cannot pass the cross-layer gate, so every fricative and affricate comes out unresolved. `--single-layer-evidence` (on `plan` and `shuffle-control`) replaces that gate for such voicebanks with within-layer tests: for s, sh, x and the affricates, one region must have a permutation p below 0.05 (divided by the number of regions tested), leave-one-out accuracy of at least 0.70 and a standardized distance of at least 0.60. The splice test still has to agree. The result is `split_recommended` with confidence `low` and evidence `single_layer_supported`, so the balanced and loose tolerance levels merge it. Voicebanks with two or more layers are not affected.

Some voicebanks put a different constant letter in front of every alias in each folder (one letter per timbre, say) without declaring it in a `prefix.map`. `--infer-layer-affixes`, accepted by every subcommand, looks for one such 1-2 character prefix or suffix per oto file: it must occur in at least 30% of that file's aliases and raise the number of aliases that read as Mandarin syllables by at least 20% of the file's alias count. Affixes already declared in a `prefix.map` are taken into account first, and `audit-bank` lists what was inferred. It is off by default so that existing results do not change.

A voicebank with only CV recordings (for example several timbres of the same singer) can supply the evidence for a voicebank that has VC entries: run `plan` on the CV recordings, then run `plan --inventory FILE [FILE ...]` on the other voicebank with the resulting `synthesis_inventory.yaml` files. Nothing is analysed in that run; the decisions come from the files. When several files are given, a split called by any of them is kept (the most confident one when several call it).

`phonoweave-gui --page supplement --supplement-lines bank_supplement.txt` opens a browser page for recording the lines of a supplement list. It plays a reference tone for the pitch layer and a click track at the chosen tempo, records each line from the microphone and saves it per pitch layer together with the click times. Recordings go to `~/Downloads/PhonoWeaveSupplement/`.

To check how often the split decisions fire on data with no real context information, permute the finals among the CV aliases of each onset and pitch layer and repeat the analysis:

```bash
phonoweave shuffle-control /path/to/voicebank --runs 5 -o shuffle_control.txt
```

The table lists, per unit, the real call and the number of shuffled runs that still call a split. Splits on shuffled data are false positives of the current thresholds.

Produce working decisions for every initial and vowel tail in one pass:

```bash
phonoweave decide /path/to/voicebank -o working_inventory.yaml
```

Evidential decisions are reported unchanged. Unresolved initials and all vowel-tail groups are then decided against speaker-internal controls instead of fixed thresholds:

- each pair of contexts (or finals) is scored by subsampled nearest-centroid balanced accuracy within every oto set / pitch layer;
- a label-permutation null with the same sampling procedure gives the score expected if the two are the same, and the `distinct` threshold is corrected for the number of comparisons in the family;
- known-different pairs (for example `s`/`sh`, `a`/`i`) set the scale, and a pair is `mergeable` only when its difference is confidently below 35% of that scale;
- anything in between is `unclear` and kept separate. If the known-different pairs are not separable, the voicebank is reported as uncalibrated and the rough policy is used.

Vowel tails are taken from the voicebank's VC entries when it has them (the last 50 ms of the vowel before the consonant, grouped by the voicebank's own VC final labels); otherwise from the end of CV entries. `--tail-source` overrides the choice.

A phoneme recognizer can serve as a listener for substitution tests. For each target syllable the consonant is replaced by one from another token of the same context (harmless control), from the other context (the test), or from a different onset (harmful control, for example `sh` for `s`), always followed by the target's own vowel. The recognizer's phone posteriors from the consonant to 100 ms into the vowel are compared with those of the unspliced recording (Jensen-Shannon divergence). The extra change of the test substitution over the harmless one is `mergeable` when its upper bound is below 35% of the harmful change, and `distinct` when it is significantly above zero. It needs the optional dependencies:

```bash
python -m pip install -e '.[judges]'
phonoweave judge /path/to/voicebank --bases zh ch z c --json judge.json
```

The default model is `facebook/wav2vec2-xlsr-53-espeak-cv-ft`. `--judge naturalness` runs the same substitutions through a singing MOS predictor (`singmos_pro` from South-Twilight/SingMOS, loaded with `torch.hub`) and uses the drop in predicted MOS instead. The predictor depends on s3prl, which does not load with recent torchaudio releases; run it in a separate environment with Python 3.11, torch/torchaudio 2.4, s3prl, scipy, librosa and transformers below 4.46. That predictor was trained on whole phrases; on single syllables only the change relative to the controls is meaningful. `--judge embedding` compares a middle hidden layer of the same recognizer instead of its phone posteriors (cosine distance), which keeps sub-phonemic detail that the phone layer discards. A judge whose harmful substitutions do not change its score more than harmless ones has failed its control: `judge` says so, and `plan` ignores its result file. Judges report on their own. `plan --calibrated --judge-results judge_recognizer.json judge_naturalness.json` lets them merge context pairs of unresolved onsets: a pair the calibration keeps separate is merged when every given judge calls it mergeable. With `--judge-rule no-objection` it is merged when at least one judge establishes equivalence (its upper bound is below the margin) and no judge calls it distinct; `unclear` from a less precise judge then does not block the merge. Judges never add a split.

`plan --calibrated` applies the same decisions to the recording list: unresolved onsets take the calibrated context groups instead of collapsing to one unit, and VC finals follow the calibrated tail groups. Onsets with an evidential decision are not changed, and the tolerance levels still apply to them.

Rows decided this way are marked `calibrated`; rows that still rely on the rough policy are marked `rough`. No listening test is involved. Working decisions exist so that a complete recording scheme can be compiled early; they are not perceptually validated.

### Personal recording list from your own voice

```bash
phonoweave new-session ~/PhonoWeaveSessions --layers C4
```

creates a recording session with a probe list (the supplement page of `phonoweave-gui --page supplement` has the same as a button) of about 50 lines of eight syllables, giving every onset context and every VC final class at least six tokens. `bo`, `po`, `mo` and `fo` are treated as /uo/; `lo` is not used. Record it on the supplement page of `phonoweave-gui`, chanting one syllable per metronome beat. Then

```bash
phonoweave adapt ~/PhonoWeaveSessions/session_YYYYMMDD_HHMMSS
```

builds oto entries from the beat times (`auto-oto`: the take's lag is estimated from vowel onsets near the beats, consonant starts from the preceding vowel's decay within onset-specific limits; uncertain tokens are flagged, and `boundaries_manual.json` overrides any token), runs the calibrated context and VC tail analyses, and either appends a short follow-up round that targets only the undecided pairs, or, when nothing is undecided or the round limit (2 by default) is reached, writes the recording list to `plan/` inside the session.

In the GUI, the supplement page lists previous sessions and has *Check boundaries* and *Analyze this round*; analysis asks for the review first while flagged boundaries remain. The review page shows a spectrogram and the waveform of each flagged syllable with the consonant-start (red) and vowel-onset (blue) lines; keys: 1/2 select a line, arrows move it by 5 ms (Shift: 1 ms), Space plays the syllable, V plays from the vowel onset, Enter confirms and moves on. Corrections are stored in `boundaries_manual.json` and used by every later analysis.

Lower-level diagnostic commands remain available for supported Mandarin contrasts:

```bash
phonoweave analyze /path/to/voicebank --base sh
phonoweave analyze /path/to/voicebank --base s
phonoweave analyze /path/to/voicebank --base x

phonoweave analyze-affricate /path/to/voicebank --base zh
phonoweave analyze-affricate /path/to/voicebank --base ch
phonoweave analyze-affricate /path/to/voicebank --base z
phonoweave analyze-affricate /path/to/voicebank --base c
phonoweave analyze-affricate /path/to/voicebank --base j
phonoweave analyze-affricate /path/to/voicebank --base q

phonoweave analyze-rhotic /path/to/voicebank
phonoweave splice-test /path/to/voicebank --base sh
phonoweave splice-test /path/to/voicebank --base zh
```

## Experimental live calibration

The repository also contains an experimental calibration workflow for elicited recordings, separate from the existing voicebank analysis and synthesis-inventory compiler.

- Record a calibration session with `phonoweave-gui`.
- Annotate consonant onset and consonant–vowel (CV) boundary independently using `python -m phonoweave.calibration_manual_labeler /path/to/session`. The labeler supports sessions containing only a subset of recorded prompts, preserves existing annotation files, and displays synchronized waveform/spectrogram views.
- Evaluate paired onset/CV candidates and experimental noise-compensated onset refinements using the research CLIs under `phonoweave/calibration_*`. Development diagnostics and manual reference scores are not inputs to the default voicebank inventory compiler.
- Compare a new, independently recorded session with the frozen selective-onset procedure using `python -m phonoweave.calibration_independent_session_cli /path/to/new_session --development-session /path/to/development_session --device phone --environment quiet`. Device and environment metadata must reflect the actual capture conditions.

**Validation boundary:** The evaluated paired-fricative detector and selective backtrace were developed primarily for elicited Mandarin `x`/`sh` targets. Reported localization results are from limited development and independent-session recordings, not broad speaker, device, or environmental validation. The experimental calibrator is not yet connected to the production speaker-profile or synthesis-inventory decision rules. Do not interpret its exploratory timing outputs as a validated automatic recording scheme.

Implementation and study limitations are documented in `docs/calibration-*.md`.

## Design principles

- Acoustic difference alone does not imply a separate synthesis unit.
- Split/merge decisions should be speaker-specific and context-aware.
- Failure to find significant evidence is not treated as proof of acoustic equivalence.
- Speaker profiles are neutral with respect to final alias conventions.
- Existing voicebanks are analyzed non-destructively.

## Current Mandarin coverage

The v0.0.1 core supports the current contrast-analysis path for:

- fricatives: `sh`, `s`, `x`
- affricates: `zh`, `ch`, `z`, `c`, `j`, `q`
- rhotic `r` with plain/front/rounded realization analysis

The current synthesis-relevance proxy is exploratory and does not replace perceptual validation. For affricates the proxy substitutes the detected frication body of one context for another and compares the junction with the same token's late frication; the release burst is not part of the substituted segment.

## Status and limitations

v0.0.1 is the first working core analysis milestone. Existing Mandarin voicebanks can be inspected, analyzed, converted to a neutral speaker profile, and compiled into a synthesis-unit inventory.

Current decision rules and thresholds are provisional. They were developed during early validation and should not be interpreted as universal phonetic thresholds or as proof of perceptual equivalence. Results should be treated as research-oriented evidence for recording-scheme design rather than as definitive phonological classification.

Not implemented yet:

- final UTAU/OpenUtau alias compilation
- adaptive `oto.ini` suggestions
- merging supplementary diagnostic items into the compiled reclist
- evidence-based removal of VC connections
- broad cross-speaker validation
- formal perceptual validation
- general language-module support beyond the current Mandarin path

## Data and privacy

PhonoWeave analyzes local voicebank files supplied by the user. This repository does not include third-party voicebanks, test recordings, or bundled speech datasets. Users are responsible for ensuring they have permission to analyze and redistribute any external voicebank or recording material they use with the project.

Generated profiles may contain the source voicebank path. Review generated artifacts before publishing them if the local path contains identifying information.

## Project structure

```text
phonoweave/       core analysis and compilation code
languages/        language-specific inventories and rules
schemas/          shared data formats
docs/             design notes and architecture
tests/            tests
```

## Development

Run the test suite with:

```bash
pytest -q
```

GitHub Actions runs the test suite on supported Python versions for pushes to `main` and for pull requests.

## License

PhonoWeave is released under the MIT License. See `LICENSE`.
