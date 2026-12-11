# PhonoWeave Chinese CVVC phonemizer for OpenUtau

Works like the built-in ZH CVVC phonemizer, but each pitch subbank can have its own
splitting scheme. For a subbank with suffix `_C4`, the phonemizer reads
`presamp_C4.ini` from the voicebank folder; subbanks without their own file use
`presamp.ini`. This lets every pitch of a voicebank keep the units decided for it.

VC entries are looked up with the scheme of the previous note's pitch, since that is
the subbank the VC sample comes from; CV and ending entries use the current note's
scheme.

## Install

Copy `PhonoWeave.OpenUtauPlugin.dll` into the `Plugins` folder of OpenUtau and restart
it. Then choose "ZH CVVC PW" as the phonemizer, or set it as the default in the
voicebank's `character.yaml`:

```yaml
default_phonemizer: PhonoWeave.OpenUtauPlugin.PhonoWeaveChineseCVVCPhonemizer
```

Built against OpenUtau 0.1.539.

## Build

```
git clone --depth 1 --branch build/0.1.539 https://github.com/stakira/OpenUtau.git openutau-plugin/OpenUtau
dotnet build openutau-plugin/PhonoWeave.OpenUtauPlugin.csproj -c Release
```
