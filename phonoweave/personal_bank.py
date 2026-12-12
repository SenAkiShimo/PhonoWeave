from __future__ import annotations

import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

from .auto_oto import TokenBoundary, _load_overrides, oto_entries, process_take
from .final_table import standard_final_class
from .oto_review import load_manual, parse_line
from .prefixmap import midi_to_note, note_to_midi

SUFFIX = {"i_series": "y", "u_series": "w", "v_series": "v", "rounded": "w", "front": "y"}
DEFAULT_LABELS = {"other", "plain", "shared"}
_LABEL = re.compile(r"i_series|u_series|v_series|other|plain|rounded|front|shared")
LABEL_ZH = {
    "i_series": "i 系（i、ie、iao、in、ing…）",
    "u_series": "u 系（u、uo、uai、uan、un…）",
    "v_series": "ü 系（ü、üe、ün）",
    "rounded": "圆唇（后面接 u、o、ou、ong 时）",
    "front": "前（后面接 i 系时）",
    "plain": "普通",
    "other": "其他",
}


def consonant_aliases(units: dict[str, dict]) -> dict[str, str]:
    by_base: dict[str, set[str]] = defaultdict(set)
    aliases: dict[str, str] = {}
    for info in units.values():
        if info["onset"]:
            by_base[info["onset"]].add(info["connection"])
    for info in units.values():
        if not info["onset"] and info["connection"] != "0":
            aliases[info["connection"]] = info["connection"]
    for base, unit_ids in by_base.items():
        used: set[str] = set()
        for unit_id in sorted(unit_ids, key=lambda value: (value != base, value)):
            labels = _LABEL.findall(unit_id[len(base):]) if unit_id.startswith(base) else []
            if unit_id == base or not labels or DEFAULT_LABELS & set(labels):
                alias = base
            else:
                alias = base + SUFFIX.get(labels[0], labels[0][0])
            candidate, number = alias, 2
            while candidate in used:
                candidate, number = f"{alias}{number}", number + 1
            used.add(candidate)
            aliases[unit_id] = candidate
    return aliases


def _rank(tokens: tuple[TokenBoundary, ...], round_number: int) -> tuple:
    checked = all("manual" in token.flags for token in tokens)
    clean = all(not token.flags or token.flags == ("manual",) for token in tokens)
    return (not checked, not clean, -round_number)


def _round_of(meta: dict) -> list[int]:
    rounds = meta.get("rounds") or [{"round": 1, "first_line": 0, "lines": len(meta["lines"])}]
    numbers = [1] * len(meta["lines"])
    for block in rounds:
        for index in range(block["first_line"], block["first_line"] + block["lines"]):
            if index < len(numbers):
                numbers[index] = block["round"]
    return numbers


def _subbanks(layers: list[str], switch_at: list[str] | None = None) -> str:
    pitched = sorted(((note_to_midi(layer), layer) for layer in layers), key=lambda pair: pair[0] or 0)
    if switch_at:
        starts = [note_to_midi(note) for note in switch_at]
        if len(starts) != len(pitched) - 1 or None in starts or starts != sorted(starts):
            raise ValueError("give one switch note per boundary between pitches, from low to high")
    else:
        starts = [(low + high) // 2 + 1 for (low, _), (high, _) in zip(pitched, pitched[1:])]
    lines = ["subbanks:"]
    for position, (midi, layer) in enumerate(pitched):
        low = 24 if position == 0 else starts[position - 1]
        high = 107 if position == len(pitched) - 1 else starts[position] - 1
        lines += [
            "- color: ''",
            "  prefix: ''",
            f"  suffix: '_{layer}'",
            "  tone_ranges:",
            f"  - {midi_to_note(low)}-{midi_to_note(high)}",
        ]
    for _, layer in pitched:
        lines += [
            f"- color: '{layer}'",
            "  prefix: ''",
            f"  suffix: '_{layer}'",
            "  tone_ranges:",
            f"  - {midi_to_note(24)}-{midi_to_note(107)}",
        ]
    return "\n".join(lines) + "\n"


def _manual_line(manual: dict, layer: str, line: str, folder: Path) -> str:
    entry = parse_line(line)
    replacement = manual["lines"].get(f"{layer}/{entry['alias']}") if entry else None
    if replacement and (folder / replacement.split("=", 1)[0]).is_file():
        return replacement
    return line


def export_bank(session: Path, name: str = "PhonoWeave") -> dict:
    session = session.expanduser().resolve()
    meta = json.loads((session / "session.json").read_text(encoding="utf-8"))
    units = json.loads((session / "plan" / "syllable_units.json").read_text(encoding="utf-8"))
    aliases = consonant_aliases(units)
    beat_period = 60000.0 / meta["bpm"]
    overrides = _load_overrides(session)
    rounds = _round_of(meta)
    layers = list(meta["layers"])
    multi = len(layers) > 1 and all(note_to_midi(layer) is not None for layer in layers)

    def tail_of(item: TokenBoundary) -> str:
        info = units.get(item.syllable)
        return info["tail"] if info else standard_final_class(item.onset or "", item.final)

    def consonant_of(item: TokenBoundary) -> str | None:
        info = units.get(item.syllable)
        if info is None or info["connection"] not in aliases:
            return None
        return aliases[info["connection"]]

    manual = load_manual(session)
    output = session / "voicebank"
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    report = {"folder": str(output), "layers": {}, "unchecked": []}
    for layer in layers:
        best: dict[str, tuple[tuple, str]] = {}
        folder = output / layer
        folder.mkdir()
        for index, tokens in enumerate(meta["lines"]):
            result = process_take(session, layer, index, list(tokens), beat_period, overrides)
            if result is None:
                continue
            wav, _, boundaries = result
            shutil.copy2(session / layer / wav, folder / wav)
            for alias, line, involved in oto_entries(wav, boundaries, tail_of, consonant_of):
                if multi:
                    alias_with_suffix = f"{alias}_{layer}"
                    line = line.replace(f"={alias},", f"={alias_with_suffix},", 1)
                rank = _rank(involved, rounds[index])
                if alias not in best or rank < best[alias][0]:
                    best[alias] = (rank, line)
        lines = [line for _, line in sorted(best.values(), key=lambda pair: pair[1])]
        lines = [_manual_line(manual, layer, line, folder) for line in lines]
        (folder / "oto.ini").write_text("\n".join(lines) + "\n", encoding="utf-8")
        report["layers"][layer] = len(lines)
        report["unchecked"] += [
            f"{layer}: {alias}" for alias, (rank, _) in sorted(best.items()) if rank[1]
        ]

    vowels: dict[str, list[str]] = defaultdict(list)
    consonants: dict[str, list[str]] = defaultdict(list)
    for text, info in sorted(units.items()):
        vowels[info["tail"]].append(text)
        if info["connection"] in aliases:
            consonants[aliases[info["connection"]]].append(text)
    presamp = ["[VERSION]", "1.7", "[VOWEL]"]
    presamp += [f"{tail}={tail}={','.join(items)}" for tail, items in sorted(vowels.items())]
    presamp += ["[CONSONANT]"]
    presamp += [f"{alias}={','.join(items)}=1" for alias, items in sorted(consonants.items())]
    (output / "presamp.ini").write_text("\n".join(presamp) + "\n", encoding="utf-8")
    (output / "character.txt").write_text(f"name={name}\n", encoding="utf-8")
    yaml = (
        f"name: {name}\n"
        "text_file_encoding: utf-8\n"
        "default_phonemizer: OpenUtau.Plugin.Builtin.ChineseCVVCPhonemizer\n"
    )
    (output / "character.yaml").write_text(yaml + (_subbanks(layers) if multi else ""), encoding="utf-8")
    (output / "拆音说明.md").write_text(
        guide(units, aliases, vowels, consonants, report, layers, multi), encoding="utf-8"
    )
    return report


def guide(units, aliases, vowels, consonants, report, layers, multi) -> str:
    split_bases = defaultdict(list)
    for unit_id, alias in aliases.items():
        base = next(info["onset"] for info in units.values() if info["connection"] == unit_id)
        if base:
            split_bases[base].append((alias, unit_id))
    split_bases = {base: items for base, items in split_bases.items() if len(items) > 1}
    zero = sorted({info["connection"] for info in units.values() if not info["onset"]} & set(aliases))

    out = ["# 拆音说明", ""]
    out += [
        "## 文件夹里有什么",
        "",
        f"- `{'/'.join(layers)}/`：录音 wav 和 oto.ini。"
        + ("每个音高一个文件夹，别名后面带 `_音高` 后缀，由 character.yaml 按音域自动切换。" if multi else ""),
        "- `presamp.ini`：告诉 OpenUtau 每个音节的韵尾属于哪一类、声母用哪个辅音条目。",
        "- `character.yaml`：默认音素器设为 ZH CVVC。",
        "",
        "## 怎么用",
        "",
        "1. 把整个 `voicebank` 文件夹复制到 OpenUtau 的 Singers 文件夹里，可以改成你想要的名字。",
        "2. 在 OpenUtau 里选这个歌手，音素器会自动用 ZH CVVC。",
        "3. 歌词直接写拼音，比如 `ni hao`。ü 写成 v，比如 `nv`、`lve`。",
        "",
        "## 条目怎么命名",
        "",
        "| 类型 | 例子 | 用途 |",
        "|---|---|---|",
        "| CV | `ba` | 一个音节从辅音开始到元音持续段 |",
        "| 句首 CV | `- ba` | 前面是静音时用 |",
        "| VC | `a b` | 前一个音的韵尾过渡到下一个音的辅音 |",
        "| 结尾 | `a R` | 前一个音的韵尾收到静音 |",
        "",
        "VC 里前半是韵尾类别，后半是辅音条目名，下面两张表列出了它们分别对应哪些音节。",
        "查两个字中间用哪个 VC：在「韵尾类别」表里找前一个字，在「辅音条目」表里找后一个字，"
        "把两个名字用空格连起来。比如 yue guang：yue 属于哪一类就写哪一类，guang 的辅音条目是 g，"
        "合起来就是「那一类 g」。",
        "",
    ]
    out += ["## 辅音条目", ""]
    if split_bases:
        out += [
            "这些声母按你的发音分成了几种，接在不同韵母前用不同的 VC：",
            "",
            "| 条目 | 用于 |",
            "|---|---|",
        ]
        for base in sorted(split_bases):
            for alias, _ in sorted(split_bases[base]):
                out.append(f"| `{alias}` | {'、'.join(consonants[alias])} |")
        out.append("")
    same = sorted(base for base in {info["onset"] for info in units.values() if info["onset"]} if base not in split_bases)
    out += [f"其余声母不分，条目名就是声母本身：{'、'.join(f'`{base}`' for base in same)}。", ""]
    if zero:
        out += [
            "零声母音节（y、w 开头和 a、o、e 开头的）前面的 VC 按开头分组：",
            "",
            "| 条目 | 用于 |",
            "|---|---|",
        ]
        out += [f"| `{alias}` | {'、'.join(consonants[alias])} |" for alias in zero]
    else:
        out += ["零声母音节（y、w 开头和 a、o、e 开头的）前面没有录 VC，直接用它们的 CV 接上去。"]
    out += [
        "",
        "## 韵尾类别",
        "",
        "测下来结尾听不出差别的韵母合成一类，共用同一套 VC 和结尾条目：",
        "",
        "| 类别 | 包含的韵母 | 音节 |",
        "|---|---|---|",
    ]
    for tail, items in sorted(vowels.items()):
        finals = sorted({units[text]["final"] for text in items})
        out.append(f"| `{tail}` | {'、'.join(finals)} | {'、'.join(items)} |")
    out += [
        "",
        "## oto 参数是怎么定的",
        "",
        "切点来自录音时的节拍和自动检测，你在「检查切点」里改过的音节以你的为准。",
        "",
        "- CV：左边界在辅音起点前 10 毫秒（句首 30 毫秒），先行发声对准元音起点，固定段到元音起点后 40 毫秒。",
        "- VC：从下一个辅音起点前 150 毫秒开始，先行发声对准辅音起点，到下一个元音起点结束。",
        "- 结尾 R：从元音结束前 150 毫秒开始，到元音结束后 100 毫秒。",
        "- 同一个条目录了不止一次时，优先用你检查过的那一次，其次是没有被标记可疑的，最后是更晚录的。",
        "",
        "想手动微调，可以在 OpenUtau 里右键歌手打开 oto 编辑，或者用 vLabeler 打开对应文件夹的 oto.ini。",
        "",
    ]
    if report["unchecked"]:
        out += [
            "## 建议看一眼的条目",
            "",
            "下面这些条目用到的切点被自动检测标记为可疑，而且没有被你检查过。听起来不对的话优先修这些：",
            "",
            "、".join(f"`{item}`" for item in report["unchecked"]),
            "",
        ]
    return "\n".join(out)


PLUGIN_PHONEMIZER = "PresampSwitch.ChineseCVVCSwitchPhonemizer"


def merge_banks(
    output: Path,
    banks: list[Path],
    name: str = "PhonoWeave",
    image: Path | None = None,
    portrait: Path | None = None,
    switch_at: list[str] | None = None,
) -> dict:
    pictures_in = {}
    for key, picture in (("image", image), ("portrait", portrait)):
        if picture is not None:
            picture = picture.expanduser()
            if not picture.is_file():
                raise ValueError(f"{picture} not found")
            pictures_in[key] = picture
    folders = []
    for bank in banks:
        bank = bank.expanduser().resolve()
        folder = bank / "voicebank" if (bank / "voicebank" / "presamp.ini").is_file() else bank
        if not (folder / "presamp.ini").is_file():
            raise ValueError(f"{bank} has no voicebank: finish that session first")
        layers = [child for child in folder.iterdir() if (child / "oto.ini").is_file()]
        if len(layers) != 1:
            raise ValueError(f"{folder} must hold exactly one pitch")
        folders.append((folder, layers[0]))
    names = [layer.name for _, layer in folders]
    if len(set(names)) != len(names):
        raise ValueError("two voicebanks have the same pitch")
    if any(note_to_midi(layer) is None for layer in names):
        raise ValueError("every pitch folder must be named after a note, such as C4")
    _subbanks(names, switch_at)
    output = output.expanduser().resolve()
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    counts = {}
    for position, (folder, layer) in enumerate(folders):
        target = output / layer.name
        shutil.copytree(layer, target, ignore=shutil.ignore_patterns("oto.ini"))
        lines = []
        for line in (layer / "oto.ini").read_text(encoding="utf-8").splitlines():
            entry = parse_line(line)
            if entry is None:
                continue
            lines.append(line.replace(f"={entry['alias']},", f"={entry['alias']}_{layer.name},", 1))
        (target / "oto.ini").write_text("\n".join(lines) + "\n", encoding="utf-8")
        counts[layer.name] = len(lines)
        presamp = (folder / "presamp.ini").read_text(encoding="utf-8")
        (output / f"presamp_{layer.name}.ini").write_text(presamp, encoding="utf-8")
        if position == 0:
            (output / "presamp.ini").write_text(presamp, encoding="utf-8")
        guide_file = folder / "拆音说明.md"
        if guide_file.is_file():
            shutil.copy2(guide_file, output / f"拆音说明_{layer.name}.md")
    pictures = {}
    for key, picture in pictures_in.items():
        target = f"{key}{picture.suffix.lower()}"
        shutil.copy2(picture, output / target)
        pictures[key] = target
    character = f"name={name}\n" + (f"image={pictures['image']}\n" if "image" in pictures else "")
    (output / "character.txt").write_text(character, encoding="utf-8")
    yaml = (
        f"name: {name}\n"
        "text_file_encoding: utf-8\n"
        f"default_phonemizer: {PLUGIN_PHONEMIZER}\n"
    )
    yaml += "".join(f"{key}: {target}\n" for key, target in pictures.items())
    (output / "character.yaml").write_text(yaml + _subbanks(names, switch_at), encoding="utf-8")
    return {"folder": str(output), "entries": counts}


def merge_main(argv: list[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="phonoweave merge-banks")
    parser.add_argument("output", type=Path, help="folder for the combined voicebank")
    parser.add_argument("banks", type=Path, nargs="+", help="sessions or voicebank folders, one per pitch")
    parser.add_argument("--name", default="PhonoWeave")
    parser.add_argument("--image", type=Path, help="avatar picture")
    parser.add_argument("--portrait", type=Path, help="full-body picture shown behind the piano roll")
    parser.add_argument(
        "--switch-at",
        nargs="+",
        metavar="NOTE",
        help="lowest note of each higher pitch, e.g. D5; default halfway between the pitches",
    )
    args = parser.parse_args(argv)
    try:
        result = merge_banks(args.output, args.banks, args.name, args.image, args.portrait, args.switch_at)
    except ValueError as error:
        print(f"error: {error}")
        return 2
    print(f"Voicebank: {result['folder']}")
    for layer, count in result["entries"].items():
        print(f"  {layer}: {count} entries")
    print((Path(result["folder"]) / "character.yaml").read_text(encoding="utf-8").split("subbanks:")[1].strip())
    print("Needs the PresampSwitch phonemizer (ZH CVVC Switch) in OpenUtau:")
    print("  https://github.com/SenAkiShimo/PresampSwitch")
    return 0
