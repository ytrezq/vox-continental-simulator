# voxsim

A small open source simulator of a **Vox Continental** style transistor organ.
It plays a MIDI file and writes a WAV file.

*[Français plus bas](#français)*

## What it simulates

- Twelve oscillators, with the lower octaves derived from them, so octaves stay locked together.
- The individual tuning of each oscillator, measured on a recording of the real instrument.
- The drawbar mix: 16', 8', 4' and the mixture, in nine measured settings.
- The vibrato: about 7.7 Hz, with a slightly different depth for each oscillator.
- The original 49 keys, C2 to C6. As on the real organ, key velocity has no effect.

It was built to find out which keys were held on a 1964 recording, by comparing
its sound with the record. The settings are therefore those of one instrument on
one record, not a model of every Vox Continental. **No audio from the recording
and no transcription of the song is included**, only measured numbers
(`voxsim_data.npz`).

## Download

Get the program for your system from the [Releases](../../releases) page.
No installation or Python needed.

Linux needs glibc 2.35 or later (Ubuntu 22.04 and newer), macOS probably version 14 or later.

The programs are not signed. macOS and Windows may show a warning the first time.
`SHA256SUMS.txt` lets you check the files.

## Use

```
voxsim song.mid                      # writes song.wav
voxsim song.mid -o organ.wav -r 3    # drawbar setting 3 (1 to 9, default 5)
voxsim song.mid --no-vibrato
voxsim song.mid --channel 1          # play only MIDI channel 1
```

`--song` replays the drawbar changes and the vibrato measured through the whole
reference recording. It is only useful with a MIDI file aligned to that recording.

## Run from source

```
pip install -r requirements.txt
python voxsim.py song.mid
python test_voxsim.py
```

## Limits

- Offline only: it does not play live.
- The output is mono, 22.05 kHz. The level is normalised for each file.
- MIDI volume, expression, sustain pedal and pitch bend are ignored.
- MIDI files longer than 30 minutes are refused.
- Notes outside C2 to C6 are skipped, and so is channel 10 (drums).

## Licence

MIT, see [LICENSE](LICENSE). The downloadable programs also contain third-party
libraries, listed with their licences in the archive.

This is an independent project. Vox and Continental are trademarks of their
owner, who is not involved and does not endorse it.

---

## Français

Un petit simulateur libre d'orgue à transistors de type **Vox Continental** :
il lit un fichier MIDI et produit un fichier WAV.

L'accordage de chaque oscillateur, les neuf réglages de tirettes et le vibrato ont
été mesurés sur un enregistrement de 1964. Ni le son du disque ni la transcription
du morceau ne sont inclus.

Téléchargez le programme pour votre système dans les [Releases](../../releases), puis :

```
voxsim morceau.mid                   # crée morceau.wav
voxsim morceau.mid -r 3              # réglage de tirettes 3 (1 à 9, 5 par défaut)
```

Il ne joue pas en direct. La vélocité, le volume MIDI et la pédale de sustain sont ignorés.
