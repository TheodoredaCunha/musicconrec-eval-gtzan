# GTZAN dataset

Extract the genre audio folders directly into this folder, or into
`genres/`, `genres_original/`, or `Data/genres_original/`.

Expected genre folders: blues, classical, country, disco, hiphop, jazz,
metal, pop, reggae, rock. Each contains the original audio tracks (.wav,
.au, .flac, .ogg, or .mp3 if your SoundFile installation supports it).

The actual audio dataset is not included. Do not use the derived feature CSV
files or split 3-second excerpts instead of the original tracks.

Optional: put the official published fault-filtered partition text files
(train_filtered.txt, valid_filtered.txt, test_filtered.txt) into splits/.
See the project README for instructions.
