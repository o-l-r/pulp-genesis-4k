# GENESIS

**A 4k demo by OLR, of the group Pulp()** · 24 December 2026 · for Apple Silicon Macs

[![GENESIS, 4k demo](screenshots/02-genesis.jpg)](https://youtu.be/8ihp3HqxRNI)

**[Watch it on YouTube](https://youtu.be/8ihp3HqxRNI)**, in 3840 x 2160 at 60 frames per second.

128 seconds of particles and music, full screen, from the big bang to the first eye that looks back at the
stars. All of it fits in **one executable file of 4096 bytes**. (In the demoscene, "4k" is the size of the
program, not the resolution of the screen.)

There is no picture, no font, no sample and no 3D model inside, and nothing is downloaded. Everything is
computed while you watch: **45 million particles in every frame**, and a piece of music with six voices, drums,
reverb and the sound of wind.

For comparison: the picture above is 131 times the size of the demo.


## Screenshots

| ![In the beginning there were 4096 bytes](screenshots/01-beginning.jpg) | ![The cosmic web](screenshots/03-cosmic-web.jpg) |
|---|---|
| ![A galaxy](screenshots/04-galaxy.jpg) | ![A galaxy above the ocean](screenshots/05-ocean.jpg) |
| ![Jellyfish](screenshots/06-jellyfish.jpg) | ![A tree and its reflection](screenshots/07-tree.jpg) |
| ![An eye, with the galaxy in its pupil](screenshots/08-eye.jpg) | ![...and the universe opened its eyes](screenshots/09-universe.jpg) |


## Platform

| what | requirements |
|---|---|
| Computer | a Mac with **Apple Silicon** (arm64). The demo does not run on Intel Macs |
| System | **macOS 26** (Tahoe) |
| Screen | a Retina screen; on an HDR screen, the lights really are brighter than white |
| Made for and tested on | MacBook Pro 16", M4 Max, macOS 26.5.2: the GPU computes about 100 frames per second at 3456 x 2170 |

It has only been tested on this machine. On a slower GPU, expect fewer frames per second; the picture still stays
in time with the music, because the sound is the clock. On a screen with a different shape, the picture is
stretched. The file `genesis` was built for macOS 26.5; for another version, build it again (see below).


## Run it

```sh
git clone https://github.com/o-l-r/pulp-genesis-4k.git
cd pulp-genesis-4k
./genesis
```

Turn the sound on. A click ends the demo; otherwise it ends by itself after 128 seconds.

The demo writes one small file, `/tmp/Genesis`. macOS also keeps the compiled shader in its cache, as it does for
every program that uses Metal. Do not start the demo from `/tmp` itself: for macOS `genesis` and `Genesis` are the
same name, and the demo would overwrite its own file.

If you download only the file `genesis`, make it executable first: `chmod +x genesis`. The demo is not notarized by
Apple: if macOS refuses to open a downloaded copy, build your own. That takes a few seconds.


## Build it

You need Python 3 and the Xcode command line tools (`xcode-select --install`), nothing else.

```sh
python3 genesis.py
```

This writes the file `genesis` and prints:

```
shader       6415 characters without comments and spaces
data         8758 -> 3123 bytes
executable   1160 ->  847 bytes
shell line            126 bytes (40 are free for the credits)
genesis              4096 bytes
```

On macOS 26.5.2 the result is identical to the file `genesis` in this repository, byte for byte.

The complete source code is **one file, [`genesis.py`](genesis.py)**, with many comments. It contains the texts, the
shader, the list of messages for macOS, the executable in assembly language, the compressor and the build script.


## How it works

**The file.** 4096 bytes, in three parts:

| bytes | contents |
|---:|---|
| 126 | one line of shell script, which unpacks the next part and runs it. It also contains the credits: try `head -1 genesis` |
| 847 | an executable of 1160 bytes, compressed with LZMA. It is written by hand in arm64 assembly, headers and signature included |
| 3123 | the rest of the demo, 8758 bytes before compression |

**The picture.** A single Metal compute shader. Each particle takes a random number and turns it into a position
and a color: a point in a galaxy, on a wave, a tentacle, a twig or an eyelash. Then it adds a little light
to one pixel. There are no surfaces and no polygons. The cosmic web, the arms of the galaxy, the ocean and the iris
all come from the same function, a sum of 16 waves that pushes the particles together into filaments. Physicists
know it as the Zel'dovich approximation, a simple model of how the universe got its structure.

**The texts.** When it starts, the demo draws *its own source code* into a big square picture, in the font Futura.
Only the last 37 lines fit, and these are the texts. The particles look for the letters there.

**The music.** The same shader computes all 7 million stereo samples in the first two frames. Five voices share one
pattern of 16 notes, each voice an octave lower and twice as slow as the one before, down to the bass. A sixth one
plays the melody. The reverb adds 3000 random echoes to each sample.

**The program.** Each call to a macOS function costs a lot of bytes. So there are almost no calls: the demo is a list
of 49 messages to Objective-C objects, 5 bytes each plus some class names, and an interpreter of 224 bytes sends
them one by one. It finds the names of the methods in the memory of macOS itself, by a 24-bit hash.

**The compression.** The last part is unpacked by a small neural network that learns while it reads: 88 observers
guess the next bit and vote, and those that are often right get more weight. The decompressor takes 364 bytes.


## Files

| file | contents |
|---|---|
| `genesis` | the demo, 4096 bytes |
| `genesis.py` | the complete source code and the build script |
| `screenshots/` | pictures made with the shader of the demo. Each one is an average of several frames, so it has less grain than a single frame |


## Credits

| ![Dedicated to Lisa, Alex, Hugo](screenshots/10-dedication.jpg) | ![OLR, 2026](screenshots/11-credits.jpg) |
|---|---|

Code, graphics and music: **OLR** / **Pulp()**, 24 December 2026.

Assisted by **alien AI technology** for massive optimization and fine-tuning.

greetz to **Ze**, **Jay**, **Avygeil**, **Pulsium**, **the Crow** and **Fab²**

Dedicated to **Lisa**, **Alex** and **Hugo**
