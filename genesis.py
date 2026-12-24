#!/usr/bin/env python3
# ================================================================================================
#
#       G   E   N   E   S   I   S
#
#       a 4k demo by OLR, of the group Pulp()
#       24 December 2026
#
#       greetz to Ze, Jay, Avygeil, Pulsium, the Crow and Fab²
#       dedicated to Lisa, Alex and Hugo
#
# ================================================================================================
#
#  128 seconds of particles and music in ONE executable file of 4096 bytes, for Apple Silicon Macs.
#  No picture, no font, no sample and no 3D model inside: everything is computed while you watch.
#
#  This file is the complete source code. It only needs Python 3 and the Xcode command line tools:
#
#       python3 genesis.py          builds the executable "genesis", exactly 4096 bytes
#       ./genesis                   runs it, full screen and with sound (a click quits)
#
#  Made on a MacBook Pro 16" (M4 Max) with macOS 26.5.2.
#
#
#  HOW IT WORKS
#
#  The picture and the music are made by a small program for the graphics processor, a "shader"
#  written in Metal. macOS contains a Metal compiler, so the demo can carry the shader as text.
#  Text compresses well, and most of the 4096 bytes are nothing but this compressed text.
#
#       bytes    contents
#       -----    --------
#          126   one line of shell script. It unpacks the next part into the file /tmp/Genesis,
#                followed by a copy of the whole demo, and runs it.
#          847   an executable of 1160 bytes, written by hand in assembly language, and compressed
#                with LZMA because the "zcat" of macOS can unpack that. It contains:
#                   - the headers and the signature that macOS wants to see
#                   - a decompressor, much stronger than LZMA, for the last part
#                   - an interpreter that sends messages to Objective-C objects
#         3123   8758 bytes of data, compressed by that stronger method:
#                   - the list of messages: open the screen, start the sound, run the shader...
#                   - the shader, and the texts that you read on the screen
#
#
#  PARTS OF THIS FILE
#
#       1   the texts
#       2   the shader          Metal           the picture and the music
#       3   the messages        Objective-C     what the program asks macOS to do
#       4   the executable      arm64 assembly  headers, decompressor, interpreter, signature
#       5   the compressor      C               the counterpart of the decompressor
#       6   the build           Python          puts everything together
#
#  Part 2 is the heart of the demo. If you only want to know how the pictures are made, read that.
#
# ================================================================================================

import collections
import hashlib
import lzma
import os
import re
import struct
import subprocess
import tempfile
import zlib


# ================================================================================================
#  1.  THE TEXTS
#
#  18 pages of two lines. A page stays on the screen for 7.35 seconds (12 beats of the music). Only
#  the first two are faster, 4.9 seconds each, because the big bang does not wait. The last one stays
#  until the end. An empty page is a pause.
#
#  They are stored as a comment at the end of the shader. When it starts, the demo draws its own
#  source code into a square picture, in the font Futura. Only the last 37 lines of the code fit in
#  it: the 36 lines of the texts, and the end of the comment. The particles then look there for the
#  letters.
# ================================================================================================

TEXTS = r'''
            Pulp()
           presents
     In the beginning
there were 4096 bytes
       G E N E S I S
          4k demo


greetz
Ze


respect
Jay


props
Avygeil


cheers
Pulsium


hail
the Crow


salute
Fab²
   ...and the universe
     opened its eyes
Dedicated to
Lisa, Alex, Hugo

OLR, 2026
'''


# ================================================================================================
#  2.  THE SHADER
#
#  Everything is made of particles: there is no surface, no polygon and no image. For each frame the
#  GPU throws 45 million particles. Each one computes its position and its color in the current scene,
#  and leaves a little light in one pixel of a buffer.
#
#  The same shader computes the 7 million stereo samples of the music, once, in the first two frames.
#
#  WIDTH, IMAGE and the other long names in capitals are the numbers of the table below. The build script
#  writes them into the code, then it removes the comments and the spaces, and shortens the names.
#
#  Metal looks like C. These words are new to a C programmer:
#
#       float3 q                three numbers in one: q.x, q.y, q.z, or q.r, q.g, q.b for a color;
#                               q.xz is two of them, q.xzy is q with y and z exchanged. sin(q) and
#                               q * p work on x, y and z separately
#       normalize(q)            the direction of q: the same arrow, but with length 1
#       dot(p, q)               how far q goes in the direction p. If both have length 1, it is 1 for
#                               the same direction, 0 for a right angle, -1 for opposite directions
#       reflect(q, p)           the direction q after a mirror; p points straight out of the mirror
#       mix(a, b, t)            goes from a to b while t goes from 0 to 1
#       smoothstep(a, b, t)     goes smoothly from 0 to 1 while t goes from a to b
#       fract(t)                the part of t after the decimal point
#       saturate(t)             t, but never less than 0 and never more than 1
#       step(a, t)              0 if t is less than a, else 1
#       uint &seed              the function changes the variable of its caller
#       device, thread          where a variable is: in the shared memory, or private to one run
#       kernel                  the function that the GPU runs, many times in parallel
#       [[ ... ]]               tells Metal what to put into an argument of the kernel: "pixel" gets the
#                               position of the run, from (0, 0) to (3455, 2169), different in each run
# ================================================================================================

WIDTH, HEIGHT = 3456, 2170              # the screen of a MacBook Pro 16", in pixels, without the notch

NUMBERS = dict(
    WIDTH    = WIDTH,
    PIXELS   = WIDTH * HEIGHT,
    CENTER_X = WIDTH // 2,
    CENTER_Y = HEIGHT // 2,
    ZOOM     = 3200,                    # size in pixels of an object of size 1 at distance 1

    # The program and the GPU share one block of memory of 1 GB. It starts with the messages and the
    # shader; the music overwrites the shader, which is not needed anymore once it is compiled.
    # SAMPLES, the place of the music, is a result of the build.
    DRY      = 8000000,                 # stereo samples without reverb (in samples, counted from SAMPLES)
    IMAGE    = 30000000,                # the light of the particles (in pixels of 16 bytes)
    HISTORY  = 12000000,                # the average of the last frames (counted from IMAGE)
    GLOW     = 20000000,                # the halo (counted from IMAGE)
    TEXT     = (1 << 28)                # the picture of the texts, 4864 x 4864 pixels of 8 bytes (in bytes)
             + (4864 - 35 * 130) * 4864 * 8     # "In the beginning" is the 35th line from the bottom
             + 6                        # the opacity of a pixel: 0 = nothing, 60 = inside a letter
             - 30000000 * 16,           # counted from IMAGE too
)

SHADER = r'''
using namespace metal;

// Three shortcuts.
#define TAU     6.29                                        // a full turn; a bit more than 2 pi, see random()
#define dir(a)  sin(a + float2(1.57, 0))                    // the unit vector (cos a, sin a)
#define rot(a)  float2x2(dir(a), dir(a + 1.57))             // the matrix that turns by the angle a


// ----------------------------------------------------------------------------------------------
//  Random numbers. Each call scrambles the seed and returns a number between 0 and 0.9988. The seed
//  must not be 0: it would stay 0 forever.
// ----------------------------------------------------------------------------------------------

float random(thread uint &seed) {
    return (seed = (seed ^ seed >> 15) * 2654435769u) / 4.3e9;
}


// ----------------------------------------------------------------------------------------------
//  The only "noise" of the demo: the sum of 16 plane waves with random directions, each one
//  1.25 times finer than the one before.
//
//      freq          frequency of the first wave, the longest one
//      size          strength of all the waves; the first one gets size * pow(freq, -smooth)
//      smooth        how much weaker the finer waves are: 0.1 = rough (ocean), 1 = smooth (galaxy)
//      time          makes the waves move; 0 = they stand still
//
//      result.w      height of the waves at this point
//      result.xyz    the point itself, pushed along the slope of that height
//
//  Particles that are pushed like that gather in sheets, filaments and knots. Cosmologists do
//  the same thing (the Zel'dovich approximation) to simulate how the universe got its structure.
//  Here it also makes the arms of the galaxy, the ocean, the tentacles and the iris.
// ----------------------------------------------------------------------------------------------

float4 waves(float3 point, float freq, float size, float smooth, float time) {
    float4 sum = float4(point, 0);
    uint   seed = 9;                            // the same for all the particles: they must feel the same waves

    for (int j = 0; j < 16; j++) {
        float3 k = normalize(float3(random(seed), random(seed), random(seed)) - 0.5);
        float  phase = dot(k, point) * freq + j + time * sqrt(freq);        // fine waves are slower, as on water
        sum += float4(k * sin(phase), -cos(phase) / freq) * size * pow(freq, -smooth);
        freq *= 1.25;
    }
    return sum;
}


// ----------------------------------------------------------------------------------------------
//  One particle: where is it, and what color does it have?
//
//      scene     0..2  one long scene: spark, big bang, cosmic web
//                   3  galaxy
//                   4  galaxy above the ocean
//                   5  jellyfish
//                   6  tree
//                   7  eye, with a galaxy in its pupil
//                8, 9  that galaxy alone
//      T         clock of the demo; 1 unit = 7.35 s = 12 beats = one page of text
//      seed      the identity of the particle: everything about it comes from this number
//      part      0..1, says which part of the scene the particle belongs to
//      color     result: red, green, blue, and dust. Dust makes its whole pixel darker; the texts have
//                negative dust, which makes them white. Something small on the screen gets as many
//                particles as something large, so each of them must give less light: this is why the
//                text is multiplied by l * l, the big bang by its size, the eye by 1 / distance ^ 2
//      memory    only needed to look into the picture of the texts
//
//  The result is a position in front of the camera: x to the right, y up, and the depth z (1 = sharp).
//
//  The whole demo on the clock T. From 3 on, scene n begins at T = 2n - 1:
//
//      T       -0.3     1       2      5       7      9          11     13     15      17.1
//      time    0:00     0:10    0:17   0:39    0:54   1:09       1:23   1:38   1:53    2:08
//              spark    bang    web    galaxy  ocean  jellyfish  tree   eye    galaxy  end
// ----------------------------------------------------------------------------------------------

float3 particle(int scene, float T, uint seed, float part, thread float4 &color, device float4 *memory) {

    // Four random numbers, and a few variables that every scene uses in its own way.
    float  u = random(seed), v = random(seed), w = random(seed), x = random(seed),
           a = v * TAU,                                     // an angle
           k = w * 2 - 1,                                   // a position along something
           yaw, pitch,                                      // direction of the camera
           r,                                               // a radius
           l = 0;                                           // a length
    float3 q = float3(dir(a) * sqrt(1 - k * k), k),         // the particle; at first a random point on a sphere
           p;
    float4 d;                                               // a result of waves()
    color = 0;


    // ---- The text ----------------------------------------------------------------------------
    // 4% of the particles, that is 1.8 million, take a random place on the current page: 1100 x 260
    // pixels, or two lines, in the picture of the texts. The ones that hit a letter are bright, the
    // others stay dark. Between two pages they fly around like dust.
    //
    // Here T counts the pages. Page -1 is "Pulp() presents", page 1 is the title: it begins with the
    // big bang, at T = 1. Before that the pages turn faster (T * 1.5 - 0.5). The last page, 16, stays.
    //
    // Pages -1 to 2 and page 14 are big, in the middle of the screen. The others, the greetings, the
    // dedication and the signature, are half as big. They are at the bottom left, the signature at the
    // bottom right.

    if (part > 0.96) {
        T = min3(T, T * 1.5 - 0.5, 16.5);
        l = abs(T - 8.5) > 5.5 && T < 15 ? 1 : 0.5;         // size
        r = pow(abs(fract(T) * 2 - 1), 20.);                // disorder: 0 in the middle of a page, 1 between two pages
        color = ((device uchar *)memory)[TEXT + (int(x * 1100 + u) + int((floor(T) + v) * 260 + w) * 4864) * 8]
              * float4(5, 4, 3, -1) * l * l / 20;
        return float3(x * 1100 - 515, 130 - v * 260, 0) * l / 1300
             - (1 - l) * float3(T < 16 ? 0.56 : -0.97, 0.3, 0) + q * r + float3(0, 0, 1);
    }


    // From here on T is the clock of the scene; 1 unit = 2 beats. A scene goes from 0 to 12 (below 0:
    // the particles that fly in early). Scenes 0 to 2 share one clock, from 0 to 24, and so do 7 to 9.
    T = scene < 3 ? max(T - 1, 0.) * 6 : (T + 1 - min(scene, 7) * 2) * 6;

    yaw = T * 0.07;
    pitch = 0.5 - T * 0.04;

    // Not the position of the camera, but the position of the scene seen from the camera: x, y, distance.
    // The last line adds it to q. (The ocean subtracts it first: its q is already seen from the camera.)
    float3 camera = float3(0, 0, 7.5 - T * 0.2);


    // ---- Spark, big bang, cosmic web ---------------------------------------------------------
    // While T is still 0, the universe is one tiny point: the spark. Then a sphere of particles explodes,
    // and slowly becomes a ball of cosmic web (k: 0 to 1), with the camera inside. In each mix(a, b, k),
    // a is for the explosion and b for the web. In the explosion the distance of a particle is random,
    // but much larger where the waves are high: these are the rays. In the web the waves push the
    // particles together, more and more.

    if (scene < 3) {
        k = smoothstep(1., 6., T);
        d = waves(q * mix(6, pow(u, 0.2) * 7, k), 1.3, mix(1, 0.16 * sqrt(T), k), 1.15, 0);
        color.rgb = exp(d.w * mix(float3(5, 3, 1), float3(7.5, 4.5, 3), k))
                  * mix(float3(1.2 - u, 0.4, 0.1 + u * u), float3(0.3, 0.3, 0.7), k)
                  * (0.6 + 12 * exp(-T * 2));               // the flash
        r = 1.001 - exp(-T * 0.7);                          // size of the universe: it starts at 0.001
        color *= r * (r + 0.1);
        q = d.xyz * mix(sqrt(-log(u)) * exp(d.w * 3) * 0.4, 1, k) * r;
    } else {


        // ---- Galaxy --------------------------------------------------------------------------
        // Alone, then above the ocean (half of the particles), in the pupil of the eye, and alone again.

        if (scene < 4 || (scene < 5 && fract(part * 6) > 0.5) || (scene > 6 && part > 0.8) || scene > 7) {
            if (scene > 3) part = fract(scene < 5 ? part * 12 : part * 40);         // 0..1 again

            // the core (not in scene 3: there the particles with part > 0.96 are the text)
            if (part > 0.96) {
                q = q.xzy * 0.05 * pow(u + 0.02, -0.7);
                color = float4(1.4, 0.8, 0.4, 0);
            } else {
                k = part < 0.25 ? 1 : w;                    // 0: old quiet stars, 1: young stars and dust, in the arms
                r = -log(u) * (0.24 + k * 0.54);            // the density falls exponentially
                a += part < 0.25 ? 0.3 * sin(2 * a) + 0.5   // sin(2a) gathers them in two arms
                                 : 0.4 * k * sin(2 * a);
                // a thin disk (y is its thickness); the waves gather the young stars and the dust in filaments
                d = waves(float3(dir(a) * r, (x - 0.5) * 0.1).xzy, 3, 0.8 * k * min(r + 0.1, 1.), 1, 0);
                q = d.xyz;
                q.xz = rot(3 * log(length(d.xz) + 0.15) - T * 0.02) * d.xz;     // wind the arms into a spiral
                q.y *= 0.2;                                                     // and make it flat

                color.rgb = mix(float3(1, 0.5, 0.2), float3(0.2, 0.45, 1), smoothstep(0., 1., k * 0.6 + r * 0.5))
                          + float3(1, 0.2, 0.4) * exp(d.w * 30 - 3) * k;        // pink clouds of gas
                if (part < 0.25) color = float4(0, 0, 0, min(1., r * 4));       // dust
            }

            pitch = 1.2 - T * 0.07;
            camera.z = 6.5 - T * 0.15;
            if (scene == 4) {                               // above the ocean: seen from the side
                q *= 2;
                pitch = 0.25;
                camera = float3(0, 1 + T * 0.05, 9);
                color *= 0.6;
            }
            if (scene > 6) {                                // in the pupil: small, fades at the end
                q *= 0.12;
                pitch = 1.2;
                color *= 0.03 * exp(min(0., 5 - T * 0.5));
            }


        // ---- Ocean ---------------------------------------------------------------------------
        // The particles are spread evenly on the screen, and projected on the water.

        } else if (scene < 5) {
            q = float3(v - 0.5, 0, 0.6) / (u + 0.012);
            p = q + float3(0, 0, T * 0.3);                  // we fly forward
            d = waves(p, 0.8, 0.1, 0.1, T * 1.5);
            p = d.xyz - p;                                  // slope of the water
            q += p * 0.15;
            q.y = d.w - 0.7;                                // its height

            p = normalize(float3(-p.x, 1, -p.z));           // the normal
            r = dot(p, normalize(q));
            p = reflect(normalize(q), p);                   // where do we look after the reflection?
            k = saturate(dot(p, normalize(float3(0, 0.16, 1))));                    // 1: into the core of the galaxy

            // Three lights. First the blue sky: the water reflects it best where we look flat over it (there r
            // is 0; straight down it is -1), and it is brightest at the horizon. Then the core of the galaxy:
            // a golden glitter, and a wide purple glow around it. Last, the crests of the waves.
            color.rgb = float3(0.1, 0.35, 0.6) * pow(saturate(1 + r), 4.) * exp(-3 * p.y) * 1.5
                      + float3(1, 0.6, 0.3) * 30 * pow(k, 200.) + float3(0.5, 0.3, 0.6) * pow(k, 8.)
                      + float3(0, 0.12, 0.14) * max(d.w + 0.1, 0.) * 4;             // light through the crests
            yaw = pitch = 0;
            q -= camera;


        // ---- Jellyfish -----------------------------------------------------------------------

        } else if (scene < 6) {
            uint fish = random(seed) * random(seed) * 9,    // nine of them; the first ones get more particles
                 g = fish * 3;
            T = T * 1.5 + fish * 2;                         // they do not swim in step

            // the bell: k goes from its top to its rim, a goes around
            k = sqrt(u);
            color.rgb = float3(0.05, 0.2, 0.4) * (0.4 + k * k * 2 * pow(0.5 + 0.5 * cos(16 * a), 8.));

            if (part > 0.5) {                               // 90 tentacles on the rim
                l = u * u * 4;
                k = 1;
                a = floor(v * 90) * 0.07;
                color.rgb = float3(0.1, 0.2, 0.4) * exp(-l * 0.6);
            }
            if (part > 0.8) {                               // 4 red arms in the middle
                k = 0.1;
                l = u * 3 + 0.5;
                a = floor(v * 4) * 1.57;
                color.rgb = float3(0.6, 0.15, 0.2) * sin(u * 3);
            }

            r = sin(k * 1.75) * (1 + 0.12 * sin(T - k * 2.6) * k * k)               // the bell pumps
                              * (1 + 0.035 * pow(k, 6.) * cos(16 * a));             // and has 16 lobes
            q = float3(dir(a) * r, cos(k * 1.75) * 0.8 + 0.1 * sin(T - 1.) * k * k).xzy;
            if (part < 0.2) q *= 0.8;                       // a second bell inside

            if (l > 0) {                                    // what hangs below follows the water
                q.y -= l;
                if (part > 0.8) q.xz += dir(a + l * 0.6 + 1.57) * (w - 0.5) * sin(u * 3);
                d = waves(q, 5, 1.3, 1, T * 0.7);
                q += (d.xyz - q) * l * 0.3;
            }

            q.xy = rot(0.35 + sin(fish * 3.) * 0.3) * q.xy;                         // lean, rise, spread out
            q.y += T * 0.04;
            if (fish) q += (float3(random(g), random(g), fish * 0.13) - float3(0.5, 0.5, -0.2)) * float3(12, 6, 9);
            pitch = -0.2;


        // ---- Tree ----------------------------------------------------------------------------
        // 15000 branches, numbered like a family tree: 1 is the trunk, 2 and 3 are its children, 4 to 7
        // their children... The particle starts on a single branch; exp2() gives every generation the same
        // number of particles, from the trunk to the thinnest twigs. Then the loop goes down from child to
        // parent, and adds one fork each time, until it arrives at the trunk.

        } else if (scene < 7) {
            uint g = exp2(14 * (part > 0.45 ? 0.46 + part * 0.54 : part * 2.2)),    // number of the branch
                 i = v * 50;                                                        // one of the 50 fibers of the bark

            a = random(i) * TAU + x * 0.1;
            a += w * 6 * (random(i) - 0.3);                                         // the fibers twist
            q = float3(dir(a) * (0.06 - 0.012 * w), w * 0.45).xzy;
            q.x += 0.05 * sin(w * 3.14);
            color.rgb = float3(1, 0.6, 0.3) * (1.2 + cos(a));

            if (part > 0.45) {                              // purple flowers hang from the twigs
                i = g * 7919;
                l = -log(random(i)) * 0.5 * x;
                q = float3(0, 0.45 * random(i), 0);
                color.rgb = float3(0.5, 0.2, 0.7) * exp(-2 * l) + 4 * float3(1, 0.6, 0.8) * step(0.985, x);
            }

            for (k = 1; g > 1; g /= 2) {
                k *= 0.93;
                q.xy = rot((g % 2 - 0.5) * (1.2 + 0.7 * sin(g * 9.))) * q.xy * 0.8;     // left or right, and smaller
                q.xz = rot(g / 2 * 2.4 + T * 0.01) * q.xz;                              // turn around the parent
                q.y += 0.45;                                                            // go to its end
            }

            color *= 0.5 * (part > 0.45 ? 1 : k);
            q.xz *= 2.2;
            q.y -= l;
            q.xz += 0.05 * l * sin(T + q.y * 2 + q.zx * 3);                         // wind in the flowers
            q.y -= 1.2;

            if (fract(x * 50) > 0.6) {                      // reflection in the lake
                q.y = -2.4 - q.y;
                q.x += 0.012 * sin(q.y * 40 + T * 2) * (-0.72 - q.y);
                color *= 0.5;
            }
            yaw += 0.55;
            pitch = 0.1;
            camera = float3(0, 0.5, 8 - T * 0.1);


        // ---- Eye -----------------------------------------------------------------------------

        } else {
            d = waves(float3(dir(a), u * 0.3), 14, 1.6, 1, 0);
            // Only the part of the push that goes around the pupil: it makes the fibers of the iris.
            a += dot(d.yx, dir(a) * float2(1, -1));
            r = u + (d.z - u * 0.3) * 1.8 * u * (1 - u);
            k = mix(0.33, 1., r);                                                   // from the pupil to the rim
            color.rgb = mix(float3(1, 0.5, 0.12), float3(0.08, 0.45, 0.7), smoothstep(0.1, 0.5, r + d.w * 2))
                      * (1.2 - r * 0.8) * exp(d.w * 6) * smoothstep(1.02, 0.8, r) * 0.5;

            if (part > 0.65) {                              // the white of the eye
                k = 1 + u * 2;
                color.rgb = float3(0.5, 0.55, 0.7) * 0.6 * smoothstep(1., 1.25, k) * exp(-k * 0.5);
            }
            q = float3(dir(a) * k, 0.05 * k * k - d.w * 0.5);

            // the eyelids open, and blink once
            k = (0.9 - q.x * q.x * 0.14) * smoothstep(-2., 1., T) * smoothstep(0., 0.2, abs(T - 4));

            if (abs(q.y) > k) {                             // behind a lid: be an eyelash
                q.x = floor(q.x * 70) / 70;
                uint g = (q.x + 9) * 70;
                l = q.y > 0 ? w : w * 0.5;                                          // the lower ones are shorter
                q.y = (k + l * (1 - w * 0.4) * (0.3 + 0.3 * random(g))) * sign(q.y);
                q.x += (q.x * 0.35 + 0.2 * random(g) - 0.1) * l + 0.012 * (1 - w) * (x - 0.5);
                q.z -= w * 0.4;
                color.rgb = float3(1, 0.6, 0.35) * 0.4 * (1 - w * 0.7);
            }
            yaw = 0.3 * sin(T * 0.2);
            pitch = 0;
        }

        if (scene > 6) {                                    // the camera dives into the pupil
            camera.z = 0.45 + 3.2 / (1 + exp(T - 6.5));
            color *= 13 / camera.z / camera.z;
        }
    }

    q.xz = rot(yaw) * q.xz;
    q.yz = rot(pitch) * q.yz;

    // Dividing by the distance moves nothing on the screen, because only x / z and y / z count there. But it
    // puts the middle of the scene at depth 1, where the picture is sharp.
    return (q + camera) / camera.z;
}


// ----------------------------------------------------------------------------------------------
//  The kernel. The GPU runs it once per pixel (7.5 million times) for every frame.
//
//  While the clock is still at 0 it computes the music. After that, each run does two things:
//      1. it shows one pixel, made of the light that the particles left there in the last frame
//      2. it throws 6 new particles, that is 45 million per frame
//
//  The kernel must be called "m". The GPU works in groups of 8 x 109 runs, and the number 109 in
//  the memory is also the letter m: this is where its name comes from (see the data block, part 6).
// ----------------------------------------------------------------------------------------------

kernel void m(texture2d<float, access::write> screen, device float4 *memory, uint2 pixel [[thread_position_in_grid]]) {
    float time = memory[2].x,                               // seconds of sound played so far ("clock" in part 3)
          T = (time - 2.45) / 7.35;                         // the same in pages of text
    int   frame = time * 999,                               // not a counter: a new number for each frame
          index = pixel.x + pixel.y * WIDTH,
          j;
    uint  r;                                                // the seed for random()


    // ---- The music ---------------------------------------------------------------------------
    // Each run computes one stereo sample. 32768 samples = 1 beat = 0.61 s (98 beats per minute).
    // The first frame writes the dry sound. The clock still says 0 in the second frame, because the
    // sound is only starting then: this frame adds the reverb.

    if (time == 0) {
        auto sound = (device float2 *)memory + SAMPLES;

        for (; index < 7e6; index += PIXELS) {              // in fact an "if" that we can leave with "continue"
            float2 o = 0;                                   // left, right
            float  s = index / 1048576.,                    // time; 1 unit = 32 beats = 19.6 s
                   beat = (index & 32767) / 56e3,           // time since the last beat, roughly in seconds
                   e, a;
            int    voice, k;
            r = index;

            // Reverb: 3000 random echoes, up to 4.7 s late, each one with its own balance of left and right.
            // (They start with 5 because the seed of random() must not be 0.)
            if (sound[index + DRY].x != 0) {
                for (r = k = 5; k < 3000; k++) {
                    a = (k + random(r)) * 84;
                    o += sound[max(0, index - int(a)) + DRY] * dir(random(r) * TAU) * exp(-a / 4e4);
                }
                sound[index] = tanh(sound[index + DRY] * 1.2 + o * 0.05);
                continue;
            }

            // Voice 0 plays 16 notes per bar. Voice 1 plays the first 8 of them, twice as slowly and one
            // octave lower, voice 2 the first 4... and voice 4, the bass, only one. Voice 5 is the melody.
            // We hear the current note of each voice (k = 0) and the 15 notes before it, fading away.
            for (voice = 0; voice < 6; voice++)
                for (k = 0; k < 16; k++) {
                    int   L = voice < 5 ? 13 + voice : 17,                  // a note lasts 2^L samples
                          note = (index >> L) - k;
                    float age = (index - (note << L)) / exp2(float(L));
                    if (note < 0) break;

                    // four chords, 8 beats each, then the notes: characters used as numbers
                    int degree = "796:"[note << L >> 18 & 3]
                               + (voice < 5 ? "0478984704BA9847"[note & 15 >> voice] + 7 * (7 - voice)
                                            : "49497;78"[note & 7] + 42) - 96;

                    // The integer division by 7 turns the degrees into a Dorian scale. f is the pitch:
                    // index * f overflows on purpose, because 2^32 is one full wave (6.8e8 = 2^32 / 2 pi).
                    // So 131821 is 1.64 Hz.
                    float  f = exp2(((degree * 12 + 3) / 7) / 12.) * 131821;
                    float2 y = 0;

                    // 27 harmonics. The pitch wavers a little, and not in the same way on the left and on
                    // the right. The high ones fade faster, and are a little weaker when the piece starts.
                    for (e = 1; e < 28; e++)
                        y += sin(int(index * uint(e * f)) / 6.8e8
                                 + e * sin(age * float2(0.7, 0.9) * exp2(voice * 0.5) + note * float2(1, 3)))
                           * exp(-e * f * (2 + age * 6 + 20 * exp(-s * 1.5)) / 3e9 - e * 0.03) / e;

                    // The note starts and fades away. The voices enter one by one. Each note is a little
                    // more to the left or to the right.
                    o += y * min(1., age * exp2(5. - voice)) * exp(-age * 0.5) * 0.13
                       * smoothstep(0., 1., s - (voice < 5 ? (4 - voice) * 0.55 - 0.3 : 2.5))
                       * (1 + 0.5 * sin(note + voice + float2(0, 2)));
                }

            // drums, from 0:54 to 1:38, and one hit for the big bang
            if (abs(s - 3.875) < 1.125 || abs(s - 0.51) < 0.01) {
                a = (index + 32768 & 65535) / 56e3;                         // time since the last hit of the snare drum
                o *= 1 - exp(-beat * 7) * 0.85;                             // the bass drum pushes the music away

                // Bass drum: a tone that falls from 265 to 46 Hz, on every beat. Hi-hat: noise, 4 times per
                // beat, the third time longer. Snare drum: noise and a tone, on every second beat.
                o += 0.62 * sin(300 * beat + 45 * (1 - exp(-beat * 32))) * exp(-beat * 5.5)
                   + (random(r) - random(r)) * exp(-(index & 8191) / ((index >> 13 & 3) == 2 ? 28e2 : 7e2)) * 0.1
                   + (random(r) - 0.5 + sin(1200 * a)) * exp(-a * 20) * 0.2;
            }

            // wind at each change of scene
            o += (random(r) - random(r)) * exp(-abs(fract(s / 0.75 - 0.1667) - 0.5) * 25) * (s < 0.9 ? 0.7 : 0.14);

            sound[index] = sound[index + DRY] = o * smoothstep(6.5, 5.6, s);
        }
        return;
    }


    // ---- The light of the last frame ---------------------------------------------------------
    memory += IMAGE;
    r = index + frame * 77777;

    // 40% of the last frame and 60% of the older ones: less noise, and a little motion blur
    float4 c = memory[index + HISTORY] = mix(memory[index + HISTORY], memory[index], 0.4),
           glow = 0;
    memory[index] = 0;

    // The glow: each pixel takes the average of 4 random neighbors, plus 6% of its own light. In a
    // fraction of a second that becomes a wide and smooth halo.
    for (j = 0; j < 4; j++) {
        float2 d = dir(random(r) * TAU) * random(r) * 60;
        glow += memory[index + int(d.x) + int(d.y) * WIDTH + GLOW] / 4;
    }
    memory[index + GLOW] = mix(glow, c, 0.06);
    c = mix(c, glow, 0.1 + (abs(T - 10) < 3) * 0.2 * exp(-5 * fract(T * 12)));      // it beats with the drums


    // ---- Six new particles -------------------------------------------------------------------
    for (int k = 0; k < 6; k++) {

        // Five particles out of six change in every frame. The sixth one stays the same: it does not
        // flicker, so it can be a bright star. (Above the ocean, and from the eye to the end, all six change.)
        int  fresh = (k + index) % 6 || T > 13 || abs(T - 7.8) < 0.9;
        uint seed = (index + (k << 23) + fresh * frame * 99999999) * 747796405;
        r = seed;

        // Which scene? A scene lasts 2 units of T. At its end the particles fly to their place in
        // the next scene, those with a small "part" first. The variable morph has three jobs, one after
        // the other: a random number; the scene with its fraction (3.5 = the middle of scene 3); how far
        // the particle has flown to the next scene (0 to 1).
        float4 color, next;
        float  morph = random(r),
               part = (k + fract(morph * 999)) / 6;
        morph = T / 2 + 0.5 + (1 - part) * 0.2;
        int    scene = morph;
        morph = smoothstep(0.95, 1., fract(morph));

        r *= 9;                                             // otherwise we get the same random numbers as particle()
        float  light = fresh ? 0.6 : 0.4 + 0.05 / (random(r) + 2e-5),
               moment = T + random(r) * 0.003;                                      // motion blur
        float3 q = particle(scene, moment, seed, part, color, memory);
        if (morph > 0) {
            q = mix(q, particle(scene + 1, moment, seed, part, next, memory), morph);
            color = mix(color, next, morph);
        }

        // Through a lens: what is not at depth 1 gets blurred. Then add the light to one pixel. There is
        // no depth test: nothing hides anything. The runs do not wait for each other, so a few particles
        // get lost, but nobody sees that.
        r += frame * 77777;
        color.rgb *= light;
        if (q.z > 0.02) {
            float2 lens = dir(random(r) * TAU) * sqrt(random(r)) * 0.0035;
            float2 u = ((q.xy + lens) / q.z - lens) * float2(1, -1) * ZOOM + float2(CENTER_X, CENTER_Y)
                     + dir(random(r) * TAU) * random(r) * 0.8;
            // One test for x and y: it keeps a square of 3456 x 3456 pixels. What falls below the
            // screen lands in unused memory, just in front of HISTORY.
            if (all(abs(u - CENTER_X) < CENTER_X)) memory[int(u.x) + int(u.y) * WIDTH] += color / 6;
        }
    }


    // ---- Show the pixel ----------------------------------------------------------------------
    // The dust takes blue away first, like real dust. A little contrast. Then a film curve; the
    // screen of the MacBook Pro really shows the values above 1 (HDR).
    float3 V = c.rgb * exp(-c.w * float3(0.6, 1, 1.5));
    V *= V / (V + 0.05);
    screen.write(float4((1 - exp(-V) + V * 0.12) * saturate(min(time, 128 - time) / 4), 1), pixel);
}
'''


# ================================================================================================
#  3.  THE MESSAGES
#
#  A program for macOS mostly sends messages to objects: [receiver selector:argument]. The selector
#  says, by name, which method to call. In machine code each message would cost 20 bytes or more,
#  plus this name. Here the whole program is a list, and the interpreter of part 4 sends the messages
#  one by one. The list, the results and the shader are together in the "data block" (see part 6).
#  An entry of the list takes 5 bytes, plus the name of the class if the receiver is a class:
#
#       1 byte      argument: address in the data block / 8
#                       odd     the address itself is the argument. Below it is written &name. This is
#                               not the result "name", but something that part 6 puts into the data
#                               block: &shader, &futura, &wave, &m (the letter m) or &memory
#                       even    the argument is the value stored there: the result of another message,
#                               or the number 115, which is stored at address 0
#       3 bytes     hash of the selector: the upper 24 bits of its CRC-32
#       1 byte      receiver: address / 8 of an earlier result, or the first letter of a class name
#
#  The names of the selectors are not in the file. They are all in the memory of every program, in the
#  table of selectors of macOS: the interpreter reads the table until it finds a name with the same
#  hash. The 24-bit hashes hit the right names in macOS 26.5. For another version of macOS, build the
#  demo again: the script looks for a CRC seed that gives no collision.
#
#  Columns:  result  =  receiver  selector  argument  two float arguments     ( - : no argument )
#
#  The colons belong to the name of a selector: one for each argument. The list contains only the first
#  argument, and the floats. The interpreter sets the others: the second one is 1 GB if the first one is
#  written &name (it is the "length" of a block of memory), otherwise 0, and all the rest is 0.
# ================================================================================================

MESSAGES = '''
    # Draw the shader, with the texts at its end: this makes the picture of the texts.
    source   = NSString       stringWithUTF8String:             &shader
    image    = NSImage        new
               image          setSize:                          -  2432 2432    # points of 2 x 2 pixels
               image          lockFocus
    futura   = NSString       stringWithUTF8String:             &futura
    font     = NSFont         fontWithName:size:                futura  50
    text     = NSTextStorage  alloc
               text           initWithString:                   source
               text           setFont:                          font
               text           drawAtPoint:                                      # the last line is at the bottom
               image          unlockFocus
    tiff     = image          TIFFRepresentation

    # Copy its pixels to the memory of the GPU. Part 4 has already stored the address in "pointer".
    pointer  = tiff           getBytes:                         pointer

    # Compile the shader.
    layer    = CAMetalLayer   new
    gpu      = layer          preferredDevice
    queue    = gpu            newCommandQueue
    memory   = gpu            newBufferWithBytesNoCopy:length:options:deallocator:   &memory
    library  = gpu            newLibraryWithSource:options:error:    source
    main     = NSString       stringWithUTF8String:             &m
    function = library        newFunctionWithName:              main
    pipeline = gpu            newComputePipelineStateWithFunction:error:    function

    # Cover the screen. The CATransaction at the end makes it visible: in other programs the event loop
    # does that, but we have none.
               layer          setDevice:                        gpu
               layer          setPixelFormat:                   115             # RGBA16Float
               layer          setWantsExtendedDynamicRangeContent:    115       # not 0, so yes: HDR
               layer          setFramebufferOnly:               clock           # still 0 at this moment: no
               layer          setDrawableSize:                  -  3456 2170    # WIDTH and HEIGHT, see part 2
    view     = NSView         new
               view           setLayer:                         layer
    screen   = NSScreen       mainScreen
               view           enterFullScreenMode:withOptions:  screen
               CATransaction  commit

    # The sound is a WAV file in memory; the GPU will fill it.
    sound    = NSData         dataWithBytesNoCopy:length:       &wave
    player   = NSSound        alloc
               player         initWithData:                     sound

    # For each frame we make a list of orders for the GPU ("commands"). The encoder writes into it: use
    # this kernel, this memory, this picture. The "drawable" is the next picture for the screen.
    # "dispatch..." runs the kernel once per pixel. How many pixels, and in groups of what size? These
    # numbers are at the start of the memory (see the data block in part 6).
  loop:
    commands = queue          commandBuffer
    drawable = layer          nextDrawable
    encoder  = commands       computeCommandEncoder
               encoder        setComputePipelineState:          pipeline
               encoder        setBuffer:offset:atIndex:         memory
    texture  = drawable       texture
               encoder        setTexture:atIndex:               texture
               encoder        dispatchThreadsWithIndirectBuffer:indirectBufferOffset:    memory
               encoder        endEncoding
               commands       commit
               queue          finish                                            # wait for the GPU
               drawable       present
               player         play                                              # only the first time makes a difference
    mouse    = NSEvent        pressedMouseButtons
    clock    = player         currentTime                                       # the sound is our clock
'''


# ================================================================================================
#  4.  THE EXECUTABLE
#
#  1160 bytes of assembly language. The linker would make a file of more than 16000 bytes, so we write
#  everything by hand:
#
#       508 bytes    the headers, and the names of four functions of macOS
#       364 bytes    the decompressor
#       224 bytes    the interpreter
#        64 bytes    the signature
#
#  In assembly language each line is one small step. What you need to know to read it:
#
#       x0 .. x30           the registers: variables of 64 bits inside the processor
#       w0 .. w30           their lower 32 bits; xzr and wzr are always 0
#       s0 .. s31           registers for 32-bit floats; d0 .. d31 are the same ones with 64 bits
#       add x1, x2, x3      x1 = x2 + x3: the result comes first
#       ldr w1, [x2, #8]    read the memory at the address x2 + 8; "str" writes
#       [x0], #1            use the address x0, then add 1 to x0; [x0, #-4]! first subtracts 4
#       b, blr              jump; call a function
#       cbz, tbz            jump if a register, or one bit of it, is 0; cbnz, tbnz: if it is not 0
#       cmp, subs           compare two numbers ("subs" also subtracts them). The result can be:
#                           ne not equal, lo lower, ls lower or same, hi higher, hs higher or same
#       b.hi                jump if the result was "hi"
#       csel a, b, c, hi    a = b if the result was "hi", else a = c
#       bfi a, b, #3, #26   overwrite 26 bits of a, from bit 3 on, with the lowest 26 bits of b
#       lsl, lsr            shift to the left, right; the distance in a w register counts modulo 32
#       add a, b, c, lsl #8 a = b + (c << 8): the last register is shifted first
#       ldp, stp            read, write two registers at once; ldrb, strb: a single byte
#       fmadd a, b, c, d    a = b * c + d; fmsub: a = d - b * c
#       crc32cx a, b, c     a = the checksum b, continued with the 8 bytes of c; crc32cb: with one byte
#       adr, adrp           an address, counted from here; adrp: rounded down to a multiple of 4 KB
#       1f, 1b              the next label "1:", the previous label "1:"
#       GAP, SEED, LIST...  numbers that the build script (part 6) writes in front of this code. GAP is
#                           the size of our memory; LIST, FIRST, MOUSE... are positions in the data block
#
#  The shell line puts two things one after the other in the file /tmp/Genesis: these 1160 bytes, and
#  then the complete demo (4096 bytes). macOS maps the file into memory, so the compressed data is
#  simply there, just behind our code.
#
#  Memory, from the register x19 on (1.6 GB of zeros, given by the first load command):
#
#       x19 + 0             the addresses of the four imported functions
#       x19 + 0x2000        decompressor: hashes of the words in front of the open parentheses
#       x19 + 0x3ff8        x20: the data block (see part 6)
#       x19 + 0x4000        the memory that we share with the GPU, 1 GB
#       x19 + 0x10000000    decompressor: weights, 1 MB for each kind of character: the kind replaces the
#                           bits 20 to 27 of the address (later the picture of the texts is stored here)
#       x19 + 0x40000000    decompressor: slots, 512 MB (this address is rounded down to a multiple of 512 MB)
# ================================================================================================

EXECUTABLE = r'''
// -----------------------------------------------------------------------------------------------
//  The headers of a Mach-O file
// -----------------------------------------------------------------------------------------------

base:   .long   0xfeedfacf                      // "this is a 64-bit Mach-O file"
        .long   0x0100000c, 0                   // processor: arm64
        .long   2                               // type: executable
        .long   8                               // number of load commands
        .long   imports - commands              // and their size
        .long   0x00200085                      // flags: may be loaded anywhere, uses the dynamic linker
        .long   0

commands:

        // Each load command tells macOS one thing about the program. It starts with its type (the name
        // is in the comment) and its size in bytes. In 2 and 4, the third number says where the path
        // begins. A "segment" is a piece of memory: a name of 16 bytes, an address, a size, the part of
        // the file that goes there, and what the program may do there: 1 = read, 2 = write, 4 = execute
        // (first what can ever be allowed, then what is allowed at the start).

        // 1. Our memory: a segment that is not in the file is filled with zeros.
        //    The dynamic linker insists on a segment with this name.

        .long   0x19, 72                        // LC_SEGMENT_64
        .asciz  "__LINKEDIT\0\0\0\0\0"
        .quad   1 << 32, GAP                    // address, size
        .quad   0, 0                            // position and size in the file
        .long   7, 3                            // read and write
        .long   0, 0

        // 2. One library, which loads all the others: windows, graphics, sound.
        //    Its path starts early and covers the version numbers; nobody checks them.

        .long   0x0c, 64, 12                    // LC_LOAD_DYLIB
        .asciz  "/System/Library/Frameworks/Cocoa.framework/Cocoa"
        .space  3

        // 3. The first 4 GB must be forbidden: that catches null pointers.

        .long   0x19, 72                        // LC_SEGMENT_64
        .asciz  "__PAGEZERO\0\0\0\0\0"
        .quad   0, 1 << 32                      // address, size
        .quad   0, 0
        .long   0, 0, 0, 0

        // 4. The dynamic linker

        .long   0x0e, 28, 12                    // LC_LOAD_DYLINKER
        .asciz  "/usr/lib/dyld"
        .space  2

        // 5. Where the program starts

        .long   0x80000028, 24                  // LC_MAIN
        .quad   entry - base, 0

        // 6. Where the signature is

        .long   0x1d, 16                        // LC_CODE_SIGNATURE
        .long   signature - base, 0x1000

        // 7. This file, just above our memory. It is longer than our 1160 + 4096 bytes: it was a copy
        //    of /bin/sh, and we have only overwritten its beginning (see the shell line in part 6).

        .long   0x19, 72                        // LC_SEGMENT_64
        .asciz  "__TEXT\0\0\0\0\0\0\0\0\0"
        .quad   (1 << 32) + GAP, 0x10000        // address, size
        .quad   0, 0x3f00                       // position and size in the file
        .long   5, 5                            // read and execute
        .long   0, 0

        // 8. Where the list of imports is. The dynamic linker counts from the
        //    address of the segment __LINKEDIT, so we have to add GAP.

        .long   0x22, 48                        // LC_DYLD_INFO
        .long   0, 0
        .long   imports - base + GAP, 0x100
        .long   0, 0, 0, 0, 0, 0


// -----------------------------------------------------------------------------------------------
//  Four functions of macOS. The dynamic linker reads this list (0x40: a name follows, 0x90: write its
//  address). The list does not say where, so the linker writes at the start of the first segment: this
//  is why our memory comes first in the load commands.
// -----------------------------------------------------------------------------------------------

imports:
        .byte   0x3e                            // look for them in all the libraries
        .byte   0x40
        .asciz  "_objc_msgSend"                 // [x19]        send a message
        .byte   0x90, 0x40
        .asciz  "_sel_getUid"                   // [x19, #8]    name -> selector
        .byte   0x90, 0x40
        .asciz  "_objc_getClass"                // [x19, #16]   name -> class
        .byte   0x90, 0x40
        .asciz  "_CGWarpMouseCursorPosition"    // [x19, #24]   move the mouse cursor
        .byte   0x90, 0                         // the end


// -----------------------------------------------------------------------------------------------
//  The decompressor
//
//  It is a small neural network that learns while it reads. The data comes out bit by bit. Before
//  each bit, 88 observers say what they expect. Each one looks at a different detail of what came
//  before: the last byte, the last two bytes, the word in front of the parenthesis and the last
//  byte... It turns this detail, and the bits of the current byte that we already know, into the
//  address of a slot. The slot remembers what happened before in the same situation.
//
//      vote            how much this slot expects a 1 (positive) or a 0 (negative)
//      squares         the sum of its squared errors: the larger it is, the less the vote changes
//      weight          how much we can trust this observer at this place in the byte
//      z               the sum of all the votes, each one multiplied by its weight
//      p = 1/(1+2^-4z) the probability that the next bit is a 1
//
//  The compressed data is one very long number, and a "range coder" reads it. For each bit it cuts
//  the current range into two parts, in proportion to the probabilities of a 1 and of a 0. The part
//  that contains our number tells us the bit, and becomes the next range. A bit that we expected
//  takes only a little from the range, so it costs almost nothing in the file.
//
//  As soon as the bit is known, the votes and the weights are corrected, so the next prediction is
//  better. The compressor (part 5) makes the same calculation, down to the last digit. This family
//  of methods is called context mixing; Crinkler, the famous tool for 4k demos on Windows, belongs to
//  it too.
//
//  The observers look at a row of bytes that starts at x21. The first ten are the last bytes of the
//  output. The next ones have not been written yet, and we use them to store some clues in advance:
//
//       0 ..  9    the last 10 bytes of the output
//      10 .. 12    the kind of the last three characters: small letter, capital letter, digit, or the
//                  character itself. Everything above 0x40 is a letter here, also [ ] ^ _ { | }
//      13 .. 14    how many parentheses were open: before the last character, now
//      15 .. 16    the last two characters
//      17 .. 18    the word in front of the open parenthesis (8 bits of its hash): before, now
//           19     the kind of the last character
//           20     the current word, as it was before the last character (8 bits of its hash)
//      21 .. 24    the current word, now (32 bits); the byte behind it is always 0
//
//  An observer sees 1 to 4 of these bytes, side by side. When the position moves on by one byte, the
//  clues are one place further to the left: that is why the older ones are there for free.
//
//  The registers:
//
//      x0    end of the compressed data that is left: we read it backwards
//      x1    range coder: the number that we decode
//      x3    range coder: the current range
//      x15   weights of the observers; there is one set for each kind of the last character
//      x17   address of a slot: vote, sum of the squared errors
//      x20   the data block, where the output goes
//      x21   the row of bytes that the observers look at
//      x22   stack: a hash for each open parenthesis
//      w24   hash of the current word
//      w5    the bits of the current byte, with a 1 in front
//      s8    the error of the last prediction / 8; 0 while we are predicting
//      s18   1/8, the learning rate
// -----------------------------------------------------------------------------------------------

.set    OUT, 10                                 // distance between x21 and the next output byte

        .p2align 2
        // x19 is the start of our memory, GAP bytes below this file. "add" does not accept numbers like
        // these, but "orr" does, and here it adds too: the bits that it sets are always 0 in x19, because
        // macOS loads the program at 4 GB plus a random distance, which is a multiple of 16 KB and less
        // than 256 MB. Why 0x3ff8? The memory of the GPU begins at x20 + 8, and Metal wants a multiple of
        // 16 KB there.

entry:  adrp    x19, #-GAP
        orr     x15, x19, #0x10000000
        orr     x17, x19, #0x40000000
        orr     x20, x19, #0x3ff8
        adr     x0, end + 4096                  // the end of the demo, just behind its last byte
        mov     x1, #0
        mov     x3, #1
        sub     x21, x20, #OUT
        add     x22, x19, #0x2000
        mov     w24, #0
        fmov    s18, #0.125

next_byte:
        mov     w5, #1

next_bit:
        movi    d8, #0

        // This part runs twice for each bit: first it predicts the bit (s8 = 0),
        // then it learns from the error (s8 = error / 8).

twice:  lsr     x9, x3, #32                     // is the range too small? read 4 more bytes
        cbnz    x9, 1f
        lsl     x3, x3, #32
        ldr     w9, [x0, #-4]!
        orr     x1, x9, x1, lsl #32

1:      fmov    s0, #31.0                       // 31 + z; z, the sum of the votes, starts at 0
        mov     w11, #OBSERVERS

observer:
        lsr     w12, w11, #5                    // w11 = 704, 696 ... 8. Take the 4 bytes at w11 / 32
        ldr     w12, [x21, x12]                 // in the row, and drop the first 0 to 3 of them
        lsr     w12, w12, w11
        add     w13, w5, w11, lsl #8            // number of the observer, and the bits of this byte
        bfi     x13, x12, #32, #32
        crc32cx w12, wzr, x13                   // all that together makes the address of a slot
        bfi     x17, x12, #3, #26
        ldp     s1, s2, [x17]                   // vote, sum of the squared errors
        ldr     s3, [x15, w13, uxtw #2]         // weight - 1/8 (so empty memory means a weight of 1/8)

        fadd    s5, s3, s18                     // predict
        fmadd   s0, s1, s5, s0                  //      z += vote * weight

        fmadd   s3, s8, s1, s3                  // learn: "error" is s8, and 0 changes nothing
        str     s3, [x15, w13, uxtw #2]         //      weight += error * vote
        fmadd   s2, s8, s8, s2                  //      squares += error * error
        fsqrt   s4, s2                          //      vote += error * weight / (1/64 + sqrt(squares))
        fmadd   s4, s18, s18, s4
        fdiv    s4, s8, s4
        fmadd   s1, s4, s5, s1
        stp     s1, s2, [x17]

        subs    w11, w11, #8
        b.ne    observer

        fcmp    s8, #0.0
        b.ne    learned

        // From the sum z to the probability of a 1. The bits of a float are almost the logarithm
        // of its value: the integer (31 + z) * 2^25, read as a float, is about 2^(4z) / 8.

        fcvtzs  s0, s0, #25
        fadd    s1, s0, s18
        fdiv    s1, s0, s1                      // p = 2^(4z) / (2^(4z) + 1)
        fcvtzu  x9, s1, #64                     // p * 2^64, as an integer

        umulh   x9, x3, x9                      // the upper 64 bits of the product: range * p. This cuts
        sub     x10, x3, x9                     // the range into two parts: 1 below, 0 above
        subs    x12, x1, x9                     // in which part is our number?
        csel    x1, x12, x1, hs
        csel    x3, x10, x9, hs
        fcsel   s8, s18, s8, lo
        fmsub   s8, s1, s18, s8                 // error / 8 = (bit - p) / 8
        b       twice

learned:
        adc     w5, w5, w5                      // append the bit: the carry says if the error was positive
        tbz     w5, #8, next_bit

        // A new byte is complete. Write it, then store the clues for the next one.

        add     x21, x21, #1
        strb    w5, [x21, #OUT-1]

        str     w24, [x22, #4]                  // the word, in case a parenthesis opens now
        crc32cb w24, w24, w5                    // letters, and [ ] ^ _ { | } too: add it to the hash of the word
        cmp     w5, #0x140
        csel    w24, w24, wzr, hi               // other characters: the word is over
        stur    w24, [x21, #21]

        sub     w9, w5, #0x128                  // "(" goes up in the stack, ")" goes down
        cmp     w9, #1
        b.hi    1f
        add     x22, x22, #4
        sub     x22, x22, x9, lsl #3
1:      ldr     w9, [x22]
        strb    w9, [x21, #18]                  // the word in front of the parenthesis
        strb    w22, [x21, #14]                 // how many are open (times 4)
        strb    w5, [x21, #16]                  // the last character

        and     w9, w5, #0xff                   // its kind:
        cmp     w9, #0x40
        b.ls    2f
        mov     w9, #3                          //      3   capital letter, or [ ] ^ _
        tbz     w5, #5, 3f
        mov     w9, #2                          //      2   small letter, or { | }
        b       3f
2:      sub     w10, w9, #0x30
        cmp     w10, #10
        b.hs    3f                              //      other characters stay what they are
        mov     w9, #1                          //      1   digit
3:      strb    w9, [x21, #12]
        strb    w9, [x21, #19]
        bfi     x15, x9, #20, #8                // take the weights for this kind

        sub     x9, x21, x20                    // go on until all the bytes are there
        mov     w10, #DATA_SIZE - OUT
        cmp     w9, w10
        b.ne    next_byte


// -----------------------------------------------------------------------------------------------
//  The interpreter
//
//  A function of macOS takes its arguments from x0, x1, x2... and floating point numbers from d0, d1...
//  The result is in x0 or d0. The function may change x0 to x17, but not x19 to x29: there we keep our
//  own variables. objc_msgSend wants the receiver in x0, the selector in x1, and the arguments of the
//  message from x2 on.
//
//  The list does not tell the types of the arguments. Every message simply gets all of them: integers
//  and addresses in x2 to x5, floating point numbers in d0 and d1. A method looks only at the
//  registers that it needs. Both possible results, x0 and d0, are stored.
//
//  Each message of the list owns 32 bytes in the data block. The last message, the clock, has the lowest
//  address, x20 + 32, so we go down by 32 from one message to the next:
//
//      +0    its result
//      +8    its result, if it is a floating point number
//      +16   the selector, once we have found it
//      +24   two floating point arguments (32 bits each)
//
//      x22   the 32 bytes of the current message
//      x23   next byte of the list
//      w24   hash and argument of the current message
//      x26   objc_msgSend
//      x28   sel_getUid
//      x29   objc_getClass
// -----------------------------------------------------------------------------------------------

        ldr     x8, [x19, #24]                  // hide the mouse cursor: send it far to the lower right,
        scvtf   d0, x19                         // to a point 4 billion pixels away
        fmov    d1, d0
        blr     x8

        ldp     x26, x28, [x19]
        ldr     x29, [x19, #16]
        orr     x8, x20, #1 << 28               // where the picture of the texts goes
        str     x8, [x20, #POINTER]
        add     x23, x20, #LIST
        add     x22, x20, #FIRST
        b       message

        // The end of the list: one frame is done. Is it time to leave?

again:  ldr     s0, [x20, #40]                  // the clock: bit 7 is set from 128 seconds on
        ldr     w9, [x20, #MOUSE]               // the left mouse button is bit 0
        fcvtzs  w8, s0
        orr     w8, w8, w9, lsl #7
        tbz     w8, #7, 1f
        mov     x16, #1                         // exit
        svc     #0x80
1:      add     x23, x20, #LOOP
        add     x22, x20, #FIRST_LOOP

message:
        ldr     w24, [x23], #4                  // hash and argument
        cbz     w24, again
        ldr     x1, [x22, #16]                  // do we know the selector already?
        cbnz    x1, receiver

        // All the selectors of macOS are in one long table of strings. A selector is nothing but the
        // address of its name. The very first one has a funny name, the emoji of the exploding head. We
        // ask for this one, and get the address where the table starts.

        add     x0, x20, #EMOJI
        blr     x28
search: mov     x1, x0
        mov     w8, #SEED
1:      ldrb    w10, [x0], #1                   // CRC-32 of the name, and of the 0 behind it
        crc32b  w8, w8, w10
        cbnz    w10, 1b
        eor     w8, w24, w8                     // are the upper 24 bits the same?
        lsr     w8, w8, #8
        cbnz    w8, search
        str     x1, [x22, #16]

receiver:
        ldrb    w25, [x23], #1
        ldr     x0, [x20, x25, lsl #3]          // the result of an earlier message
        tbz     w25, #1, send                   // (the letters N and C have this bit, a result never does)
        sub     x0, x23, #1                     // or a class: its name begins here
        blr     x29
1:      ldrb    w25, [x23], #1                  // skip its name
        cbnz    w25, 1b

send:   ldr     x1, [x22, #16]
        add     x2, x20, w24, uxtb #3           // first argument: an address
        ubfiz   x3, x24, #30, #1                // second argument: 1 GB if the first one is an address, else 0
        tbnz    w24, #0, 1f
        ldr     x2, [x2]                        // first argument: a value
1:      ldp     w4, w5, [x22, #24]              // the others are 0 (a message with floats does not use them)
        ldp     s0, s1, [x22, #24]              // the same 8 bytes again, as floating point numbers
        fcvt    d0, s0
        fcvt    d1, s1
        blr     x26

        fcvt    s0, d0
        str     s0, [x22, #8]
        str     x0, [x22], #-32
        b       message


// -----------------------------------------------------------------------------------------------
//  The signature
//
//  macOS runs no unsigned code, but anybody may sign, with nothing but a checksum. It covers only the
//  1096 bytes in front of the signature, not the demo behind it. These numbers are big endian.
// -----------------------------------------------------------------------------------------------

signature:
        .byte   0xfa, 0xde, 0x0c, 0x02          // "code directory"
        .byte   0, 0, 1, 0x70                   // its size, 368: in truth 64, but macOS refuses less than 112
        .long   0, 0
        .byte   0, 0, 0, 44                     // position of the checksum
        .byte   0, 0, 0, 8                      // position of a name (it is empty)
        .long   0
        .byte   0, 0, 0, 1                      // number of checksums
        .long   0                               // number of signed bytes      <- the build script writes it
        .byte   20, 1, 0, 14                    // SHA-1: 20 bytes, for each 2^14 bytes of code
        .long   0
        .space  20                              // the checksum                <- the build script writes it
end:
        .ascii  "THE END"                       // not in the demo: the build script cuts here
'''


# ================================================================================================
#  5.  THE COMPRESSOR
#
#  The same neural network as in the decompressor, in C, together with the encoder that belongs to it.
#  The calculation must give the same bits as the assembly code: therefore 32-bit floats, "fused
#  multiply-adds" in the same places (fmaf(a, b, c) is a * b + c, rounded only once), and no liberties
#  for the compiler (-ffp-contract=off).
#
#  A second command looks for the CRC seed that part 3 mentions.
# ================================================================================================

TOOL = r'''
#include <arm_acle.h>
#include <malloc/malloc.h>
#include <math.h>
#include <objc/runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t           u8;
typedef uint32_t          u32;
typedef uint64_t          u64;
typedef unsigned __int128 u128;

#define OUT 10                                          // the same numbers as in the decompressor
#define K   0.125f                                      // learning rate, and first weight of each observer

typedef struct { float vote, squares; } Slot;

static Slot  *slots;                                    // 2^26 of them
static float *weights;                                  // [kind of the last character] [observer] [bits of the byte]
static u8     memory[1 << 20], *row = memory + 64;      // what the observers look at
static u32    word;                                     // hash of the current word
static u32    stack[1 << 16], *top = stack + 2048;      // one hash for each open parenthesis
static int    kind;                                     // of the last character

static int    count;                                    // number of observers
static Slot  *slot[OBSERVERS / 8];                      // the slot of each one
static u32    address[OBSERVERS / 8];                   // and its place in the table of weights


// All the votes for the next bit. The result is the probability of a 1.

static float predict(u32 bits) {
    float z = 31;                                       // 31 + the sum of the votes
    count = 0;

    for (int i = OBSERVERS; i; i -= 8) {
        u32 seen;
        memcpy(&seen, row + (i >> 5), 4);
        seen >>= i & 31;

        address[count] = bits + (i << 8);
        slot[count] = slots + (__crc32cd(0, (u64)seen << 32 | address[count]) & 0x3ffffff);
        z = fmaf(slot[count]->vote, weights[(kind << 18) + address[count]] + K, z);
        count++;
    }

    int32_t integer = z * 0x1p25f;                      // 2^(4 sum) / 8: read an integer as a float
    float   power;
    memcpy(&power, &integer, 4);
    return power / (power + K);
}


// Corrects the votes and the weights, one after the other like the decompressor.

static void learn(float error) {
    for (int i = 0; i < count; i++) {
        Slot  *s = slot[i];
        float *weight = &weights[(kind << 18) + address[i]], before = *weight + K;
        *weight    = fmaf(error, s->vote, *weight);
        s->squares = fmaf(error, error, s->squares);
        s->vote    = fmaf(error / fmaf(K, K, sqrtf(s->squares)), before, s->vote);
    }
}


// After each byte: move on, and store the clues. The list of the places 0 to 24 of the row is in part 4,
// above the decompressor.

static void next_byte(u8 c) {
    row++;
    row[OUT - 1] = c;

    top[1] = word;
    word = c > 0x40 ? __crc32cb(word, c) : 0;
    memcpy(row + 21, &word, 4);

    if (c == '(') top++;
    if (c == ')') top--;
    row[18] = *top;
    row[14] = (top - stack) * 4;
    row[16] = c;

    kind = c > 0x40 ? (c & 0x20 ? 2 : 3) : c >= '0' && c <= '9' ? 1 : c;
    row[12] = row[19] = kind;
}


// The range coder. "low" and "range" describe an interval between 0 and 1. Each bit keeps one part of
// it, as large as the probability of this bit. In the end, any number of the interval stands for all the
// data. When "range" gets small, shift() moves the upper 32 bits of "low" to the output. They are almost
// final: only a carry, in encode(), can still add 1 to them.

static u64 low, range = 1;
static u32 output[1 << 16];
static int words;

static void shift(void) {
    if (range >> 32) return;
    output[words++] = low >> 32;
    low <<= 32;
    range <<= 32;
}

static void encode(int bit, float p) {
    u64 probability = p >= 1 ? ~0ull : (u64)(p * 0x1p64f),
        part = (u128)range * probability >> 64;
    if (bit) {
        range = part;
    } else {
        low += part;
        range -= part;
        if (low < part)                                 // overflow: carry
            for (int i = words; !++output[--i]; );
    }
}


// The command "pack": compresses the file "from", and writes the result into the file "to".

static int pack(const char *from, const char *to) {
    static u8 data[1 << 20], stream[1 << 18];
    FILE *f = fopen(from, "rb");
    int size = fread(data, 1, sizeof data, f), bytes = 0, more = 0;
    fclose(f);

    slots = calloc(1 << 26, sizeof *slots);
    weights = calloc(1 << 26, sizeof *weights);

    for (int i = 0; i < size; i++) {
        u32 bits = 1;
        for (int shifted = 7; shifted >= 0; shifted--) {
            int   bit = data[i] >> shifted & 1;
            float p = predict(bits);
            shift();
            encode(bit, p);
            shift();
            float error = fmaf(-p, K, bit ? K : 0);
            // For the decompressor an error of 0 means "still predicting": it would never leave this bit.
            if (error == 0) return 1;
            learn(error);
            bits = bits * 2 + bit;
        }
        next_byte(data[i]);
    }

    // The first two words are always 0: the decompressor does not need them.
    for (int i = 2; i < words; i++)
        for (int k = 24; k >= 0; k -= 8) stream[bytes++] = output[i] >> k;

    // Then as few bytes as possible, but enough to stay in the interval whatever comes behind them.
    u128 number;
    for (;; more++) {
        u128 unit = (u128)1 << (64 - 8 * more);
        number = (low + unit - 1) / unit * unit;
        if (number + unit <= (u128)low + range) break;
    }
    if (number >> 64)
        for (int i = bytes; !++stream[--i]; );
    for (int k = 0; k < more; k++) stream[bytes++] = number >> (56 - 8 * k);

    f = fopen(to, "wb");                                // the decompressor reads backwards
    while (bytes) fputc(stream[--bytes], f);
    return fclose(f);
}


// Looks for a CRC seed that gives each of our selectors a hash of its own. It walks through the
// table of selectors in the same way as the interpreter: the first name with the right hash wins.

static u32 hash(const char *name, u32 seed) {
    do seed = __crc32b(seed, *name); while (*name++);
    return seed >> 8;
}

static int find_seed(int n, char **names) {

    // Is there a selector that this version of macOS does not have? Then the search below would run past the
    // end of the table until it crashes. The runtime allocates memory for a name that is not in its table:
    // that is how we notice it.
    for (int i = 0; i < n; i++)
        if (malloc_size(sel_getUid(names[i]))) return fprintf(stderr, "macOS has no selector %s\n", names[i]);

    for (u32 seed = 0; seed < 65536; seed++) {
        u32  hashes[64], found[64] = {0};
        int  left = n, good = 1;
        for (int i = 0; i < n; i++) hashes[i] = hash(names[i], seed);

        for (const char *s = (const char *)sel_getUid("\xF0\x9F\xA4\xAF"); left && good; s += strlen(s) + 1) {
            u32 h = hash(s, seed);
            for (int i = 0; i < n; i++)
                if (h == hashes[i] && !found[i]) {
                    good &= !strcmp(s, names[i]);
                    found[i] = 1;
                    left--;
                }
        }
        if (good) return printf("%u\n", seed) < 0;
    }
    return 1;
}

int main(int n, char **arguments) {
    return strcmp(arguments[1], "pack") ? find_seed(n - 2, arguments + 2) : pack(arguments[2], arguments[3]);
}
'''


# ================================================================================================
#  6.  THE BUILD
#
#  Parts 1 to 5 are only text. The function build(), at the very end, turns them into the demo:
#
#       1. compile the C program of part 5, and let it look for the CRC seed
#       2. put the data together (messages, shortened shader, texts), and compress it
#       3. assemble the executable of part 4, here called the "stub", sign it, pack it with LZMA
#       4. write the shell line, the executable and the data one after the other: 4096 bytes
# ================================================================================================

SIZE      = 4096                        # "In the beginning there were 4096 bytes"
GAP       = 0x64000000                  # size of the memory of the demo; its code comes behind it
OBSERVERS = 704                         # 88 observers x 8, see the decompressor
RATE      = 53500                       # samples per second; at this speed the music lasts 128 seconds


# ------------------------------------------------------------------------------------------------
#  The minifier removes the comments and the spaces of the shader, and shortens the names. Functions
#  and macros get capital letters, from A on. The variables get small letters, the most frequent one
#  first, and capitals from H on when these run out (only in the kernel). All the functions use the
#  same few letters again and again, and that compresses well.
#
#  If you change the shader: add each new word of Metal to the list below, or it is shortened like a
#  variable. The build does not compile the shader, so it does not notice your mistakes.
# ------------------------------------------------------------------------------------------------

METAL = set('''
    using namespace metal kernel void device thread auto return if else for break continue define
    texture2d access write thread_position_in_grid
    float float2 float3 float4 float2x2 int uint uint2 uchar
    abs all cos dot exp exp2 floor fract length log max min min3 mix normalize pow reflect
    saturate sign sin smoothstep sqrt step tanh m
'''.split())

# A token is a string, a number, a name, an operator of two characters, or any other single character.
TOKEN = re.compile(r'''"[^"]*"|(?:\d+\.?\d*|\.\d+)(?:e-?\d+)?u?|\w+|\[\[|\]\]|<<|>>|\+\+|&&|\|\||[-+*/<>=!]=|\S''')


def minify(source):
    source = re.sub(r'//.*', '', source)
    source = re.sub(r'\b0\.(?=\d)', '.', source)                        # 0.5 -> .5

    # one part for each macro and each function; a part is a list of pairs (token, token before it)
    parts = [TOKEN.findall(part) for part in re.findall(r'(?m)^(?:#.*|using.*|\w[\s\S]*?^})', source)]
    parts = [list(zip(part, [''] + part)) for part in parts]

    def frequent(pairs):                                                # the names, but not .xyz after a dot
        names = [name for name, before in pairs if name[0].isalpha() and name not in METAL and before != '.']
        return [name for name, _ in collections.Counter(names).most_common()]

    # the name is the third token of a macro (# define NAME), and the second one of a function (type NAME)
    functions = {part[2 if part[0][0] == '#' else 1][0] for part in parts}
    names = [name for name in frequent(sum(parts, [])) if name in functions]
    capital = dict(zip(names, 'ABCDEFGH'))
    lines = []
    for part in parts:
        # There is no m among the new names, because the kernel is called m. And a comes last: this saves
        # a few bytes.
        names = [name for name in frequent(part) if name not in capital]
        short = dict(zip(names, 'bcdefghijklnopqrstuvwxyzHIJKLMNOPQRSTUVWXYZa'), **capital)
        text = ' '.join(token if before == '.' else short.get(token, token) for token, before in part)
        lines.append(re.sub(r'(?<!\w) | (?!\w)', '', text))
    return '\n'.join(lines)


# ------------------------------------------------------------------------------------------------
#  The data block. All the positions are relative to the register x20.
#
#       0           the number 115, for the messages that need it
#       8           here begins the memory of the GPU:
#                   the size of the picture (3456, 2170, 1) and of the thread groups (8, 109, 1);
#                   109 is the letter m, so the name of the kernel, "m", can be read at 24
#       32          32 bytes for each message, the last message first: the clock is always at 32
#       EMOJI       the name of the first selector of macOS
#       LIST        the messages
#       &futura     the name of the font
#       &wave       the header of a WAV file
#       &shader     the shader with the texts. Later the samples of the music take its place: this is
#                   where the WAV file continues.
# ------------------------------------------------------------------------------------------------

def parse(text):
    """Part 3 as a list of (result, receiver, selector, argument, numbers), and where the loop starts."""
    program, loop = [], 0
    for line in text.splitlines():
        line = line.split('#')[0]
        if 'loop:' in line:
            loop = len(program)
        elif line.strip():
            result, message = line.split(' = ') if ' = ' in line else ('', line)
            words = message.split() + ['-']
            program.append((result.strip(), *words[:3], [float(number) for number in words[3:-1]]))
    return program, loop


def odd(position):
    """The next position that is an odd number of times 8."""
    return (position + 7) // 16 * 16 + 8


def data_block(seed):
    """Everything in front of the shader, and the positions that the assembly part has to know."""
    program, loop = parse(MESSAGES)
    count = len(program)
    place = {result: 32 * (count - i) for i, (result, *_) in enumerate(program) if result}

    emoji = 32 * (count + 1)
    first = emoji + 5
    futura = odd(first + 4 + sum(5 if receiver in place else 5 + len(receiver) for _, receiver, *_ in program))
    wave = odd(futura + 7)
    shader = wave + 48
    assert shader <= 255 * 8, 'one byte is not enough for the arguments'
    address = {'-': 0, '115': 0, '&memory': 8, '&m': 24, '&futura': futura, '&wave': wave, '&shader': shader, **place}

    block = bytearray(struct.pack('<Q6I', 115, WIDTH, HEIGHT, 1, 8, ord('m'), 1)).ljust(emoji, b'\0')
    block += '\U0001F92F\0'.encode()

    for i, (_, receiver, selector, argument, numbers) in enumerate(program):
        if i == loop:
            loop_start = len(block)
        # like the instruction crc32b: zlib inverts the bits at the start and at the end, we undo that
        crc = zlib.crc32(selector.encode() + b'\0', seed ^ 0xffffffff) ^ 0xffffffff
        block += struct.pack('<I', crc & 0xffffff00 | address[argument] // 8)
        block += bytes([place[receiver] // 8]) if receiver in place else receiver.encode() + b'\0'
        struct.pack_into('<%df' % len(numbers), block, 32 * (count - i) + 24, *numbers)
    block += bytes(4)

    block = block.ljust(futura, b'\0') + b'Futura\0'
    block = block.ljust(wave, b'\0') + struct.pack(
        '<4sI4s4sIHHIIHHI4sI',
        b'RIFF', 1 << 29, b'WAVE',
        b'fmt ', 20, 3, 2, RATE, 0, 0, 32, 0,           # floats, stereo, 32 bits; nobody checks the zeros
        b'data', 1 << 29)

    return bytes(block), dict(
        EMOJI=emoji, LIST=first, LOOP=loop_start, FIRST=32 * count, FIRST_LOOP=32 * (count - loop),
        MOUSE=place['mouse'], POINTER=place['pointer'], SHADER=shader)


# ------------------------------------------------------------------------------------------------
#  The first line of the demo. macOS does not know this kind of file, so the shell takes it for a
#  script, and runs:
#
#       f=/tmp/Genesis
#       cp -f /bin/sh $f.           make a file that may be executed, and that is long enough: macOS
#                                   refuses programs of less than 16 KB. Note the dot at the end of
#                                   the name: this is not the final file yet
#       sed 1d "$0" | zcat          unpack the executable, it is behind this line
#       cat "$0"                    add the complete demo
#       ( ... ) 1<>$f.              write both over the start of the file
#       mv $f. $f                   now it is complete, and gets its final name. macOS remembers the
#                                   signature of a file that it has seen, and may refuse to run it if
#                                   somebody writes into it later. With "mv" every start gets a new file
#       $f ; exit                   run it, and never try to read the rest as a script
# ------------------------------------------------------------------------------------------------

LINE = 'f=/tmp/Genesis;cp -f /bin/sh $f.;(sed 1d "$0"|zcat;cat "$0")1<>$f.;mv $f. $f;$f;exit '
CREDITS = '# GENESIS, a 4k demo by OLR/Pulp() 2026'


def build():
    with tempfile.TemporaryDirectory() as folder:

        def run(*command):
            return subprocess.run(command, cwd=folder, check=True, stdout=subprocess.PIPE).stdout

        def write(name, contents):
            with open(os.path.join(folder, name), 'wb') as f:
                f.write(contents)

        def read(name):
            with open(os.path.join(folder, name), 'rb') as f:
                return f.read()

        # 1. The C program of part 5, and the CRC seed that it finds
        write('tool.c', TOOL.encode())
        run('clang', '-O2', '-march=armv8.5-a+crc', '-ffp-contract=off', '-DOBSERVERS=%d' % OBSERVERS,
            'tool.c', '-lobjc', '-o', 'tool')
        seed = int(run('./tool', 'seed', *{message[2] for message in parse(MESSAGES)[0]}))

        # 2. The data: the messages, the shader, the texts
        block, places = data_block(seed)

        numbers = dict(NUMBERS, SAMPLES=(places['SHADER'] - 8) // 8)
        shader = minify(re.sub(r'\b[A-Z_]+\b', lambda name: str(numbers.get(name[0], name[0])), SHADER))
        data = block + (shader + '/*' + TEXTS + '*/\0').encode()
        write('data', data)
        run('./tool', 'pack', 'data', 'packed')
        packed = read('packed')

        # 3. The executable
        symbols = dict(places, GAP=GAP, SEED=seed, OBSERVERS=OBSERVERS, DATA_SIZE=len(data))
        write('stub.s', (''.join('.set %s, %d\n' % symbol for symbol in symbols.items()) + EXECUTABLE).encode())

        # The target is not a Mac, but the code is the same, and in this format the assembler computes all
        # the distances between the labels. In the format of macOS it leaves some of them to the linker.
        run('clang', '-c', '-target', 'aarch64-none-elf', '-march=armv8.5-a+crc', 'stub.s', '-o', 'stub.o')
        stub = bytearray(read('stub.o')[64:])                           # 64 = header of the object file
        stub = stub[:stub.index(b'THE END')]

        # The last 64 bytes are the signature: write the number of signed bytes, and their checksum
        signed = len(stub) - 64
        struct.pack_into('>I', stub, signed + 32, signed)
        stub[-20:] = hashlib.sha1(stub[:signed]).digest()

        # LZMA, in the format of the program lzip, but without the checksum and the sizes at its end: zcat
        # does not complain. A small search for the best parameters.
        attempts = [
            lzma.compress(bytes(stub), format=lzma.FORMAT_RAW, filters=[dict(
                id=lzma.FILTER_LZMA1, dict_size=4096, lc=3, lp=0, pb=2,
                mode=lzma.MODE_NORMAL, nice_len=nice, mf=finder, depth=1000)])
            for nice in range(8, 274) for finder in (lzma.MF_BT2, lzma.MF_BT3, lzma.MF_BT4)]
        archive = b'LZIP\x01\x0c' + min(attempts, key=len)

    # 4. The shell line, the executable, the data. The credits get the bytes that are left.
    room = SIZE - len(LINE) - 1 - len(archive) - len(packed)
    credits = CREDITS.encode()
    line = LINE.encode() + credits.ljust(room)[:room] + b'\n'
    demo = line + archive + packed

    print('shader      %5d characters without comments and spaces' % len(shader))
    print('data        %5d -> %4d bytes' % (len(data), len(packed)))
    print('executable  %5d -> %4d bytes' % (len(stub), len(archive)))
    print('shell line           %4d bytes (%d are free for the credits)' % (len(line), room))
    print('genesis              %4d bytes' % len(demo))

    if len(demo) != SIZE:
        raise SystemExit('too long')
    if len(credits) > room:
        print('The credits have %d bytes, so the end is cut off.' % len(credits))

    name = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'genesis')
    with open(name, 'wb') as f:
        f.write(demo)
    os.chmod(name, 0o755)


if __name__ == '__main__':
    build()
