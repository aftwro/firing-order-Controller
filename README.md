# Firing Order

Twenty-two engines you can drive from your terminal or a browser. Every sound is simulated live in C++, with no audio samples and no third-party libraries.

![The dashboard with the Exotic V10 at 8,400 rpm](media/screenshot.png)

**Demo** (78 seconds, starts muted, so turn the sound on):

https://github.com/user-attachments/assets/74216b72-36c0-47c5-95ef-14dddc2c9f09

## Download

Get your system's file from the [latest release](https://github.com/Meenic/firing-order/releases/latest), unpack it, open a terminal in that folder and [drive](#drive).

- **Windows:** 64-bit Intel or AMD. If Windows says it protected your PC, choose "More info", then "Run anyway".
- **macOS:** 11 or later, Apple Silicon or Intel. The program isn't signed by Apple, so run `xattr -c firing-order` once before you start it.
- **Linux:** x86-64, Ubuntu 22.04 or Debian 12 and newer. It needs ALSA (`libasound.so.2`), which most desktops already have.

## How it makes sound

The program simulates each engine 96,000 times a second, and the sound comes out of that:

- Every cylinder has a volume, pressure, temperature and gas mass.
- Valves open by crank angle, and gas flows through them.
- Fuel burns and pushes the piston, which turns the crankshaft.
- Pressure waves run through the headers, mufflers and tailpipes and bounce off every joint.
- A clutch, gearbox, tyres and car set the load on the engine.

So the V8 burble comes from its firing order, and the boxer rumble from headers of unequal length. The physics is simplified: it aims for believable sound, not engineering accuracy.

## The engines

| Type | Engines |
|---|---|
| **V engines** | Muscle V8, Supercharged V8, Flat-plane V8, Exotic V10, Grand Tourer V12, Grand Prix V10, Ferrari 360 V8 |
| **Sixes, fives and fours** | Air-cooled Flat-six, Turbo Straight-six, Rally Five-cylinder, Hot Hatch Four, Boxer Four Turbo, 1.9 TDI, Patrol TB48 |
| **Bikes and oddballs** | Twin-rotor Rotary, Cruiser V-twin, Superbike Four, Two-stroke Dirt Bike, Fart Engine |
| **Heavy and airborne** | Semi-truck Diesel, Radial Aircraft, Fighter-plane V12 |

## Web version

Open the [browser version](https://aftwro.github.io/firing-order-Controller/) on a phone or computer. It is the same simulation compiled to WebAssembly, with touch pedals, keyboard, a standard gamepad, a dashboard and a **Use GPS speed** button that follows the speed of your real car. GPS needs HTTPS and location permission.

To build it locally, install Emscripten and run `sh web/build.sh`, then serve the `web/` folder over HTTP (for example `python3 -m http.server -d web`).

## Build

You can also build it yourself from the one source file. With CMake, on any system:

```sh
cmake -S . -B build
cmake --build build --config Release
```

Or directly:

```sh
# Linux
g++ -O2 -std=c++17 firing-order.cpp -o firing-order -pthread -ldl
# macOS
clang++ -O2 -std=c++17 firing-order.cpp -o firing-order -framework AudioToolbox
# Windows (Visual Studio developer prompt)
cl /O2 /std:c++17 /EHsc /utf-8 firing-order.cpp
```

CMake puts the program in `build/`, or in `build\Release\` with Visual Studio. The direct commands put it in the current folder.

Keep optimisation on. An unoptimised build may be too slow for live sound.

## Drive

In the program's folder, run `./firing-order` (just `firing-order` in the Windows Command Prompt). The terminal must be at least 80 x 24.

| Key | Action | Key | Action |
|---|---|---|---|
| `W` / `↑` | Gas | `←` `→` | Change engine |
| `S` / `↓` | Brake | `G` | Automatic gearbox |
| `X` / `Z` | Gear up / down | `T` | Traction control |
| `V` | Clutch | `C` | Microphone: outside, engine bay, cabin |
| `Space` | Blip the throttle | `A` | Let it drive itself |
| `0`-`9` | Hold a throttle position | `R` | Record to a WAV file |
| `E` | Ignition | `F` | Engine value editor |
| `+` `-` | Volume | `Q` | Quit |

**Value editor:** press `F` to edit every field of every engine (including cylinder and exhaust lists). `Up`/`Down` picks a field, `Left`/`Right` adjusts it, `Enter` types a value, `N`/`P` switches engine, `S` saves all engines to `engines.txt`, and `F` closes and restarts the current engine if it changed.

**Launch control:** in first gear, hold the brake and the gas together, then let go of the brake. Most of the cars and bikes have it. On a keyboard that only reports key presses, hold `B` to press both pedals at once.

**Stalling:** in a manual gearbox, releasing the clutch at idle with no gas stalls the engine. Give it gas as you release the clutch to pull away. After a stall, hold the clutch or shift to neutral, then press `E` (or `Start`) to restart. The automatic gearbox slips its clutch and does not stall.

**The g-meter** fills cyan to the right when the car speeds up and orange to the left when it brakes. Its peak reading stays on the line until you change engine.

**On Linux and macOS**, use a terminal that reports key releases, such as kitty, Ghostty or foot. WezTerm can too, once you set [`config.enable_kitty_keyboard = true`](https://wezterm.org/config/lua/config/enable_kitty_keyboard.html). Others work, but the pedals are less precise and you can't hold two at once, so there is no launch control.

### Controller (Windows)

On Windows the gamepad uses XInput. Xbox 360, Xbox One and Xbox Series controllers work directly; DualShock 4 and DualSense controllers work through an XInput wrapper such as DS4Windows or Steam Input.

| Xbox | DualShock / DualSense | Action |
|---|---|---|
| `RT` / `LT` | `R2` / `L2` | Gas / brake (analog) |
| `RB` / `LB` | `R1` / `L1` | Gear up / down |
| Left stick down | Left stick down | Clutch (analog) |
| `B` | Circle | Automatic gearbox |
| `X` | Square | Traction control |
| `Y` | Triangle | Auto-drive |
| `Start` | Options | Ignition |
| `Back` | Share / Create | Microphone |
| D-pad left / right | D-pad left / right | Change engine |
| D-pad up / down | D-pad up / down | Volume up / down |
| `L3` / `R3` | `L3` / `R3` | Blip the throttle / record |

## Write sound files

```sh
./firing-order --list                       # numbered list of engines
./firing-order --render 6 v10.wav 30        # 30 seconds of engine 6
./firing-order --render-all sounds 30       # every engine
./firing-order --test                       # check every engine on this computer
```

## Add your own engine

You can add an engine without a compiler: copy [`engines.example.txt`](engines.example.txt) to `engines.txt` in the folder where you run `firing-order`, edit the `[engine]` block, and start the program. Each block needs `name`, at least one `cyl = fireDeg, bank, headerLen, header` line and at least one `exhaust = len, dia, lossHz, gain` line; the other `EngineSpec` keys are optional. The program loads up to 30 engines in total; an entry with the same name replaces the built-in engine.

Or press `F` in the live program to open the full value editor, change any field, and `S` to save every engine to `engines.txt`.

Or copy an entry in `makeEngines()` in `firing-order.cpp` and change the numbers: firing order, displacement, pipe lengths, redline and so on. Loudness sets itself.

Want it in the project? See [CONTRIBUTING.md](CONTRIBUTING.md). What's planned next is in the [roadmap](ROADMAP.md).

## How it was made

Claude Opus 5.6 wrote and tested the original code from my prompts and feedback. It can't hear, so it tuned the sound by measuring it: harmonics, idle speed, rev times and noise.

## Licence

[MIT](LICENSE)
