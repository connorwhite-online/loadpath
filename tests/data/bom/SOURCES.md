# Published parts lists kept here as test cases

Each `NAME.key.tsv` beside a list is ours: every row sorted by hand, before any rule saw it. Its columns are words that pick out
the row, the role (`|` between roles that are both fair, `skip` for a row that is not a part), the quantity, the part number
and the size or thread. `-` is "the list gives none", `?` is "not judged".

| File | From | Changes |
|---|---|---|
| omi-bom.csv | https://github.com/BasedHardware/omi/blob/main/omi/hardware/consumer/bom/omi-bom.csv, MIT License, Copyright (c) 2024 Based Hardware Contributors | none |
| marpy-bom.md | https://raw.githubusercontent.com/LevinTamir/MARPY/main/docs/bom.md, MIT License, Copyright (c) 2026 Tamir Levin | none |
| open-book-a1.md | the first table under "The BOMs" in the README of https://github.com/thedemodev/the-open-book, MIT License, Copyright (c) 2019 Joey Castillo | that part only |
| starkpad-bom.md | https://raw.githubusercontent.com/BlommeJan/Starkpad/main/BOM.md, MIT License, Copyright (c) 2026 Jan Blomme | none |

All read 2026-12-31.

A second set for #274, a product or its board each, from the usual CAD programs and by hand. Their keys pick a row by its number in the source (`row 12`).
They were written, and committed, before the reader had seen any of them. The six marked "set aside" were read for the first time when the work on the other ten was over.

| File | What, written by | From, at the commit | Licence | Changes |
|---|---|---|---|---|
| singularitron.csv | a wearable computer's board, Eagle | github.com/ZackFreedman/Singularitron a3cc5ad | MIT, Copyright (c) 2020 Zack Freedman | none |
| task-light-board.csv | a lamp's control board, Eagle | github.com/stevenbennett/Open-Task-Light 51d31b9 | MIT, Copyright (c) 2022 Steven Bennett | none |
| task-light.csv | the whole lamp, by hand | the same | the same | none |
| gbpp.csv | a battery board for a handheld game's printer, Altium | github.com/marshallh/gbpp 2aa972b | MIT, Copyright (c) 2021 marshallh | none |
| rowing-light.csv | a rowing boat's light, KiCad with the maker's own words | github.com/jim-chou/rowing_lights 33c412e | MIT, Copyright (c) 2026 Jim Chou | none |
| mp3-player.csv | a pocket player, KiCad | github.com/chebmann/esp32-s3-mp3-player 5da1576 | MIT, Copyright (c) 2026 Matthieu Poupin | none |
| sesame-board.csv | a small robot's board, EasyEDA | github.com/dorianborian/sesame-robot fe4a1aa | Apache-2.0, http://www.apache.org/licenses/LICENSE-2.0 | none |
| bike-speedometer.md | a bicycle computer, by hand | github.com/Glatzel/blocke 2157913 | BSD-3-Clause, Copyright (c) 2025, Glatzel (text below) | none |
| flappyino.csv | a one-button game, by hand | github.com/ARTITULE/FlappyINO 25ad9e7 | MIT, Copyright (c) 2025 ARTITULE | none |
| arcdice.md | an electronic die, by hand from KiCad | github.com/VorosEgyes/ArcDice c64009b | MIT, Copyright (c) 2024 Miklos Mod | none |
| t3k-pedal.csv, set aside | a guitar pedal, KiCad and by hand | github.com/tone-3000/t3k-diy-pedal 4ab84df | MIT, Copyright (c) 2026 TONE3000 | none |
| 16n.csv, set aside | a bank of MIDI faders, Eagle and by hand | github.com/16n-faderbank/16n 90c0c2b | CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/ , Brian Crabtree, Sean Hellfritsch, Tom Armitage, Brendon Cassidy | none |
| nova-modem.csv, set aside | a USB modem, Altium | github.com/hologram-io/nova-hardware 472d102 | Solderpad Hardware License 0.51, http://solderpad.org/licenses/SHL-0.51, Copyright 2017 Konekt Inc. dba Hologram | none |
| openflaps-controller.csv, set aside | a split-flap display's board, EasyEDA | github.com/ivan-marchand/openflaps 60181be | MIT, Copyright (c) 2026 ivan-marchand | none |
| dds1.md, set aside | a desk synthesizer, by hand | github.com/CaspiusLabs/DDS-1 5883018, README | MIT, Copyright (c) 2026 Caspius (CaspiusLabs) | the parts table only |
| body-haptics.md, set aside | a haptic belt and its Raspberry Pi twin, by hand | github.com/MissCrispenCakes/On-body-haptics c61d416 | CERN-OHL-P-2.0, https://ohwr.org/cern_ohl_p_v2.txt | none |
| gmdrec.csv, set aside second | a recorder's remote, KiCad | github.com/fijam/gmdrec 589fc44 | BSD-3-Clause, Copyright (c) 2021, fijam (text below) | none |
| funbox.csv, set aside second | a guitar pedal, KiCad | github.com/GuitarML/FunBox c0409dd | MIT, Copyright (c) 2024 Keith Bloemer | none |
| psboomerang.csv, set aside second | a game controller, KiCad with the maker's own words | github.com/thepolymatt/psboomerang 6b101a2 | CERN-OHL-S-2.0, https://ohwr.org/cern_ohl_s_v2.txt, Copyright (c) 2026 Unscripted Engineering, LLC | none |

The three "set aside second" were labelled and committed after the first six had been read, and read only once what those showed had been mended.

A third set for #274, lists written by hand with numbered parts. Read by eye and labelled, and the keys committed, before the reader had seen any of them; no cause was mended until all four had been read cold.
An alternative for a part already on the list, and the post for a board, are rows that are no further part (`skip`).

| File | What | From, at the commit | Licence | Changes |
|---|---|---|---|---|
| lipsync.csv | a mouth-operated joystick and its hub | github.com/makersmakingchange/LipSync eb15886 | CERN-OHL-W-2.0 or later, https://ohwr.org/cern_ohl_w_v2.txt , Copyright (c) 2024-2025 Neil Squire / Makers Making Change | none |
| chatterbox.csv | a four-button speaking aid | github.com/makersmakingchange/Chatterbox 0e985bd | the same licence, Copyright (c) 2025-2026 Neil Squire | none |
| hexblocks.md | six-sided blocks that dock to a hub | github.com/zmk5566/Hexblocks b8de820 | CC BY 4.0, https://creativecommons.org/licenses/by/4.0/ , HexBlocks hardware designs by the HexBlocks contributors | none |
| prospect.md | a robot's sensing head with six small motors | github.com/RIVeR-Lab/prospect f4092d2 | MIT, Copyright (c) 2023 Robotics and Intelligent Ground Vehicle Research Laboratory | none |
| chibi.md, read second | a walking desk robot and its dock | github.com/btravers/chibi 020a85c | MIT, Copyright (c) 2026 Benoit Travers | none |
| shortwave-radio.csv, read second | a pocket radio | github.com/Hasnat4763/Akash-Chowa-DX 819ad1b | MIT, Copyright (c) 2026 MD Abul Hasnat | none |
| mochi40.csv, read second | a small keyboard, by shop | github.com/Aidan-OS/Mochi40 1ffaa9b | MIT, Copyright (c) 2021 Aidan Smith | none |

The three "read second" were labelled and committed after the causes the first four showed had been mended, and read once then.

The MIT licence, which the lists marked so share:

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

The BSD 3-Clause License of bike-speedometer.md and gmdrec.csv:

Copyright (c) 2025, Glatzel

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
