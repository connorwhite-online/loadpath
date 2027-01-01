# Bill of Materials & Power Budget

Target budget: **~$12–$16 USD per unit** (DIY `10×10 cm` hot-plate reflow without a stencil（钢网）, using `0805` main passives, bare `DPS310` + `ATGM336H`, and an owned Waveshare `ESP32-C3-Zero`).

> **Note:** Phase A hardware selections are locked below and will replace the legacy 2.13" `eda/` BOM in Phase B. Verify live LCSC stock before ordering.

## Carrier PCB BOM (Phase A Locked Spec)

| Ref | Component | Value / Spec | Package | LCSC Part # | Qty | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| U1 | **ESP32-C3-Zero Footprint** | Castellated（邮票孔） SMD pad array (2×9P, 2.54 mm pitch, 15.24 mm row spacing) | SMD Castellated | — | 1 | Direct SMD soldering of user-owned `ESP32-C3-Zero` (no `H1`/`H2` pin headers) |
| U2 | **ATGM336H-5N31** | GPS + BDS GNSS module | SMD 10.1×9.7 mm | `C90770` | 1 | Castellated pads (1.1 mm pitch), 3.3 V UART 9600 baud NMEA-0183; `VCC_RF` feeds active antenna |
| U3 | **DPS310XTSA1** | Digital barometric pressure sensor | VLGA-8 (2.5×2.0 mm) | `C130156` / `C3232509` | 1 | Direct PCB mount away from `TP4056` heat; keep top pressure port clean |
| U4 | **LSM6DS3TR-C** | 6-axis IMU (3D accel + 3D gyro), I2C `0x6A` | LGA-14 (3.0×2.5 mm) | `C967633` | 1 | Shared `I2C0` bus (`SDO/SA0 = GND`); auto-pause & optional Wake-on-Motion |
| U5 | **TP4056** | 1S Li-Ion charger | ESOP-8 | `C382139` | 1 | Thermal via under EPAD; `R3 = 2.4 kΩ` (~500 mA) + `TEMP` NTC `0–45°C` protection |
| U6 | **LM66100DCKR** | 1.5 A low-Iq ideal diode（理想二极管） | SC-70-6 | `C2869734` | 1 | Replaces `D5` on `VBAT -> VSYS`; `< 40 mV` drop, blocks Zero USB-C back-feeding |
| Q1 | **AO3401A** | P-MOSFET 30 V 4 A | SOT-23 | `C5122001` | 1 | High-side GNSS power switch (0 µA off-state, also cuts active antenna `VCC_RF`) |
| Q2 | **SI2302** | N-MOSFET 20 V 3 A | SOT-23 | `C181087` | 1 | SSD1680 e-ink boost switcher |
| D1–D4 | **MBR0530** | Schottky 30 V 0.5 A | SOD-123 | `C475718` | 4 | D1–D3: SSD1680 boost; D4: `VBUS -> VSYS` OR-ing |
| J1 | **TYPE-C-31-M-17** | USB-C 6-pin power-only | SMD 6P | `C283540` | 1 | Wide power-only pads |
| J2 | **AFC07-S24ECC-00** | 24-pin 0.5 mm **top-contact** ZIF（零插拔力排线座） | SMD 24P | `C11092` | 1 | Replaces bottom-contact `C2856805` for `GDEY027T91` (`+9.11 mm` offset, 180° `-Y` fold) |
| J3 | **S2B-PH-SM4-TB** | JST-PH 2-pin battery header | SMD 2P | `C295747` | 1 | 1S LiPo connector; add bold `+` / `-` silkscreen |
| J4 | **U.FL-R-SMT-1(10)** | IPEX / U.FL RF receptacle | SMD | `C88373` | 1 | Connects active 3.3 V GNSS ceramic patch antenna |
| L1 | **CDRH4D18CNP-470PC** | 47 µH shielded inductor | SMD 4.9×4.9 mm | `C17627941` | 1 | SSD1680 boost inductor |
| L2 | **47 nH RF Choke（射频扼流电感）** | High-SRF（自谐振频率） (`> 2.5 GHz`) wirewound/MLCC inductor | **0603** | Verify LCSC | 1 | `ATGM336H` `VCC_RF` -> `GNSS_RF` active antenna bias-tee |
| SW1 | **TS-1187A-B-A-B** | Tactile switch 6×6 mm | SMD 4P | `C318884` | 1 | Single user button (`GPIO3`) on `B.Cu` |
| LED1 | **KT-0805R** | Red 0805 LED | 0805 | `C84256` | 1 | `TP4056` charging indicator |
| LED2 | **19-217/GHC** (0805) | Green 0805 LED | 0805 | `C2297` | 1 | `TP4056` charge-complete indicator |
| RT1 | **10 kΩ B3950 NTC** | `10 kΩ ±1%` (`B=3950`) thermistor | 0805 | Verify LCSC | 1 | `TP4056` `TEMP` pin `0–45°C` thermal cutoff |
| R16 | **10 Ω** | 0805 1% | 0805 | Verify LCSC | 1 | `VCC_RF` current-limiting / damping resistor for active GNSS bias-tee |
| R12 | **100 Ω** | 0805 1% | 0805 | `C17408` | 1 | `Q1` gate series resistor |
| R4, R5, R13, R14, R21 | **1 kΩ** | 0805 1% | 0805 | `C17513` | 5 | LED limiters + UART back-power protection + optional `R21` `IMU_INT1 -> BTN_PWR` Wake-on-Motion jumper |
| R3 | **2.4 kΩ** | 0805 1% | 0805 | Verify LCSC | 1 | `TP4056` `PROG` charge-current resistor (`~500 mA` for low enclosure heat) |
| R9, R10 | **4.7 kΩ** | 0805 1% | 0805 | `C17673` | 2 | I2C pull-ups (`SDA`/`SCL`) |
| R1, R2, R17 | **5.1 kΩ** | 0805 1% | 0805 | `C27834` | 3 | USB-C `CC1`/`CC2` pull-downs + `TP4056` `TEMP` top bias resistor (`VBUS` -> `NTC_TEMP`) |
| R18 | **51 kΩ** | 0805 1% | 0805 | Verify LCSC | 1 | `TP4056` `TEMP` parallel NTC resistor (`NTC_TEMP` -> `GND`, `0–45°C` threshold) |
| R8 | **10 kΩ** | 0805 1% | 0805 | `C17414` | 1 | `EPD_CS` (`GPIO2`) strapping pull-up |
| R6, R11 | **100 kΩ** | 0805 1% | 0805 | `C17407` | 2 | `BTN_PWR` pull-up + `Q1` gate pull-up |
| R19, R20 | **470 kΩ** | 0805 1% | 0805 | Verify LCSC | 2 | `VBAT` 1:2 voltage divider to `GPIO1` (`ADC1_CH1`, `~4.5 µA` static draw) |
| R15 | **2.2 Ω** | 0805 1% | 0805 | `C17521` | 1 | `SSD1680` `RESE` current-sense resistor |
| C6, C11, C12, C22, C23, C24 | **100 nF 50 V** | X7R 0805 | 0805 | `C49678` | 6 | Button debounce, GNSS/baro/IMU decoupling, `VCC_RF` bypass, `VBAT_ADC` filter |
| C13–C21 | **1 µF 50 V** | X7R 0805 | 0805 | `C28323` | 9 | `SSD1680` boost & charge-pump caps |
| C1–C3, C10 | **10 µF 25 V** | X5R 0805 | 0805 | `C15850` | 4 | `VBUS`, `VBAT`, `VSYS`, and `3V3_GNSS` bulk caps |

## Off-Board Modules & Mechanical Items

| Item | Spec | Status / Approx. Cost | Notes |
| :--- | :--- | :--- | :--- |
| **MCU Board** | Waveshare `ESP32-C3-Zero` (4 MB Flash, `ME6217C33M5G` LDO, USB-C, WS2812) | **Owned** (~$3.00) | Soldered directly via castellated pads (`../model/esp32_c3_zero.json`); optionally desolder onboard WS2812 for `~60 µA` sleep |
| **E-Ink Panel** | Dalian Good Display `GDEY027T91` 2.7" `264×176` B&W bare panel (`SSD1680`, `45.80 × 70.42 × 1.00 mm`) | **Purchased** (~$7–$9) | `../model/gdey027t91.json`; `CONTACT SIDE = +Z` front face |
| **GNSS Antenna** | `18×18×4 mm` (`6.3 mm` total height) 3.3 V active GPS+BDS ceramic patch with `7–10 cm` U.FL pigtail | ~$1.50 | `../model/gnss_active_18x18.json`; mounted in bottom-left chin bay |
| **Battery** | `604060` 1S 3.7 V `~1500–2200 mAh` LiPo (`6 × 40 × 60 mm`) with built-in PCM（电池保护板） & JST-PH 2.0 2P plug | ~$1.80 | `../model/lipo_604060.json`; `500 mA` charge is `~0.25–0.33C`; verify `+`/`-` polarity against `J3` before plugging in |
| **Front Lens** | 3.0" 3:2 full-transparent camera tempered glass (`45.0 × 66.0 × 0.33 mm`, `R 1.5 mm` corners) | ~$0.50 | `../model/tempered_glass_45x66.json`; verify exact dimensions upon receipt |
| **Fasteners** | 4× `M2.0 × 16 mm` stainless DIN912 socket cap screws | **In stock** (`parts/non-lcsc-bom.csv`) | Enclosure closure only (deepened `Z = +5.60 mm` counterbores; PCB uses screwless clamping) |
| **Quick-Release Mount** | Off-the-shelf 3M VHB Garmin Edge male quarter-turn adapter (`Ø 30–35 mm` or `37 × 37 mm`) + standard Garmin stem/out-front mount | ~$2.10 | Bonded to `Z = 0.00` flat bottom at `(0.0, -9.5)` (keep `(+1.5, +28.0)` vent clear) |
| **Waterproofing & Foam** | `1.0–1.5 mm` single-sided adhesive black EVA foam (`38 × 64 mm`), B-7000 transparent gel adhesive, 3M VHB 4905 (0.5 mm, 5/10 mm roll trimmed to ~2 mm strips), 704 non-sag paste neutral-cure RTV silicone, low-tack masking tape, `Ø 5–8 mm` ePTFE（膨体聚四氟乙烯） vent sticker, `Ø 9.8 × 0.3 mm` silicone button disc, USB-C silicone plug, conformal coating（三防漆） | ~$1.50 | EVA foam cushions PCB-to-glass and `604060` cell; see [enclosure.md](enclosure.md) |
| **3D-Printed Shell** | White/light-grey heat-resistant `SLA 9000R` / `ASA` / `PETG` | ~$3–$5 | Must be light-colored & heat-resistant for summer sun |

## Power Budget & Runtime Estimate

| Mode | Subsystem Draw | Total Draw | Notes |
| :--- | :--- | :--- | :--- |
| **Active Riding (Light Sleep)** | ESP32-C3 (80 MHz + light sleep between 1 Hz ticks) ~3–5 mA + ATGM336H ~23–25 mA + active GNSS LNA（低噪声放大器） ~10 mA + DPS310 ~0.03 mA + LSM6DS3TR-C ~0.1–0.65 mA + GDEY027T91 avg ~1.5–2.5 mA | **~38–43 mA** | **~30–40 hours** on `604060` (conservative `~1500–1800 mAh` usable via `LM66100`) |
| **Active Riding (No Light Sleep)** | ESP32-C3 continuous ~12–15 mA + GNSS/LNA/IMU/E-Ink above | **~48–53 mA** | **~24–30 hours** conservative runtime |
| **Powered OFF (Deep Sleep)** | ESP32-C3 deep sleep ~5 µA + `ME6217` Iq ~50 µA + `LM66100` ~0.15 µA + `VBAT_ADC` divider ~4.5 µA + `LSM6DS3TR-C` ~3 µA (`~9 µA` Wake-on-Motion) + `GDEY027T91` ~1 µA + `AO3401A` GNSS cut (0 µA) | **~64–70 µA** (or `~0.6–1.0 mA` if Zero's WS2812 remains populated) | **3–6 months** standby (1–2 months with WS2812 populated) |
