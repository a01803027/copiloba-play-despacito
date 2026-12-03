/*
 * CV-DAW Wearable LED Shirt Firmware — ESP32 DevKit (30-Pin) + WS2812 (5m / 300 LEDs) + BLE NUS
 *
 * Hardware Connections:
 *   - LED Strip: 5m WS2812 / WS2812B (300 LEDs, indices 0..299) on GPIO 13.
 *   - Power: 5V >= 2A Power Bank + 1000 uF (35V) electrolytic capacitor across +5V and GND.
 *   - Common GND shared between Power Bank, ESP32 GND, HV/LV Logic Level Shifter, and WS2812 strip.
 *   - SAFETY: Disconnect +5V/VIN from Power Bank while flashing ESP32 via PC USB!
 *   - Data Pin: ESP32 GPIO 13 -> LV1 (3.3V side) -> HV1 (5V side) -> 330/470 Ohm -> WS2812 DIN.
 *
 * Physical Shirt Strip Topology (single continuous 300-LED WS2812 strip):
 *   Starts at ESP32 (Right Waist) -> wraps Right Arm -> crosses Chest -> wraps Left Arm -> ends at Lower Left Armpit:
 *     [0             .. rStart - 1] : Segment 0 — Waist Lead-In   (Yellow in calibration)
 *     [rStart        .. cStart - 1] : Segment 1 — Right Arm       (Blue in calibration)
 *     [cStart        .. lStart - 1] : Segment 2 — Chest Diagonal  (Green in calibration)
 *     [lStart        .. tStart - 1] : Segment 3 — Left Arm        (Red in calibration)
 *     [tStart        .. total  - 1] : Segment 4 — Armpit Tail     (Purple in calibration)
 *
 * Supported ASCII Protocol (<= 20 bytes/packet, works over BLE NUS with or without '\n' AND USB Serial 115200):
 *   - Direct / Power:
 *       OFF\n                         -> Turn ALL 300 LEDs completely OFF
 *       ALL <0..99>\n                 -> Light entire active strip (0..total-1) at brightness 0..99
 *       L<0..N>\n                     -> Fill Left Arm segment (0..leftCount)
 *       R<0..N>\n                     -> Fill Right Arm segment (0..rightCount)
 *   - Interactive 300-LED Calibration (no reflash needed!):
 *       TOT <1..300>\n                -> Set active total strip length (default 300)
 *       SEG <w>,<r>,<c>,<l>\n         -> Set segment lengths: Waist, RightArm, Chest, LeftArm (Tail = total - sum)
 *       CAL <0..299>\n                -> Live Ruler Beacon: bright white dot at LED <idx>, soft cyan 0..idx-1, 10-LED ticks
 *       SHOW\n                        -> Hold color-coded segment map (Yellow/Blue/Green/Red/Purple + white boundaries)
 *       TEST\n                        -> 4s color-coded segment preview
 *   - Backward-Compatible Legacy Config:
 *       CFG <L>,<C>,<R>,<revL>\n      -> Legacy 3-segment config (Left -> Chest -> Right order)
 *   - Music-Synced Continuous State (~25-30 Hz from STM32MP257F-DK / Mac):
 *       S<L>,<R>,<E0..99>,<Pal0..5>,<Beat0|1>\n
 *   - 60 FPS Choreography Event FX:
 *       FX <PL|PR|WL|WR|UP|DR|XC|FR|KL|KR|SD|CU>,<10..99>\n
 */

#include <Arduino.h>
#include <FastLED.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>

// ======================= HARDWARE & DEFAULT 300-LED CONFIG =======================
#define LED_DATA_PIN        13
#define MAX_STRIP_LEDS      300     // Full 5m WS2812 strip (60 LEDs/m * 5m = 300 LEDs)
#define MAX_POWER_MILLIAMPS 1600    // Protects 5V 2A power bank from brownout (FastLED auto-scales across all 300 LEDs!)

// Calibrated 300-LED shirt defaults (Waist -> Right Arm -> Chest -> Left Arm -> Armpit Tail).
// Can still be adjusted live anytime via `--calibrate` / `SEG` without reflashing!
#define DEFAULT_TOTAL_LEDS  300
#define DEFAULT_WAIST_LEDS  26      // 0..25     (Right waist -> right shoulder)
#define DEFAULT_RIGHT_LEDS  110     // 26..135   (Right arm spiral down & back up)
#define DEFAULT_CHEST_LEDS  20      // 136..155  (Diagonal collarbone/chest bridge)
#define DEFAULT_LEFT_LEDS   143     // 156..298  (Left arm spiral down & back up)
// Remaining 1 LED (299) = Lower left armpit tail.

// Nordic UART Service (NUS) BLE UUIDs — matches composer/wearable/protocol.py
#define BLE_DEVICE_NAME     "Playera_LED_ESP32"
#define NUS_SERVICE_UUID    "6e400001-b5a3-f393-e0a9-e50e24dcca9e"
#define NUS_RX_CHAR_UUID    "6e400002-b5a3-f393-e0a9-e50e24dcca9e"
#define NUS_TX_CHAR_UUID    "6e400003-b5a3-f393-e0a9-e50e24dcca9e"

// ======================= RUNTIME STATE =======================
static CRGB leds[MAX_STRIP_LEDS];

// Physical layout mode:
//   gRightFirst = true  -> [Waist][RightArm][Chest][LeftArm][Tail]  (300-LED shirt photo layout)
//   gRightFirst = false -> [LeftArm][Chest][RightArm]               (legacy CFG layout)
static bool     gRightFirst = true;
static uint16_t gTotalLeds  = DEFAULT_TOTAL_LEDS;
static uint16_t gWaistCount = DEFAULT_WAIST_LEDS;
static uint16_t gRightCount = DEFAULT_RIGHT_LEDS;
static uint16_t gChestCount = DEFAULT_CHEST_LEDS;
static uint16_t gLeftCount  = DEFAULT_LEFT_LEDS;
static bool     gRevLeft    = false;

static inline uint16_t rightStart() {
    return gRightFirst ? gWaistCount : (uint16_t)(gLeftCount + gChestCount);
}
static inline uint16_t chestStart() {
    return gRightFirst ? (uint16_t)(gWaistCount + gRightCount) : gLeftCount;
}
static inline uint16_t leftStart() {
    return gRightFirst ? (uint16_t)(gWaistCount + gRightCount + gChestCount) : 0;
}
static inline uint16_t tailStart() {
    uint16_t used = gRightFirst
        ? (uint16_t)(gWaistCount + gRightCount + gChestCount + gLeftCount)
        : (uint16_t)(gLeftCount + gChestCount + gRightCount);
    return (used <= gTotalLeds) ? used : gTotalLeds;
}
static inline uint16_t tailCount() {
    uint16_t ts = tailStart();
    return (gTotalLeds > ts) ? (uint16_t)(gTotalLeds - ts) : 0;
}
static inline uint16_t clampPixel(uint16_t p) {
    return (p < MAX_STRIP_LEDS) ? p : (uint16_t)(MAX_STRIP_LEDS - 1);
}

static inline uint16_t leftArmPixel(uint16_t idx) {
    if (gLeftCount == 0) return 0;
    if (idx >= gLeftCount) idx = gLeftCount - 1;
    uint16_t base = leftStart();
    return clampPixel(gRevLeft ? (uint16_t)(base + gLeftCount - 1 - idx) : (uint16_t)(base + idx));
}

static inline uint16_t chestPixel(uint16_t idx) {
    if (gChestCount == 0) return 0;
    if (idx >= gChestCount) idx = gChestCount - 1;
    return clampPixel((uint16_t)(chestStart() + idx));
}

static inline uint16_t rightArmPixel(uint16_t idx) {
    if (gRightCount == 0) return 0;
    if (idx >= gRightCount) idx = gRightCount - 1;
    return clampPixel((uint16_t)(rightStart() + idx));
}

// Display modes
enum DisplayMode : uint8_t {
    MODE_NORMAL = 0,
    MODE_OFF,
    MODE_ALL_SOLID,
    MODE_CAL_PROBE,
    MODE_SHOW_SEGMENTS
};

static DisplayMode gDisplayMode = MODE_NORMAL;
static uint8_t     gSolidBri    = 80;   // 0..99 for MODE_ALL_SOLID
static uint16_t    gCalIndex    = 0;    // 0..299 for MODE_CAL_PROBE

// Live continuous state driven by STM32MP257F-DK / Mac (uint16_t for full 300-LED range!)
static uint16_t gLeftFill    = 0;
static uint16_t gRightFill   = 0;
static float    gLeftSmooth  = 0.0f;
static float    gRightSmooth = 0.0f;
static float    gLeftVel     = 0.0f;
static float    gRightVel    = 0.0f;
static uint8_t  gEnergy      = 35;   // 0..99
static uint8_t  gPaletteId   = 2;    // 0..9 (10 vibrant style/mode color profiles)
static float    gBeatPulse   = 0.0f; // 0..1 hard-hitting rhythm envelope
static uint8_t  gBeatCount   = 0;    // Alternates palette color accents on every beat!

// Active one-shot choreography FX state
enum FxKind : uint8_t {
    FX_NONE = 0,
    FX_PUNCH_L,
    FX_PUNCH_R,
    FX_WAVE_LR,
    FX_WAVE_RL,
    FX_RISE_UP,
    FX_DROP_BURST,
    FX_XCROSS_CUT,
    FX_FREEZE_ICE,
    FX_STOMP_L,
    FX_STOMP_R,
    FX_SQUAT_DIVE,
    FX_CUSTOM_BLOOM,
    FX_TEST_SEGMENTS
};

static FxKind   gActiveFx      = FX_NONE;
static uint32_t gFxStartMs     = 0;
static uint32_t gFxDurationMs  = 0;
static uint8_t  gFxIntensity   = 90;

// Thread-safe ring buffer for incoming ASCII lines from BLE callback + USB Serial
static constexpr size_t CMD_QUEUE_LEN = 16;
static constexpr size_t CMD_MAX_CHARS = 48;
static char             gCmdQueue[CMD_QUEUE_LEN][CMD_MAX_CHARS];
static volatile uint8_t gCmdHead = 0;
static volatile uint8_t gCmdTail = 0;
static portMUX_TYPE     gCmdMux  = portMUX_INITIALIZER_UNLOCKED;

static void enqueueLine(const char* line, size_t len) {
    if (len == 0) return;
    if (len >= CMD_MAX_CHARS) len = CMD_MAX_CHARS - 1;
    portENTER_CRITICAL(&gCmdMux);
    uint8_t nextHead = (gCmdHead + 1) % CMD_QUEUE_LEN;
    if (nextHead != gCmdTail) {
        memcpy(gCmdQueue[gCmdHead], line, len);
        gCmdQueue[gCmdHead][len] = '\0';
        gCmdHead = nextHead;
    }
    portEXIT_CRITICAL(&gCmdMux);
}

static bool dequeueLine(char* outBuf) {
    bool hasItem = false;
    portENTER_CRITICAL(&gCmdMux);
    if (gCmdTail != gCmdHead) {
        memcpy(outBuf, gCmdQueue[gCmdTail], CMD_MAX_CHARS);
        gCmdTail = (gCmdTail + 1) % CMD_QUEUE_LEN;
        hasItem = true;
    }
    portEXIT_CRITICAL(&gCmdMux);
    return hasItem;
}

// ======================= BLE NORDIC UART CALLBACKS =======================
static BLEServer* gBleServer = nullptr;
static bool       gBleConnected = false;
static char       gBleAccum[CMD_MAX_CHARS];
static size_t     gBleAccumLen = 0;

class ShirtServerCallbacks : public BLEServerCallbacks {
    void onConnect(BLEServer*) override {
        gBleConnected = true;
        Serial.println("[BLE] Connected to STM32 / Host!");
    }
    void onDisconnect(BLEServer* pServer) override {
        gBleConnected = false;
        Serial.println("[BLE] Disconnected — restarting BLE advertising...");
        pServer->startAdvertising();
    }
};

class NusRxCallbacks : public BLECharacteristicCallbacks {
    void onWrite(BLECharacteristic* pCharacteristic) override {
        auto rx = pCharacteristic->getValue();  // Compatible with both Arduino-ESP32 v2.x (std::string) & v3.x (String)
        bool sawNewline = false;
        for (size_t i = 0; i < rx.length(); ++i) {
            char c = rx[i];
            if (c == '\r') continue;
            if (c == '\n') {
                enqueueLine(gBleAccum, gBleAccumLen);
                gBleAccumLen = 0;
                sawNewline = true;
            } else if (gBleAccumLen + 1 < CMD_MAX_CHARS) {
                gBleAccum[gBleAccumLen++] = c;
            }
        }
        // Also support single-packet BLE commands without trailing '\n' (e.g. "L12", "R24", "OFF").
        if (!sawNewline && gBleAccumLen > 0) {
            enqueueLine(gBleAccum, gBleAccumLen);
            gBleAccumLen = 0;
        }
    }
};

// ======================= 10 VIBRANT 4-STOP STYLE COLOR PROFILES (0..9) =======================
static void styleColors(uint8_t pal, uint32_t nowMs, CRGB& c1, CRGB& c2, CRGB& c3, CRGB& accent) {
    switch (pal % 10) {
        case 0: // Unplugged / Acoustic: Campfire Sunset (Gold -> Coral -> Ruby Rose -> Warm Sparkle)
            c1 = CRGB(255, 175, 10);
            c2 = CRGB(255, 55, 18);
            c3 = CRGB(220, 15, 95);
            accent = CRGB(255, 245, 185);
            break;
        case 1: // Disco: Studio 54 Mirrorball (Hot Magenta -> Electric Cyan -> Gold Glitter -> Vivid Violet)
            c1 = CRGB(255, 10, 185);
            c2 = CRGB(0, 245, 255);
            c3 = CRGB(255, 210, 0);
            accent = CRGB(175, 20, 255);
            break;
        case 2: // Lo-Fi / Nu-Jazz: Neon Tokyo Twilight (Tangerine -> Sakura Pink -> Deep Violet -> Warm Peach)
            c1 = CRGB(255, 90, 15);
            c2 = CRGB(255, 30, 145);
            c3 = CRGB(120, 25, 255);
            accent = CRGB(255, 210, 120);
            break;
        case 3: // Afrobeat / Latin: Tropical Carnival Fire (Emerald -> Mango Gold -> Fiesta Red -> Turquoise)
            c1 = CRGB(0, 255, 90);
            c2 = CRGB(255, 195, 0);
            c3 = CRGB(255, 25, 35);
            accent = CRGB(0, 230, 220);
            break;
        case 4: // Synthwave / 80s: Outrun Laser Grid (Laser Pink -> Hyper Cyan -> Ultraviolet -> Neon Mint)
            c1 = CRGB(255, 0, 175);
            c2 = CRGB(0, 235, 255);
            c3 = CRGB(155, 15, 255);
            accent = CRGB(40, 255, 180);
            break;
        case 5: // Liquid DnB: Hyper Aurora (Electric Lime -> Ice Aqua -> Deep Cobalt -> Pure Cyan-White)
            c1 = CRGB(80, 255, 15);
            c2 = CRGB(0, 240, 255);
            c3 = CRGB(35, 70, 255);
            accent = CRGB(235, 255, 255);
            break;
        case 6: // Rock: Volcanic Stage Fire (Crimson -> Molten Orange -> Lightning Gold -> Electric Blue)
            c1 = CRGB(255, 12, 0);
            c2 = CRGB(255, 100, 0);
            c3 = CRGB(255, 225, 10);
            accent = CRGB(110, 200, 255);
            break;
        case 7: // Techno: Berlin Rave Strobe (Acid Ultraviolet -> Toxic Lime -> Cyber Cyan -> Strobe White)
            c1 = CRGB(185, 0, 255);
            c2 = CRGB(45, 255, 0);
            c3 = CRGB(0, 235, 255);
            accent = CRGB(255, 255, 255);
            break;
        case 8: { // Live Remix / Club: Festival Cycling Rainbow Prism!
            uint8_t baseH = (uint8_t)(nowMs / 18);
            c1 = CHSV(baseH, 245, 255);
            c2 = CHSV((uint8_t)(baseH + 85), 245, 255);
            c3 = CHSV((uint8_t)(baseH + 170), 245, 255);
            accent = CRGB(255, 245, 190);
            break;
        }
        default: { // Air Instruments / Limbs / Fiesta: Chromatic Aurora (Teal -> Magenta -> Solar Gold -> Purple)
            uint8_t shift = (uint8_t)(nowMs / 35);
            c1 = blend(CRGB(0, 245, 195), CHSV(shift, 235, 255), 75);
            c2 = CRGB(255, 18, 165);
            c3 = CRGB(255, 205, 0);
            accent = CRGB(155, 45, 255);
            break;
        }
    }
}

// Smooth 4-stop multi-color gradient helper (t = 0..255)
static CRGB paletteGradient4(uint8_t t, const CRGB& c1, const CRGB& c2, const CRGB& c3, const CRGB& accent) {
    if (t < 85) {
        return blend(c1, c2, (uint8_t)(t * 3));
    } else if (t < 170) {
        return blend(c2, c3, (uint8_t)((t - 85) * 3));
    }
    return blend(c3, accent, (uint8_t)((t - 170) * 3));
}

// ======================= CLEAR ALL 300 LEDS =======================
static void clearEntireStrip() {
    fill_solid(leds, MAX_STRIP_LEDS, CRGB::Black);
    FastLED.show();
}

// ======================= SEGMENT CALIBRATION RENDERERS =======================
static void renderSegmentMap() {
    fill_solid(leds, MAX_STRIP_LEDS, CRGB::Black);

    // Segment 0: Waist Lead-In = Warm Yellow
    if (gRightFirst && gWaistCount > 0) {
        for (uint16_t i = 0; i < gWaistCount && i < gTotalLeds; ++i) {
            leds[i] = CRGB(180, 150, 0);
        }
        leds[clampPixel(gWaistCount - 1)] = CRGB(255, 255, 255);
    }

    // Segment 1: Right Arm = Bright Blue (white boundary dot at end)
    for (uint16_t i = 0; i < gRightCount; ++i) {
        leds[rightArmPixel(i)] = CRGB(0, 40, 220);
    }
    if (gRightCount > 0) {
        leds[rightArmPixel(gRightCount - 1)] = CRGB(255, 255, 255);
    }

    // Segment 2: Chest Diagonal = Bright Green (white boundary dot at end)
    for (uint16_t i = 0; i < gChestCount; ++i) {
        leds[chestPixel(i)] = CRGB(0, 200, 35);
    }
    if (gChestCount > 0) {
        leds[chestPixel(gChestCount - 1)] = CRGB(255, 255, 255);
    }

    // Segment 3: Left Arm = Bright Red (white boundary dot at end)
    for (uint16_t i = 0; i < gLeftCount; ++i) {
        leds[leftArmPixel(i)] = CRGB(220, 15, 15);
    }
    if (gLeftCount > 0) {
        leds[leftArmPixel(gLeftCount - 1)] = CRGB(255, 255, 255);
    }

    // Segment 4: Lower Left Armpit Tail = Magenta / Purple
    uint16_t ts = tailStart();
    for (uint16_t i = ts; i < gTotalLeds && i < MAX_STRIP_LEDS; ++i) {
        leds[i] = CRGB(150, 0, 190);
    }

    FastLED.show();
}

static void renderCalibrationProbe(uint32_t nowMs) {
    fill_solid(leds, MAX_STRIP_LEDS, CRGB::Black);
    uint16_t target = (gCalIndex < MAX_STRIP_LEDS) ? gCalIndex : (uint16_t)(MAX_STRIP_LEDS - 1);

    // Soft cyan trail from LED 0 up to target-1 with golden 10-LED ruler tick marks for easy visual counting!
    for (uint16_t i = 0; i < target; ++i) {
        if ((i % 50) == 0) {
            leds[i] = CRGB(255, 140, 0);     // Every 50th LED = bright orange milestone
        } else if ((i % 10) == 0) {
            leds[i] = CRGB(120, 95, 0);      // Every 10th LED = gold ruler tick
        } else {
            leds[i] = CRGB(0, 45, 70);       // Soft cyan fill
        }
    }

    // Pulsing bright white pointer beacon at the exact selected index (plus red neighbors if nearby)
    uint8_t pulse = beatsin8(90, 175, 255);
    leds[target] = CRGB(pulse, pulse, pulse);
    if (target + 1 < MAX_STRIP_LEDS) {
        leds[target + 1] = CRGB(120, 0, 0);  // Red leading dot right after the cut point
    }

    FastLED.show();
    (void)nowMs;
}

// ======================= COMMAND PARSER =======================
static void startFx(uint8_t kind, uint32_t durationMs, uint8_t intensity) {
    gDisplayMode  = MODE_NORMAL;
    gActiveFx     = (FxKind)kind;
    gFxStartMs    = millis();
    gFxDurationMs = durationMs;
    gFxIntensity  = intensity;
}

static void parseCommand(const char* line) {
    if (strcmp(line, "OFF") == 0) {
        gDisplayMode = MODE_OFF;
        gActiveFx    = FX_NONE;
        gLeftFill    = 0;
        gRightFill   = 0;
        gLeftSmooth  = 0.0f;
        gRightSmooth = 0.0f;
        clearEntireStrip();
        Serial.println("[LED] ALL 300 LEDs OFF");
        return;
    }
    if (strncmp(line, "ALL", 3) == 0) {
        int bri = 75;
        if (line[3] == ' ' || line[3] == ',') {
            bri = atoi(line + 4);
        }
        gSolidBri    = (uint8_t)constrain(bri, 5, 99);
        gDisplayMode = MODE_ALL_SOLID;
        gActiveFx    = FX_NONE;
        Serial.printf("[LED] ALL %u LEDs ON (bri=%u%%)\n", gTotalLeds, gSolidBri);
        return;
    }
    if (strncmp(line, "TOT ", 4) == 0) {
        int tot = atoi(line + 4);
        if (tot >= 1 && tot <= MAX_STRIP_LEDS) {
            gTotalLeds = (uint16_t)tot;
            clearEntireStrip();
            Serial.printf("[TOT] Active strip length = %u / %u LEDs\n", gTotalLeds, MAX_STRIP_LEDS);
        }
        return;
    }
    if (strncmp(line, "CAL ", 4) == 0) {
        int idx = atoi(line + 4);
        gCalIndex    = (uint16_t)constrain(idx, 0, (int)(MAX_STRIP_LEDS - 1));
        gDisplayMode = MODE_CAL_PROBE;
        gActiveFx    = FX_NONE;
        Serial.printf("[CAL] Beacon at LED #%u\n", gCalIndex);
        return;
    }
    if (strcmp(line, "SHOW") == 0) {
        gDisplayMode = MODE_SHOW_SEGMENTS;
        gActiveFx    = FX_NONE;
        renderSegmentMap();
        Serial.printf("[SHOW] Waist=%u Right=%u Chest=%u Left=%u Tail=%u (Total=%u)\n",
                      gWaistCount, gRightCount, gChestCount, gLeftCount, tailCount(), gTotalLeds);
        return;
    }
    if (strcmp(line, "TEST") == 0) {
        startFx(FX_TEST_SEGMENTS, 4000, 99);
        return;
    }
    if (strncmp(line, "SEG ", 4) == 0) {
        int w = 0, r = 0, c = 0, l = 0;
        if (sscanf(line + 4, "%d,%d,%d,%d", &w, &r, &c, &l) == 4) {
            if (w >= 0 && r >= 1 && c >= 0 && l >= 1 && (w + r + c + l) <= MAX_STRIP_LEDS) {
                gRightFirst = true;
                gWaistCount = (uint16_t)w;
                gRightCount = (uint16_t)r;
                gChestCount = (uint16_t)c;
                gLeftCount  = (uint16_t)l;
                gRevLeft    = false;
                if ((uint16_t)(w + r + c + l) > gTotalLeds) {
                    gTotalLeds = (uint16_t)(w + r + c + l);
                }
                clearEntireStrip();
                if (gDisplayMode == MODE_SHOW_SEGMENTS) {
                    renderSegmentMap();
                }
                Serial.printf("[SEG] Waist=%u Right=%u Chest=%u Left=%u Tail=%u (Total=%u)\n",
                              gWaistCount, gRightCount, gChestCount, gLeftCount, tailCount(), gTotalLeds);
            }
        }
        return;
    }
    if (strncmp(line, "CFG ", 4) == 0) {
        int l = 0, c = 0, r = 0, rev = 1;
        if (sscanf(line + 4, "%d,%d,%d,%d", &l, &c, &r, &rev) >= 3) {
            if (l >= 1 && c >= 0 && r >= 1 && (l + c + r) <= MAX_STRIP_LEDS) {
                gRightFirst = false;
                gWaistCount = 0;
                gLeftCount  = (uint16_t)l;
                gChestCount = (uint16_t)c;
                gRightCount = (uint16_t)r;
                gRevLeft    = (rev != 0);
                gTotalLeds  = (uint16_t)(l + c + r);
                clearEntireStrip();
                Serial.printf("[CFG] Legacy Left=%u Chest=%u Right=%u RevL=%d (Total=%u)\n",
                              gLeftCount, gChestCount, gRightCount, (int)gRevLeft, gTotalLeds);
            }
        }
        return;
    }
    if (line[0] == 'L' && line[1] >= '0' && line[1] <= '9') {
        gDisplayMode = MODE_NORMAL;
        gLeftFill = (uint16_t)constrain(atoi(line + 1), 0, (int)gLeftCount);
        return;
    }
    if (line[0] == 'R' && line[1] >= '0' && line[1] <= '9') {
        gDisplayMode = MODE_NORMAL;
        gRightFill = (uint16_t)constrain(atoi(line + 1), 0, (int)gRightCount);
        return;
    }
    if (line[0] == 'S' && line[1] >= '0' && line[1] <= '9') {
        int l = 0, r = 0, e = 0, pal = 0, beat = 0;
        if (sscanf(line + 1, "%d,%d,%d,%d,%d", &l, &r, &e, &pal, &beat) == 5) {
            gDisplayMode = MODE_NORMAL;
            gLeftFill  = (uint16_t)constrain(l, 0, (int)gLeftCount);
            gRightFill = (uint16_t)constrain(r, 0, (int)gRightCount);
            gEnergy    = (uint8_t)constrain(e, 0, 99);
            gPaletteId = (uint8_t)constrain(pal, 0, 9);
            if (beat) {
                gBeatPulse = 1.0f;
                gBeatCount++;
            }
        }
        return;
    }
    if (strncmp(line, "FX ", 3) == 0) {
        char code[4] = {0};
        int lvl = 90;
        if (sscanf(line + 3, "%2s,%d", code, &lvl) >= 1) {
            uint8_t inten = (uint8_t)constrain(lvl, 10, 99);
            if      (strcmp(code, "PL") == 0) startFx(FX_PUNCH_L,      340, inten);
            else if (strcmp(code, "PR") == 0) startFx(FX_PUNCH_R,      340, inten);
            else if (strcmp(code, "WL") == 0) startFx(FX_WAVE_LR,      780, inten);
            else if (strcmp(code, "WR") == 0) startFx(FX_WAVE_RL,      780, inten);
            else if (strcmp(code, "UP") == 0) startFx(FX_RISE_UP,     1200, inten);
            else if (strcmp(code, "DR") == 0) startFx(FX_DROP_BURST,   520, inten);
            else if (strcmp(code, "XC") == 0) startFx(FX_XCROSS_CUT,   900, inten);
            else if (strcmp(code, "FR") == 0) startFx(FX_FREEZE_ICE,   950, inten);
            else if (strcmp(code, "KL") == 0) startFx(FX_STOMP_L,      300, inten);
            else if (strcmp(code, "KR") == 0) startFx(FX_STOMP_R,      300, inten);
            else if (strcmp(code, "SD") == 0) startFx(FX_SQUAT_DIVE,   700, inten);
            else if (strcmp(code, "CU") == 0) startFx(FX_CUSTOM_BLOOM, 820, inten);
        }
    }
}

// ======================= 60 FPS STUDIO RENDERER (300 LEDs) =======================
static void renderFrame(uint32_t nowMs) {
    if (gDisplayMode == MODE_OFF) return;

    if (gDisplayMode == MODE_CAL_PROBE) {
        renderCalibrationProbe(nowMs);
        return;
    }

    if (gDisplayMode == MODE_SHOW_SEGMENTS) {
        renderSegmentMap();
        return;
    }

    if (gDisplayMode == MODE_ALL_SOLID) {
        uint8_t v = (uint8_t)constrain((int)(gSolidBri * 2.55f), 12, 255);
        fill_solid(leds, MAX_STRIP_LEDS, CRGB::Black);
        for (uint16_t i = 0; i < gTotalLeds && i < MAX_STRIP_LEDS; ++i) {
            leds[i] = CHSV((uint8_t)((i * 255UL) / max((uint16_t)1, gTotalLeds) + (nowMs / 40)), 180, v);
        }
        FastLED.show();
        return;
    }

    uint16_t nTotal = gTotalLeds;
    CRGB primary, secondary, tertiary, accent;
    styleColors(gPaletteId, nowMs, primary, secondary, tertiary, accent);

    // 1. Timed calibration test pattern override
    if (gActiveFx == FX_TEST_SEGMENTS) {
        if (nowMs - gFxStartMs >= gFxDurationMs) {
            gActiveFx = FX_NONE;
        } else {
            renderSegmentMap();
            return;
        }
    }

    // Crisp fade across ALL 300 LEDs so beats hit with huge visual punch and vivid trails
    fadeToBlackBy(leds, MAX_STRIP_LEDS, 78);

    // 2. Base Layer — HARD-BEATING VIBRANT CHEST RHYTHM REACTOR + WAIST BEAT BAR!
    // Rotates active beat color every beat (primary -> secondary -> tertiary -> accent) so every beat pops!
    CRGB beatHue = (gBeatCount % 4 == 0) ? primary
                 : (gBeatCount % 4 == 1) ? secondary
                 : (gBeatCount % 4 == 2) ? tertiary
                 : accent;
    float eNorm = gEnergy / 99.0f;
    float punch = gBeatPulse * gBeatPulse; // Sharp exponential visual thump on beat onset!

    if (gChestCount > 0) {
        float chestCenter = (gChestCount - 1) * 0.5f;
        // Shockwave expands rapidly outward from chest center on every beat (0.0 -> 1.0)
        float wavePos = 1.0f - gBeatPulse;
        uint8_t baseBri = (uint8_t)constrain((int)(22.0f + 95.0f * eNorm), 18, 130);

        for (uint16_t i = 0; i < gChestCount; ++i) {
            float distNorm = (gChestCount > 1) ? (fabsf((float)i - chestCenter) / (chestCenter + 0.5f)) : 0.0f;
            // Live flowing 4-color gradient along the chest diagonal
            uint8_t gradT = (uint8_t)((uint32_t)i * 255UL / max((uint16_t)1, gChestCount) + (nowMs / 14));
            CRGB c = paletteGradient4(gradT, primary, secondary, tertiary, accent);
            c.nscale8_video(baseBri);

            // Hard rhythm slam: pure saturated color burst + outward traveling shockwave ring (zero white washout!)
            if (gBeatPulse > 0.04f) {
                float ringDist = fabsf(distNorm - wavePos * 1.15f);
                float ringGlow = max(0.0f, 1.0f - ringDist * 2.6f);
                CRGB slam = blend(beatHue, accent, (uint8_t)(punch * 90.0f));
                uint8_t slamBri = (uint8_t)constrain((int)((175.0f * punch + 145.0f * ringGlow * gBeatPulse)), 0, 255);
                slam.nscale8_video(slamBri);
                c = blend(c, slam, (uint8_t)constrain((int)(180.0f * gBeatPulse), 0, 240));
            }
            // Subtle mirrorball sparkle on Disco / Remix / High energy
            if ((gPaletteId == 1 || gPaletteId == 8 || gBeatPulse > 0.65f) && random8() < 32) {
                c += accent;
            }
            leds[chestPixel(i)] = c;
        }
    }
    if (gRightFirst) {
        // Waist lead-in pumps upward toward the shoulder in tight rhythm with the chest beat!
        uint16_t waistLit = (uint16_t)constrain(
            (int)((0.22f + 0.38f * eNorm + 0.45f * gBeatPulse) * (float)gWaistCount),
            1,
            (int)gWaistCount
        );
        uint8_t waistBri = (uint8_t)constrain((int)(35.0f + 100.0f * eNorm + 135.0f * punch), 28, 255);
        for (uint16_t i = 0; i < waistLit && i < nTotal; ++i) {
            uint8_t gradT = (uint8_t)((uint32_t)i * 255UL / max((uint16_t)1, gWaistCount) + (nowMs / 18));
            CRGB wCol = paletteGradient4(gradT, tertiary, primary, secondary, accent);
            if (punch > 0.4f) {
                wCol = blend(wCol, beatHue, (uint8_t)(punch * 160.0f));
            }
            wCol.nscale8_video(waistBri);
            leds[i] = wCol;
        }
        uint16_t ts = tailStart();
        for (uint16_t i = ts; i < nTotal && i < MAX_STRIP_LEDS; ++i) {
            CRGB tCol = beatHue;
            tCol.nscale8_video(waistBri);
            leds[i] = tCol;
        }
    }
    gBeatPulse *= 0.83f; // Punchy ~135ms rhythmic thump decay at 60 FPS

    // 3. Base Layer — Vivid 4-Color Flowing Sleeve Waves on Both Arms + Bright Leading Tip
    float prevL = gLeftSmooth;
    float prevR = gRightSmooth;
    gLeftVel  = gLeftVel  * 0.70f + ((float)gLeftFill  - gLeftSmooth)  * 0.24f;
    gRightVel = gRightVel * 0.70f + ((float)gRightFill - gRightSmooth) * 0.24f;
    gLeftSmooth  = constrain(gLeftSmooth  + gLeftVel,  0.0f, (float)gLeftCount);
    gRightSmooth = constrain(gRightSmooth + gRightVel, 0.0f, (float)gRightCount);
    float speedL = fabsf(gLeftSmooth - prevL);
    float speedR = fabsf(gRightSmooth - prevR);

    uint8_t armBri = (uint8_t)constrain((int)(95.0f + 140.0f * eNorm + 40.0f * punch), 80, 255);
    uint8_t idleBreath = (gEnergy < 16) ? beatsin8(24, 24, 72) : 0;
    uint8_t flowShift = (uint8_t)(nowMs / 20);

    for (uint16_t i = 0; i < gLeftCount; ++i) {
        if ((float)i <= gLeftSmooth) {
            float distFromTip = gLeftSmooth - (float)i;
            float edge = constrain(distFromTip, 0.0f, 1.0f);
            uint8_t grad = (uint8_t)((uint32_t)i * 255UL / max((uint16_t)1, gLeftCount) + flowShift);
            uint8_t ripple = (uint8_t)constrain((int)(speedL * 65.0f * (0.5f + 0.5f * sinf((float)i * 0.30f - nowMs * 0.025f))), 0, 95);
            CRGB c = paletteGradient4(grad, primary, secondary, tertiary, accent);
            // Bright saturated accent tip at the crest of the arm fill (no white washout)
            if (distFromTip < 3.5f && gLeftSmooth > 2.0f) {
                c = blend(c, accent, (uint8_t)((1.0f - distFromTip / 3.5f) * 185.0f));
            }
            c.nscale8_video((uint8_t)constrain((int)((armBri + ripple) * edge), 0, 255));
            leds[leftArmPixel(i)] += c;
        } else if (idleBreath > 0 && i < 8) {
            CRGB ember = paletteGradient4((uint8_t)(i * 30 + flowShift), primary, secondary, tertiary, accent);
            ember.nscale8_video(idleBreath / (i + 1));
            leds[leftArmPixel(i)] += ember;
        }
    }
    for (uint16_t i = 0; i < gRightCount; ++i) {
        if ((float)i <= gRightSmooth) {
            float distFromTip = gRightSmooth - (float)i;
            float edge = constrain(distFromTip, 0.0f, 1.0f);
            // Offset right arm phase by +128 so Left & Right arms glow in lush complementary colors of the style!
            uint8_t grad = (uint8_t)((uint32_t)i * 255UL / max((uint16_t)1, gRightCount) + flowShift + 128);
            uint8_t ripple = (uint8_t)constrain((int)(speedR * 65.0f * (0.5f + 0.5f * sinf((float)i * 0.30f - nowMs * 0.025f))), 0, 95);
            CRGB c = paletteGradient4(grad, secondary, tertiary, accent, primary);
            if (distFromTip < 3.5f && gRightSmooth > 2.0f) {
                c = blend(c, accent, (uint8_t)((1.0f - distFromTip / 3.5f) * 185.0f));
            }
            c.nscale8_video((uint8_t)constrain((int)((armBri + ripple) * edge), 0, 255));
            leds[rightArmPixel(i)] += c;
        } else if (idleBreath > 0 && i < 8) {
            CRGB ember = paletteGradient4((uint8_t)(i * 30 + flowShift + 128), secondary, tertiary, accent, primary);
            ember.nscale8_video(idleBreath / (i + 1));
            leds[rightArmPixel(i)] += ember;
        }
    }

    // 4. Overlay Layer — Active Choreography Event FX (scaled cleanly for up to 300 LEDs)
    if (gActiveFx != FX_NONE) {
        uint32_t elapsed = nowMs - gFxStartMs;
        if (elapsed >= gFxDurationMs) {
            gActiveFx = FX_NONE;
        } else {
            float prog = (float)elapsed / (float)gFxDurationMs;
            uint8_t fxBri = (uint8_t)constrain((int)(gFxIntensity * 2.55f * (1.0f - 0.35f * prog)), 40, 255);
            float cometSpan = max(5.0f, (float)max(gLeftCount, gRightCount) * 0.12f);

            switch (gActiveFx) {
                case FX_PUNCH_L: {
                    float head = prog * max(1, (int)gLeftCount - 1);
                    for (uint16_t i = 0; i < gLeftCount; ++i) {
                        float d = fabsf((float)i - head);
                        if (d < cometSpan) {
                            CRGB c = blend(CRGB::White, primary, (uint8_t)((d / cometSpan) * 230.0f));
                            c.nscale8_video((uint8_t)(fxBri * (1.0f - d / cometSpan)));
                            leds[leftArmPixel(i)] += c;
                        }
                    }
                    break;
                }
                case FX_PUNCH_R: {
                    float head = prog * max(1, (int)gRightCount - 1);
                    for (uint16_t i = 0; i < gRightCount; ++i) {
                        float d = fabsf((float)i - head);
                        if (d < cometSpan) {
                            CRGB c = blend(CRGB::White, accent, (uint8_t)((d / cometSpan) * 230.0f));
                            c.nscale8_video((uint8_t)(fxBri * (1.0f - d / cometSpan)));
                            leds[rightArmPixel(i)] += c;
                        }
                    }
                    break;
                }
                case FX_WAVE_LR:
                case FX_WAVE_RL: {
                    // Traveling wave across the ENTIRE 300-LED strip
                    bool forward = gRightFirst ? (gActiveFx == FX_WAVE_RL) : (gActiveFx == FX_WAVE_LR);
                    float pos = forward ? (prog * max(1, (int)nTotal - 1)) : ((1.0f - prog) * max(1, (int)nTotal - 1));
                    float span = max(8.0f, nTotal * 0.10f);
                    for (uint16_t p = 0; p < nTotal; ++p) {
                        float d = fabsf((float)p - pos);
                        if (d < span) {
                            CRGB c = CHSV((uint8_t)(p * 2 + elapsed / 3), 200, (uint8_t)(fxBri * (1.0f - d / span)));
                            leds[p] += c;
                        }
                    }
                    break;
                }
                case FX_RISE_UP: {
                    uint16_t reachL = (uint16_t)(prog * gLeftCount);
                    uint16_t reachR = (uint16_t)(prog * gRightCount);
                    for (uint16_t i = 0; i < reachL; ++i) {
                        leds[leftArmPixel(i)] += CHSV((uint8_t)(140 + i * 2), 180, fxBri / 2);
                    }
                    for (uint16_t i = 0; i < reachR; ++i) {
                        leds[rightArmPixel(i)] += CHSV((uint8_t)(140 + i * 2), 180, fxBri / 2);
                    }
                    break;
                }
                case FX_DROP_BURST: {
                    if (prog < 0.18f) {
                        fill_solid(leds, nTotal, CRGB(fxBri, fxBri, fxBri));
                    } else {
                        float ring = (prog - 0.18f) / 0.82f;
                        uint16_t idxL = (uint16_t)(ring * max(1, (int)gLeftCount - 1));
                        uint16_t idxR = (uint16_t)(ring * max(1, (int)gRightCount - 1));
                        for (int k = -2; k <= 2; ++k) {
                            if ((int)idxL + k >= 0 && (int)idxL + k < (int)gLeftCount)
                                leds[leftArmPixel((uint16_t)((int)idxL + k))] = CRGB::White;
                            if ((int)idxR + k >= 0 && (int)idxR + k < (int)gRightCount)
                                leds[rightArmPixel((uint16_t)((int)idxR + k))] = CRGB::White;
                        }
                    }
                    break;
                }
                case FX_XCROSS_CUT: {
                    uint8_t pulse = beatsin8(90, 40, 210);
                    for (uint16_t i = 0; i < gChestCount; ++i) {
                        leds[chestPixel(i)] = CRGB((pulse * 3) / 5, 10, pulse);
                    }
                    break;
                }
                case FX_FREEZE_ICE: {
                    for (uint8_t s = 0; s < 4; ++s) {
                        if (random8() < 180) {
                            leds[random16(nTotal)] += CRGB(200, 245, 255);
                        }
                    }
                    break;
                }
                case FX_STOMP_L:
                case FX_STOMP_R: {
                    CRGB boom = (gActiveFx == FX_STOMP_R) ? primary : secondary;
                    boom.nscale8_video(fxBri);
                    for (uint16_t i = 0; i < gChestCount; ++i) leds[chestPixel(i)] += boom;
                    uint16_t shSpan = min((uint16_t)16, (gActiveFx == FX_STOMP_R) ? gRightCount : gLeftCount);
                    for (uint16_t i = 0; i < shSpan; ++i) {
                        if (gActiveFx == FX_STOMP_R) leds[rightArmPixel(i)] += boom;
                        else                         leds[leftArmPixel(i)]  += boom;
                    }
                    break;
                }
                case FX_SQUAT_DIVE: {
                    float inv = 1.0f - prog;
                    uint16_t posL = (uint16_t)(inv * max(1, (int)gLeftCount - 1));
                    uint16_t posR = (uint16_t)(inv * max(1, (int)gRightCount - 1));
                    CRGB deep = CRGB(10, 95, 255);
                    deep.nscale8_video(fxBri);
                    for (uint16_t i = 0; i < gChestCount; ++i) leds[chestPixel(i)] += CRGB(0, 45, fxBri);
                    leds[leftArmPixel(posL)] += deep;
                    leds[rightArmPixel(posR)] += deep;
                    break;
                }
                case FX_CUSTOM_BLOOM: {
                    for (uint16_t p = 0; p < nTotal; ++p) {
                        uint8_t wave = sin8((uint8_t)(p * 8 - elapsed / 2));
                        leds[p] += CHSV((uint8_t)(p * 3 + elapsed / 3), 230, scale8(wave, fxBri));
                    }
                    break;
                }
                default:
                    break;
            }
        }
    }

    FastLED.show();
}

// ======================= USB SERIAL READER (PROTOBOARD BENCH TEST) =======================
static char   gSerAccum[CMD_MAX_CHARS];
static size_t gSerAccumLen = 0;

static void pollUsbSerial() {
    while (Serial.available() > 0) {
        char c = (char)Serial.read();
        if (c == '\r') continue;
        if (c == '\n') {
            enqueueLine(gSerAccum, gSerAccumLen);
            gSerAccumLen = 0;
        } else if (gSerAccumLen + 1 < CMD_MAX_CHARS) {
            gSerAccum[gSerAccumLen++] = c;
        }
    }
}

// ======================= ARDUINO SETUP & LOOP =======================
void setup() {
    Serial.begin(115200);
    delay(150);
    Serial.println("\n=== CV-DAW Wearable LED Shirt (300 WS2812 LEDs, BLE NUS + GPIO 13) ===");

    // Initialize full 5m / 300-LED WS2812 strip with 1.6A hardware-safe power cap for 5V 2A power banks!
    FastLED.addLeds<WS2812B, LED_DATA_PIN, GRB>(leds, MAX_STRIP_LEDS).setCorrection(TypicalLEDStrip);
    FastLED.setMaxPowerInVoltsAndMilliamps(5, MAX_POWER_MILLIAMPS);
    clearEntireStrip();

    // Initialize BLE Low Energy Nordic UART Service (NUS)
    BLEDevice::init(BLE_DEVICE_NAME);
    gBleServer = BLEDevice::createServer();
    gBleServer->setCallbacks(new ShirtServerCallbacks());

    BLEService* pService = gBleServer->createService(NUS_SERVICE_UUID);
    BLECharacteristic* pRxChar = pService->createCharacteristic(
        NUS_RX_CHAR_UUID,
        BLECharacteristic::PROPERTY_WRITE | BLECharacteristic::PROPERTY_WRITE_NR
    );
    pRxChar->setCallbacks(new NusRxCallbacks());

    BLECharacteristic* pTxChar = pService->createCharacteristic(
        NUS_TX_CHAR_UUID,
        BLECharacteristic::PROPERTY_NOTIFY
    );
    pTxChar->addDescriptor(new BLE2902());

    pService->start();
    BLEAdvertising* pAdvertising = BLEDevice::getAdvertising();
    pAdvertising->addServiceUUID(NUS_SERVICE_UUID);
    pAdvertising->setScanResponse(true);
    pAdvertising->setMinPreferred(0x06);  // Fast BLE connection interval (~7.5-15 ms latency)
    BLEDevice::startAdvertising();

    Serial.printf("[READY] Advertising BLE as '%s' (%u LEDs max, 1600 mA limit). Listening on BLE + Serial 115200.\n",
                  BLE_DEVICE_NAME, MAX_STRIP_LEDS);
    // Brief startup segment preview so you verify all 300 LEDs & GPIO 13 immediately on boot!
    startFx(FX_TEST_SEGMENTS, 1800, 80);
}

static uint32_t gLastFrameMs = 0;

void loop() {
    pollUsbSerial();

    char cmd[CMD_MAX_CHARS];
    while (dequeueLine(cmd)) {
        parseCommand(cmd);
    }

    uint32_t now = millis();
    if (now - gLastFrameMs >= 16) { // ~60 FPS (300 WS2812 LEDs = 9.0 ms wire time + 7 ms BLE headroom)
        gLastFrameMs = now;
        renderFrame(now);
    }
}
