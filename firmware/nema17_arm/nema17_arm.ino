// 2R ARM — two NEMA 17 + two DRV8825 + Nano + (optional) two AS5600 joint encoders
// Host: RoboDyn Studio tab 9 "Live hardware" (or any serial terminal, 115200, newline-terminated)
//
// Wiring
//   Motor 1 (shoulder): DIR->D2, STEP->D3      Motor 2 (elbow): DIR->D4, STEP->D5
//   both DRV8825: RST+SLP->5V, EN/M0/M1/M2 unconnected (full step), Vref 0.60 V, 100 uF on VMOT
//   AS5600 joint 1: OUT->A0   AS5600 joint 2: OUT->A1   (VCC->5V, GND->GND, DIR->GND, SDA/SCL unused)
//
// Commands (host -> Nano)
//   V<s1>,<s2>          velocity jog, steps/s (needs repeating; 300 ms silence -> ramp to stop)
//   G<p1>,<p2>          go to absolute step position with accel profile, then HOLD (no timeout)
//   M<d1>,<d2>          relative move in steps, then HOLD
//   T<p1>,<p2>,<v1>,<v2> streamed trajectory point: position + feed-forward velocity (host sends every ~25 ms;
//                        300 ms silence -> ramp to stop and hold)
//   S                   stop (ramp down, hold)
//   Z / Z1 / Z2         set current position = 0 (both / one)
//   R<p1>,<p2>          re-sync step counters (e.g. from encoders)
//   F<vmax>,<acc>       point-to-point speed [steps/s] and acceleration [steps/s^2]
// Report (Nano -> host) every 50 ms:
//   P<p1>,<p2> S<s1>,<s2> E<a1>,<a2> M<mode>      mode 0 = velocity, 1 = position/hold, 2 = tracking

#include <AccelStepper.h>

const int DIR1 = 2, STEP1 = 3, DIR2 = 4, STEP2 = 5;
const int ENC1 = A0, ENC2 = A1;
const float HARD_MAX = 1200.0;        // absolute speed cap, steps/s
const float TRACK_KP = 8.0;           // tracking position gain, 1/s
const float TRACK_ACC = 4000.0;       // tracking speed-change limit, steps/s^2
const unsigned long TIMEOUT_MS = 300;

enum Mode { VEL = 0, POS = 1, TRK = 2 };
Mode mode = VEL;
AccelStepper m[2] = { AccelStepper(AccelStepper::DRIVER, STEP1, DIR1),
                      AccelStepper(AccelStepper::DRIVER, STEP2, DIR2) };
float vmax = 800.0, accel = 1500.0;
float tgtV[2] = {0, 0}, cur[2] = {0, 0}, trkP[2] = {0, 0}, trkV[2] = {0, 0};
unsigned long lastCmd = 0, lastRamp = 0, lastReport = 0;
char buf[48];
byte len = 0;

int parse(const char *s, float *out, int n) {
  int k = 0;
  char *end;
  while (k < n) {
    out[k] = strtod(s, &end);
    if (end == s) break;
    k++;
    s = end;
    if (*s == ',') s++; else break;
  }
  return k;
}

void enterPos() {
  if (mode != POS) {
    for (int i = 0; i < 2; i++) {
      m[i].setCurrentPosition(m[i].currentPosition());   // resets AccelStepper's internal speed state
      cur[i] = 0;
    }
    mode = POS;
  }
  for (int i = 0; i < 2; i++) { m[i].setMaxSpeed(vmax); m[i].setAcceleration(accel); }
}

void leavePos(Mode to) {
  if (mode == POS)
    for (int i = 0; i < 2; i++) cur[i] = m[i].speed();
  if (mode != to)
    for (int i = 0; i < 2; i++) m[i].setMaxSpeed(HARD_MAX);
  mode = to;
}

void handle() {
  buf[len] = 0;
  len = 0;
  float v[4];
  int n;
  switch (buf[0]) {
    case 'V':
      n = parse(buf + 1, v, 2);
      if (n < 1) return;
      if (n < 2) v[1] = 0;
      leavePos(VEL);
      tgtV[0] = constrain(v[0], -HARD_MAX, HARD_MAX);
      tgtV[1] = constrain(v[1], -HARD_MAX, HARD_MAX);
      lastCmd = millis();
      break;
    case 'G':
      if (parse(buf + 1, v, 2) < 2) return;
      enterPos();
      m[0].moveTo((long)v[0]); m[1].moveTo((long)v[1]);
      break;
    case 'M':
      if (parse(buf + 1, v, 2) < 2) return;
      enterPos();
      m[0].moveTo(m[0].targetPosition() + (long)v[0]);
      m[1].moveTo(m[1].targetPosition() + (long)v[1]);
      break;
    case 'T':
      if (parse(buf + 1, v, 4) < 4) return;
      leavePos(TRK);
      trkP[0] = v[0]; trkP[1] = v[1]; trkV[0] = v[2]; trkV[1] = v[3];
      lastCmd = millis();
      break;
    case 'S':
      leavePos(VEL);
      tgtV[0] = tgtV[1] = 0;
      lastCmd = 0;
      break;
    case 'Z':
      if (buf[1] == '1') m[0].setCurrentPosition(0);
      else if (buf[1] == '2') m[1].setCurrentPosition(0);
      else { m[0].setCurrentPosition(0); m[1].setCurrentPosition(0); }
      if (mode == POS) for (int i = 0; i < 2; i++) { m[i].setMaxSpeed(vmax); m[i].setAcceleration(accel); }
      break;
    case 'R':
      if (parse(buf + 1, v, 2) < 2) return;
      m[0].setCurrentPosition((long)v[0]); m[1].setCurrentPosition((long)v[1]);
      if (mode == POS) for (int i = 0; i < 2; i++) { m[i].setMaxSpeed(vmax); m[i].setAcceleration(accel); }
      break;
    case 'F':
      if (parse(buf + 1, v, 2) < 2) return;
      vmax = constrain(v[0], 10, HARD_MAX);
      accel = constrain(v[1], 10, 20000);
      if (mode == POS) for (int i = 0; i < 2; i++) { m[i].setMaxSpeed(vmax); m[i].setAcceleration(accel); }
      break;
    case '?':
      Serial.println(F("INFO nema17_arm v1 V/G/M/T/S/Z/R/F"));
      break;
  }
}

float ramp(float c, float t, float step) {
  if (c < t) return min(c + step, t);
  if (c > t) return max(c - step, t);
  return c;
}

void setup() {
  Serial.begin(115200);
  for (int i = 0; i < 2; i++) { m[i].setMinPulseWidth(3); m[i].setMaxSpeed(HARD_MAX); }
  Serial.println(F("READY ARM"));
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') handle();
    else if (c != '\r' && len < sizeof(buf) - 1) buf[len++] = c;
  }

  unsigned long now = millis();
  if (mode != POS && lastCmd != 0 && now - lastCmd > TIMEOUT_MS) {   // host went silent
    mode = VEL; tgtV[0] = tgtV[1] = 0; lastCmd = 0;
  }
  if (mode == VEL && lastCmd == 0) { tgtV[0] = tgtV[1] = 0; }

  if (mode == POS) {
    m[0].run();
    m[1].run();
  } else {
    if (now - lastRamp >= 2) {
      float dt = (now - lastRamp) / 1000.0;
      lastRamp = now;
      for (int i = 0; i < 2; i++) {
        float tgt, acc;
        if (mode == VEL) { tgt = tgtV[i]; acc = accel; }
        else {
          float pRef = trkP[i] + trkV[i] * (now - lastCmd) / 1000.0;   // extrapolate between host packets
          tgt = constrain(trkV[i] + TRACK_KP * (pRef - m[i].currentPosition()), -HARD_MAX, HARD_MAX);
          acc = TRACK_ACC;
        }
        cur[i] = ramp(cur[i], tgt, acc * dt);
        m[i].setSpeed(cur[i]);
      }
    }
    m[0].runSpeed();
    m[1].runSpeed();
  }

  if (now - lastReport >= 50) {
    lastReport = now;
    int s1 = (mode == POS) ? (int)m[0].speed() : (int)cur[0];
    int s2 = (mode == POS) ? (int)m[1].speed() : (int)cur[1];
    Serial.print('P'); Serial.print(m[0].currentPosition());
    Serial.print(','); Serial.print(m[1].currentPosition());
    Serial.print(F(" S")); Serial.print(s1);
    Serial.print(','); Serial.print(s2);
    Serial.print(F(" E")); Serial.print(analogRead(ENC1));
    Serial.print(','); Serial.print(analogRead(ENC2));
    Serial.print(F(" M")); Serial.println((int)mode);
  }
}
