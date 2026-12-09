/*
  USB 단자 불량 판별 장치 - 아두이노 쪽
  - E18 광센서로 물체 도착을 감지해 파이썬에 DETECT를 보낸다.
  - 물체는 센서를 지나 카메라 쪽으로 가도 된다. 결과가 올 때까지 센서 값은 무시하고 기다린다.
  - 파이썬이 보낸 판정 번호(0~5) 또는 X에 따라 LED를 켠다.
  - 결과를 최소 RESULT_HOLD_MS 동안 보여 준 뒤, 센서 앞이 비어 있으면 CLEAR를 보내고 대기로 돌아간다.
  - 결과를 보여 주는 중에 다음 물체가 센서에 들어오면 기다리지 않고 바로 CLEAR → DETECT로 넘어간다.
  - 통신: USB 시리얼 9600bps, 메시지는 한 줄씩(끝에 \n).

  상태 흐름
    IDLE ──센서 감지──▶ WAITING_RESULT ──결과 수신(또는 시간 초과)──▶ SHOWING_RESULT
     ▲                       ▲                                           │
     │                       └──── 센서가 비었다가 다음 물체 감지 → CLEAR, DETECT
     └──────────── 최소 표시 시간 지남 + 센서 앞 비어 있음 → CLEAR ──────┘

  LED 규칙 (번호 / 2 = 종류, 번호 % 2 = 불량 여부)
    0 A_ok 노랑 켜짐   1 A_ng 노랑 깜빡임
    2 B_ok 초록 켜짐   3 B_ng 초록 깜빡임
    4 C_ok 파랑 켜짐   5 C_ng 파랑 깜빡임
    X      도착 LED 빠르게 깜빡임
*/

// ---------------- 핀 (문제지의 배선표) ----------------
const int PIN_SENSOR = 2;   // E18 신호선(검은 선), INPUT_PULLUP
const int PIN_ARRIVE = 3;   // 도착 LED
const int PIN_TYPE[3] = {4, 5, 6};   // 종류 LED: A, B, C

// E18-D80NK는 감지하면 LOW를 낸다. 물체를 뺄 때 DETECT가 나오면 센서 극성이 반대인 것이므로 HIGH로 바꾼다.
const int SENSOR_ACTIVE_LEVEL = LOW;

// ---------------- 시간 설정 (ms) ----------------
// 물체가 센서 앞을 지나가기만 해도 잡히도록 짧게 둔다. 잡음으로 잘못 감지되면 늘린다.
const unsigned long DETECT_STABLE_MS = 100;    // 이 시간 동안 계속 감지돼야 DETECT
const unsigned long CLEAR_STABLE_MS = 300;     // 이 시간 동안 계속 비어 있어야 CLEAR
// 물체가 이미 센서를 지나갔어도 결과를 볼 수 있게 최소한 이만큼은 LED를 켜 둔다.
// 다음 물체가 오면 이 시간을 기다리지 않으므로, 연속 검사 속도에는 영향이 없다.
const unsigned long RESULT_HOLD_MS = 2000;
// 파이썬의 탐색 제한 시간(기본 5초)보다 길게 둔다. 파이썬이 멈췄을 때 장치가 영원히 기다리지 않게 한다.
const unsigned long RESULT_TIMEOUT_MS = 8000;
const unsigned long NG_BLINK_MS = 400;         // 불량 깜빡임 간격
const unsigned long X_BLINK_MS = 100;          // 판정 불가일 때 도착 LED 빠른 깜빡임 간격

// ---------------- 상태 ----------------
enum State { IDLE, WAITING_RESULT, SHOWING_RESULT };
State state = IDLE;
unsigned long stateStartMs = 0;  // 지금 상태에 들어온 시각

int blinkPin = -1;               // 깜빡일 LED 핀 (-1이면 깜빡임 없음)
unsigned long blinkInterval = 0;
unsigned long lastBlinkMs = 0;
bool blinkOn = false;

bool rawDetected = false;        // 센서 원값 (true = 감지)
unsigned long rawChangedMs = 0;  // 원값이 마지막으로 바뀐 시각
// 결과 표시 중 센서가 한 번 비었는지. 비었다가 다시 감지돼야 '다음 물체'로 본다 (같은 물체로 두 번 판정하지 않게).
bool clearedSinceResult = false;

String rxLine = "";              // 시리얼로 받는 중인 한 줄

void enterState(State next) {
  state = next;
  stateStartMs = millis();
  clearedSinceResult = false;
}

void allLedsOff() {
  digitalWrite(PIN_ARRIVE, LOW);
  for (int i = 0; i < 3; i++) digitalWrite(PIN_TYPE[i], LOW);
  blinkPin = -1;
}

void startBlink(int pin, unsigned long interval) {
  blinkPin = pin;
  blinkInterval = interval;
  lastBlinkMs = millis();
  blinkOn = true;
  digitalWrite(pin, HIGH);
}

void updateBlink() {
  if (blinkPin < 0) return;
  if (millis() - lastBlinkMs >= blinkInterval) {
    lastBlinkMs = millis();
    blinkOn = !blinkOn;
    digitalWrite(blinkPin, blinkOn ? HIGH : LOW);
  }
}

// 파이썬이 보낸 판정을 LED로 표시한다. 알 수 없는 메시지면 false.
bool showResult(const String& msg) {
  if (msg == "X") {
    // 판정 불가: 종류 LED는 끄고 도착 LED를 빠르게 깜빡인다.
    for (int i = 0; i < 3; i++) digitalWrite(PIN_TYPE[i], LOW);
    startBlink(PIN_ARRIVE, X_BLINK_MS);
    return true;
  }
  if (msg.length() == 1 && msg[0] >= '0' && msg[0] <= '5') {
    int classId = msg[0] - '0';
    int typeIdx = classId / 2;          // 0=A, 1=B, 2=C
    bool isDefect = (classId % 2) == 1;
    int pin = PIN_TYPE[typeIdx];
    if (isDefect) {
      startBlink(pin, NG_BLINK_MS);
    } else {
      digitalWrite(pin, HIGH);
    }
    return true;
  }
  return false;
}

// 시리얼에서 한 줄을 다 받으면 처리한다. 결과를 기다리는 중에 온 것만 쓴다.
void readSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      rxLine.trim();
      if (state == WAITING_RESULT && showResult(rxLine)) enterState(SHOWING_RESULT);
      rxLine = "";
    } else if (rxLine.length() < 16) {
      rxLine += c;
    }
  }
}

// 센서 원값이 바뀐 시각을 기록해, 같은 값이 얼마나 유지됐는지 알 수 있게 한다.
void updateSensor() {
  bool nowDetected = (digitalRead(PIN_SENSOR) == SENSOR_ACTIVE_LEVEL);
  if (nowDetected != rawDetected) {
    rawDetected = nowDetected;
    rawChangedMs = millis();
  }
}

void sendDetect() {
  digitalWrite(PIN_ARRIVE, HIGH);
  Serial.println("DETECT");   // println은 끝에 \r\n을 붙인다. 파이썬에서 strip()으로 정리한다.
  enterState(WAITING_RESULT);
}

void sendClear() {
  allLedsOff();
  Serial.println("CLEAR");
}

void updateState() {
  unsigned long sensorStableFor = millis() - rawChangedMs;
  unsigned long inStateFor = millis() - stateStartMs;

  bool sensorOn = rawDetected && sensorStableFor >= DETECT_STABLE_MS;

  if (state == IDLE) {
    if (sensorOn) sendDetect();
  } else if (state == WAITING_RESULT) {
    // 물체가 센서를 지나 카메라 쪽에 있을 수 있으므로 센서 값으로 취소하지 않는다.
    if (inStateFor >= RESULT_TIMEOUT_MS) {
      showResult("X");            // 파이썬 응답이 없으면 판정 불가로 표시한다.
      enterState(SHOWING_RESULT);
    }
  } else {  // SHOWING_RESULT
    bool holdDone = inStateFor >= RESULT_HOLD_MS;
    bool sensorClear = !rawDetected && sensorStableFor >= CLEAR_STABLE_MS;
    // 잠깐 튀는 잡음으로 같은 물체를 다시 판정하지 않게, 비어 있는 상태도 잠시 유지돼야 인정한다.
    if (!rawDetected && sensorStableFor >= DETECT_STABLE_MS) clearedSinceResult = true;

    if (clearedSinceResult && sensorOn) {
      // 다음 물체가 들어왔다: 이전 결과를 끝내고 바로 새 검사를 시작한다.
      sendClear();
      sendDetect();
    } else if (holdDone && sensorClear) {
      sendClear();
      enterState(IDLE);
    }
  }
}

void setup() {
  pinMode(PIN_SENSOR, INPUT_PULLUP);
  pinMode(PIN_ARRIVE, OUTPUT);
  for (int i = 0; i < 3; i++) pinMode(PIN_TYPE[i], OUTPUT);
  allLedsOff();
  Serial.begin(9600);
  rawDetected = (digitalRead(PIN_SENSOR) == SENSOR_ACTIVE_LEVEL);
  rawChangedMs = millis();
  enterState(IDLE);
}

void loop() {
  updateSensor();
  readSerial();
  updateState();
  updateBlink();
}
