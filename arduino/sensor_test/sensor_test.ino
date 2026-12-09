/*
  E18 광센서 점검용 스케치 (검사 장치 코드와 별개)
  - 센서 상태가 바뀔 때마다 시각과 직전 상태 유지 시간을 출력한다.
  - 1초마다 현재 상태, 1초 동안 바뀐 횟수, (선택) + 레일 전압을 출력한다. 출력이 멈추면 보드나 USB 문제다.
  - 도착 LED(D3)가 센서 상태를 그대로 따라 켜진다. PC 없이도 눈으로 볼 수 있다.

  읽는 법
    - 손을 대지 않았는데 '1초간 변화'가 계속 생기면: 선이 헐겁거나 감지 거리 경계에 무언가 걸려 있다.
    - 선을 손으로 살짝 흔들 때 상태가 바뀌면: 그 선의 접촉 불량이다.
    - + 레일 전압이 4.5V보다 낮거나 0V로 떨어지면: 5V 선(아두이노 5V → 빵판 +)이 헐겁다.
      (이 값을 보려면 점퍼선 하나로 A0와 빵판 + 줄을 이어 준다. 안 이으면 의미 없는 값이 나온다.)
*/

const int PIN_SENSOR = 2;      // E18 신호선, INPUT_PULLUP
const int PIN_MIRROR_LED = 3;  // 도착 LED: 센서 상태를 그대로 따라 켠다
const int PIN_RAIL = A0;       // (선택) 빵판 + 레일 전압 확인용
const bool RAIL_WIRED = false; // A0를 + 레일에 이었으면 true로 바꾼다

// E18-D80NK는 감지하면 LOW를 낸다 (검사 코드의 SENSOR_ACTIVE_LEVEL과 같게 맞춘다).
const int SENSOR_ACTIVE_LEVEL = LOW;

const unsigned long REPORT_MS = 1000;   // 상태 요약을 출력하는 간격
const float ADC_TO_VOLT = 5.0 / 1023.0; // UNO의 10비트 ADC, 기준 전압 5V

bool lastDetected = false;
unsigned long lastChangeMs = 0;
unsigned long lastReportMs = 0;
unsigned int changesThisSecond = 0;

void setup() {
  pinMode(PIN_SENSOR, INPUT_PULLUP);
  pinMode(PIN_MIRROR_LED, OUTPUT);
  Serial.begin(9600);
  lastDetected = (digitalRead(PIN_SENSOR) == SENSOR_ACTIVE_LEVEL);
  lastChangeMs = millis();
  Serial.println("=== E18 sensor test start ===");
}

void printSummary(unsigned long now) {
  Serial.print("[");
  Serial.print(now / 1000.0, 1);
  Serial.print("s] state=");
  Serial.print(lastDetected ? "DETECTED" : "empty");
  Serial.print("  changes/1s=");
  Serial.print(changesThisSecond);
  if (RAIL_WIRED) {
    Serial.print("  rail+=");
    Serial.print(analogRead(PIN_RAIL) * ADC_TO_VOLT, 2);
    Serial.print("V");
  }
  Serial.println();
}

void loop() {
  unsigned long now = millis();
  bool detected = (digitalRead(PIN_SENSOR) == SENSOR_ACTIVE_LEVEL);
  digitalWrite(PIN_MIRROR_LED, detected ? HIGH : LOW);

  if (detected != lastDetected) {
    Serial.print("  -> ");
    Serial.print(detected ? "DETECTED" : "empty   ");
    Serial.print("  (previous state lasted ");
    Serial.print(now - lastChangeMs);
    Serial.println(" ms)");
    lastDetected = detected;
    lastChangeMs = now;
    changesThisSecond++;
  }

  if (now - lastReportMs >= REPORT_MS) {
    printSummary(now);
    lastReportMs = now;
    changesThisSecond = 0;
  }
}
