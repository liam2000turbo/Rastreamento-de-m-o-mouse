"""Mão Mouse - controla o mouse do Windows com a mão (estilo Kinect).
Pinça polegar+indicador = clique/arrastar | polegar+médio = botão direito
Tecla Q ou ESC na janela da câmera = sair."""
import cv2, math, time
import mediapipe as mp
import pyautogui

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0
SW, SH = pyautogui.size()
MARGIN = 0.18          # zona ativa da câmera (alcança as bordas sem esticar o braço)
PINCH = 0.28           # sensibilidade da pinça (menor = mais difícil)

hands = mp.solutions.hands.Hands(max_num_hands=1, model_complexity=0,
                                 min_detection_confidence=0.6, min_tracking_confidence=0.6)
draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)
sx, sy = SW / 2, SH / 2
down = False
right_down = False

def dist(a, b): return math.hypot(a.x - b.x, a.y - b.y)

while True:
    ok, frame = cap.read()
    if not ok: break
    frame = cv2.flip(frame, 1)
    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if res.multi_hand_landmarks:
        h = res.multi_hand_landmarks[0]
        l = h.landmark
        px = (l[0].x + l[5].x + l[9].x + l[17].x) / 4   # centro da palma
        py = (l[0].y + l[5].y + l[9].y + l[17].y) / 4
        nx = min(1, max(0, (px - MARGIN) / (1 - 2 * MARGIN))) * SW
        ny = min(1, max(0, (py - MARGIN) / (1 - 2 * MARGIN))) * SH
        d = math.hypot(nx - sx, ny - sy) / SW
        a = min(0.6, 0.12 + d * 4)                       # suavização adaptativa
        sx += (nx - sx) * a; sy += (ny - sy) * a
        pyautogui.moveTo(sx, sy)

        size = dist(l[0], l[9]) or 0.2
        pinch = dist(l[4], l[8]) / size < PINCH
        rpinch = dist(l[4], l[12]) / size < PINCH
        if pinch and not down: pyautogui.mouseDown(); down = True
        if not pinch and down: pyautogui.mouseUp(); down = False
        if rpinch and not right_down: pyautogui.click(button="right"); right_down = True
        if not rpinch: right_down = False
        draw.draw_landmarks(frame, h, mp.solutions.hands.HAND_CONNECTIONS)
    elif down:
        pyautogui.mouseUp(); down = False
    cv2.imshow("Mao Mouse (Q para sair)", cv2.resize(frame, (480, 360)))
    k = cv2.waitKey(1) & 0xFF
    if k in (ord("q"), 27): break

cap.release(); cv2.destroyAllWindows()
