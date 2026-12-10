HAND = True   # False = screen only, no servos
import sys, time, random
sys.path.insert(0, '/home/rpszero/rps-hand-glove/pi')
from display.oled import Oled
from PIL import Image, ImageDraw, ImageFont
F = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
o = Oled('ssd1306')
WIN = ['LOLLL', 'TOO SLOW', 'EZ', 'READ YOU', 'CALLED IT', 'SKILL ISSUE', 'GG NO RE', 'PREDICTABLE']
BEATS = {'rock': 'paper', 'paper': 'scissors', 'scissors': 'rock'}

def canvas():
    img = Image.new('1', (128, 64)); d = ImageDraw.Draw(img); d.fontmode = '1'
    return img, d

def fit(d, text, maxsize, maxw=124):
    s = maxsize
    while s > 10 and d.textlength(text, font=ImageFont.truetype(F, s)) > maxw: s -= 2
    return ImageFont.truetype(F, s), s

def say(text, size=30, small=None):
    img, d = canvas()
    f, s = fit(d, text, size)
    y = (64 - s) // 2 - (8 if small else 0)
    d.text(((128 - d.textlength(text, font=f)) // 2, y), text, font=f, fill=255)
    if small:
        g = ImageFont.truetype(F, 11)
        d.text(((128 - d.textlength(small, font=g)) // 2, 50), small, font=g, fill=255)
    o.show(img)

def face(squint):
    img, d = canvas()
    d.line((28, 8, 54, 17), fill=255, width=3)
    d.line((100, 8, 74, 17), fill=255, width=3)
    if squint:
        d.line((36, 25, 52, 25), fill=255, width=3)
        d.line((76, 25, 92, 25), fill=255, width=3)
    else:
        d.ellipse((38, 21, 50, 30), outline=255, width=2)
        d.ellipse((78, 21, 90, 30), outline=255, width=2)
        d.ellipse((42, 24, 46, 28), fill=255)
        d.ellipse((82, 24, 86, 28), fill=255)
    d.arc((22, 14, 106, 60), 20, 160, fill=255, width=3)
    d.line((32, 44, 96, 44), fill=255, width=2)
    for x in range(40, 96, 10):
        d.line((x, 44, x, 52), fill=255, width=1)
    o.show(img)

def evil(seconds):
    t = time.time()
    while time.time() - t < seconds:
        face(False); time.sleep(0.8); face(True); time.sleep(0.4)

if HAND:
    from control.real_hand import RealHand
    h = RealHand(); h.start(); h.ready_pose()
evil(3)
score, last = 0, None
for r in range(5):
    for word in ('ROCK', 'PAPER', 'SCISSORS'):
        say(word)
        if HAND: h.pump(0.3)
        time.sleep(0.6)
    you = random.choice(list(BEATS)); me = BEATS[you]
    say('SHOOT!')
    if HAND: h.shoot(); h.throw(me)
    time.sleep(0.4); say(me.upper())
    time.sleep(1.0); score += 1
    line = random.choice([w for w in WIN if w != last]); last = line
    say(line, 30, f'HAND {score}  YOU 0'); print(f'round {r+1}: you {you}, hand {me} -> {line}')
    time.sleep(1.8)
    if HAND: h.ready_pose()
    evil(1.6)
say('GG', 40, f'HAND {score}  YOU 0'); time.sleep(2)
if HAND: h.safe_stop()
o.close(off=False)
