# gen_receipts.py
"""
Generador robusto de recibos sintéticos.
Evita errores entre distintas versiones de Pillow al calcular tamaño de texto.
"""
import os
import random
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from faker import Faker

fake = Faker("es_ES")
OUT_DIR = "data/synthetic_receipts"
os.makedirs(OUT_DIR, exist_ok=True)

# Rutas posibles a fuentes (añade las tuyas si quieres)
POSSIBLE_FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",                # Linux
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "C:\\Windows\\Fonts\\arial.ttf",                                 # Windows
    "C:\\Windows\\Fonts\\Tahoma.ttf"
]
# Filtrar las que realmente existen
FONTS = [f for f in POSSIBLE_FONTS if os.path.exists(f)]

def get_text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont):
    """
    Devuelve (width, height) del texto usando el mejor método disponible
    (textbbox, textsize, font.getsize) para compatibilidad entre versiones.
    """
    # 1) try draw.textbbox (Pillow modernas)
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        return w, h
    except Exception:
        pass

    # 2) try draw.textsize (algunas versiones)
    try:
        ts = draw.textsize(text, font=font)
        # textsize devuelve (w,h)
        return ts
    except Exception:
        pass

    # 3) try font.getsize (fallback)
    try:
        gs = font.getsize(text)
        return gs
    except Exception:
        pass

    # 4) fallback conservador
    return (len(text) * 6, 10)

def random_background(w,h):
    # fondo blanco con ruido sutil
    bg = Image.new("RGB", (w,h), (255,255,255))
    draw = ImageDraw.Draw(bg)
    for _ in range(int(w*h*0.001)):  # puntitos de ruido
        x = random.randint(0,w-1); y = random.randint(0,h-1)
        gray = random.randint(245,255)
        draw.point((x,y), fill=(gray,gray,gray))
    return bg

def render_receipt(lines, filename, w=800, h=1000):
    img = random_background(w,h)
    draw = ImageDraw.Draw(img)

    # cargar fuentes (con fallback)
    if FONTS:
        font_path = random.choice(FONTS)
        try:
            title_font = ImageFont.truetype(font_path, 28)
            normal_font = ImageFont.truetype(font_path, 18)
            small_font = ImageFont.truetype(font_path, 14)
        except Exception:
            title_font = ImageFont.load_default()
            normal_font = ImageFont.load_default()
            small_font = ImageFont.load_default()
    else:
        title_font = ImageFont.load_default()
        normal_font = ImageFont.load_default()
        small_font = ImageFont.load_default()

    y = 30
    # header (merchant)
    draw.text((30, y), lines["merchant"], font=title_font, fill=(0,0,0))
    y += 40
    draw.text((30, y), f"Dirección: {lines['address']}", font=small_font, fill=(0,0,0))
    y += 20
    draw.text((30, y), f"TEL: {lines['phone']}", font=small_font, fill=(0,0,0))
    y += 30

    draw.line((20, y, w-20, y), fill=(0,0,0))
    y += 10

    # items
    for item, price in lines['items']:
        # texto item a la izquierda
        draw.text((30, y), f"{item}", font=normal_font, fill=(0,0,0))
        # price right aligned: calculamos ancho del texto de precio
        price_text = f"${price:,.2f}"
        tw, th = get_text_size(draw, price_text, normal_font)
        draw.text((w-30-tw, y), price_text, font=normal_font, fill=(0,0,0))
        y += max(th, 20) + 6

    y += 6
    draw.line((20, y, w-20, y), fill=(0,0,0))
    y += 10

    # subtotal, tax, total
    draw.text((30, y), f"SUBTOTAL: ${lines['subtotal']:,.2f}", font=normal_font, fill=(0,0,0))
    y += 24
    draw.text((30, y), f"IVA: ${lines['tax']:,.2f}", font=normal_font, fill=(0,0,0))
    y += 24
    draw.text((30, y), f"TOTAL: ${lines['total']:,.2f}", font=title_font, fill=(0,0,0))
    y += 40

    draw.text((30, y), f"FECHA: {lines['date']}", font=small_font, fill=(0,0,0))
    y += 18
    draw.text((30, y), f"CAJERO: {lines['cashier']}", font=small_font, fill=(0,0,0))
    y += 18
    draw.text((30, y), f"CODIGO: {lines['code']}", font=small_font, fill=(0,0,0))

    # Aleatorizar rotación leve y desenfoque
    if random.random() < 0.3:
        img = img.rotate(random.uniform(-1.5, 1.5), expand=False, fillcolor=(255,255,255))
    if random.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0,1.0)))

    img.save(filename, quality=85)

def gen_one(i):
    merchant = fake.company().upper()
    address = fake.address().replace("\n", ", ")
    phone = fake.phone_number()
    num_items = random.randint(3,8)
    items = []
    subtotal = 0.0
    for _ in range(num_items):
        item = fake.word().capitalize() + " " + fake.word()
        price = round(random.uniform(2, 120), 2)
        items.append((item, price))
        subtotal += price
    tax = round(subtotal * 0.12, 2)  # ejemplo IVA 12%
    total = round(subtotal + tax, 2)
    date = fake.date(pattern="%d/%m/%Y")
    cashier = fake.first_name()
    code = fake.bothify(text="####-####")

    return {
        "merchant": merchant,
        "address": address,
        "phone": phone,
        "items": items,
        "subtotal": subtotal,
        "tax": tax,
        "total": total,
        "date": date,
        "cashier": cashier,
        "code": code
    }

if __name__ == "__main__":
    N = 500   # cambia la cantidad que quieras
    print(f"Generando {N} recibos sintéticos en {OUT_DIR} ...")
    for i in range(N):
        lines = gen_one(i)
        fname = os.path.join(OUT_DIR, f"receipt_{i:04d}.jpg")
        render_receipt(lines, fname)
    print("Generación finalizada.")
