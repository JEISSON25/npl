# utils_extraction.py
import re
from typing import Dict, List
import easyocr

# Inicializar EasyOCR una vez
_reader = None
def get_reader(lang_list=["es"]):
    global _reader
    if _reader is None:
        _reader = easyocr.Reader(lang_list, gpu=False)  # pon gpu=True si tu entorno lo soporta
    return _reader

def ocr_image_to_lines(path: str) -> List[str]:
    reader = get_reader()
    # detail=0 => solo strings; el orden suele ser de arriba abajo
    results = reader.readtext(path, detail=0)
    # normalizamos: quitar espacios excesivos, mayúsculas donde convenga
    lines = [r.strip() for r in results if r.strip()]
    return lines

# Regexes útiles
_re_date = re.compile(r'(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4})')
_re_total_line = re.compile(r'\b(total|importe|monto)\b[:\s]*[\$]?\s*([\d\.,]+)', flags=re.IGNORECASE)
_re_amount = re.compile(r'[\$]?\s*([\d]{1,3}(?:[\.,]\d{3})*(?:[\.,]\d{2})?)')
_re_subtotal = re.compile(r'\b(subtotal)\b[:\s]*[\$]?\s*([\d\.,]+)', flags=re.IGNORECASE)
_re_tax = re.compile(r'\b(iva|impuesto|tax)\b[:\s]*[\$]?\s*([\d\.,]+)', flags=re.IGNORECASE)
_re_price_line = re.compile(r'([\d\.,]+)\s*$')  # número al final de linea (precio)

def extract_from_lines(lines: List[str]) -> Dict[str, object]:
    joined = "\n".join(lines)
    out = {"full_text": joined, "merchant": None, "date": None, "subtotal": None, "tax": None, "total": None, "items": []}

    # Merchant heurística: primera línea grande / primera no vacía
    if lines:
        out["merchant"] = lines[0].strip()

    # Fecha: buscar en todo el texto (primera ocurrencia)
    mdate = _re_date.search(joined)
    if mdate:
        out["date"] = mdate.group(1)

    # Buscar total preferente en líneas desde abajo
    total_found = None
    for ln in reversed(lines[-20:]):
        m = _re_total_line.search(ln)
        if m:
            amt_match = _re_amount.search(ln)
            if amt_match:
                total_found = amt_match.group(1)
                out["total"] = total_found
                out["total_line"] = ln
                break

    # subtotal
    msub = _re_subtotal.search(joined)
    if msub:
        out["subtotal"] = msub.group(2)

    # tax / iva
    mtax = _re_tax.search(joined)
    if mtax:
        out["tax"] = mtax.group(2)

    # items: heurística simple: líneas que contienen texto + precio al final
    items = []
    for ln in lines[1:]:
        # evitar líneas que son CLEAR TOTAL / SUBTOTAL
        if re.search(r'\b(total|subtotal|iva|impuesto|monto|importe|fecha|codigo|cod)\b', ln, flags=re.IGNORECASE):
            continue
        mprice = _re_price_line.search(ln)
        if mprice:
            price = mprice.group(1)
            item_text = ln[:mprice.start()].strip()
            # limpiar item_text si queda vacío, usar whole line
            if not item_text:
                item_text = ln
            items.append({"item": item_text, "price": price})
    out["items"] = items

    return out
