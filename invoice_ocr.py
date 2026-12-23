import re
from PIL import Image
import pytesseract

def extract_invoice_data(path):
    text = pytesseract.image_to_string(Image.open(path), lang='eng')
    return {'raw_text': text.strip(), 'detected_amounts': re.findall(r'\b\d+[.,]\d{2}\b', text)}
